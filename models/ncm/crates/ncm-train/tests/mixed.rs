//! Mixed precision: bf16 compute over f32 master weights (CPU backend, tiny token model).

use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{DType, FloatDType, Tensor};
use ncm_model::{Config, tiny_tok};
use ncm_train::data::testing::{Source, write};
use ncm_train::kinds::tok::TokKind;
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

struct Dtypes(Vec<DType>);

impl ModuleVisitor for Dtypes {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.0.push(p.val().dtype());
    }
}

fn dtypes<M: Module>(m: &M) -> Vec<DType> {
    let mut v = Dtypes(Vec::new());
    m.visit(&mut v);
    v.0
}

fn config(root: &std::path::Path, name: &str, master: bool) -> RunConfig {
    let dir = root.join("tokens");
    if !dir.exists() {
        write(
            &dir,
            &[Source { name: "web", phase: "main", train_tokens: 17 * 300, val_tokens: 17 * 30 }],
            256,
            17 * 300,
            true,
        );
    }
    let table: toml::Table = toml::from_str(&Config::Tok(tiny_tok(8)).to_toml()).unwrap();
    let mut cfg = RunConfig::parse(&format!(
        "out_dir = {:?}\nseed = 3\n[budget]\n",
        root.join(name).to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(table);
    cfg.budget = Budget { tokens: Some(16 * 8), seconds: None };
    cfg.data.dir = dir;
    cfg.data.seq = 16;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.precision.dtype = "bf16".into();
    cfg.precision.checkpointing = false;
    cfg.precision.master_weights = master;
    cfg.schedule.peak = 3e-3;
    cfg.schedule.warmup = 0.0;
    cfg.schedule.decay = 0.0;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 4;
    cfg.data.heldout.slices.retain(|s| s.name == "overall");
    cfg.data.heldout.slices[0].windows = 4;
    cfg
}

#[test]
fn master_weights_are_f32_and_the_compute_copy_bf16() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), "m", true);
    let mut t = Trainer::<TokKind>::new(&cfg, &RunOptions::default()).unwrap();
    assert!(dtypes(t.weights()).iter().all(|d| *d == DType::F32));
    assert!(dtypes(t.model()).iter().all(|d| *d == DType::BF16));
    let rows = t.corpus().read_train(cfg.seed, 0, 2).unwrap();
    let clock = SystemClock::new();
    let l: Vec<f64> = (0..15).map(|_| t.step_fixed(&clock, &rows).unwrap()).collect();
    assert!(l.iter().all(|x| x.is_finite()), "{l:?}");
    assert!(l[14] < l[0], "{l:?}");
    // The step moved the f32 weights and the bf16 copy follows them.
    assert!(dtypes(t.weights()).iter().all(|d| *d == DType::F32));
    assert!(dtypes(t.model()).iter().all(|d| *d == DType::BF16));
    let w = t.weights().clone();
    let c = t.model().clone();
    let master: Vec<f32> = flat(&w);
    let compute: Vec<f32> = flat(&cast(c));
    let worst = master.iter().zip(&compute).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst < 0.02, "the copy is the master rounded to bf16: {worst}");

    // Without master weights the parameters are bf16 throughout.
    let plain =
        Trainer::<TokKind>::new(&config(dir.path(), "p", false), &RunOptions::default()).unwrap();
    assert!(dtypes(plain.weights()).iter().all(|d| *d == DType::BF16));
}

fn cast<M: Module>(m: M) -> M {
    ncm_train::precision::cast_module(m, FloatDType::F32)
}

struct Flat(Vec<f32>);

impl ModuleVisitor for Flat {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.0.extend(p.val().into_data().convert::<f32>().try_to_vec::<f32>().unwrap());
    }
}

fn flat<M: Module>(m: &M) -> Vec<f32> {
    let mut f = Flat(Vec::new());
    m.visit(&mut f);
    f.0
}

#[test]
fn a_mixed_run_resumes_to_the_same_loss() {
    let dir = tempfile::tempdir().unwrap();
    let clock = SystemClock::new();
    let a =
        ncm_train::registry::run(&config(dir.path(), "w", true), &RunOptions::default(), &clock)
            .unwrap();
    let split = config(dir.path(), "s", true);
    let first = RunOptions { resume: false, stop_after_tokens: Some(16 * 4) };
    ncm_train::registry::run(&split, &first, &clock).unwrap();
    let b = ncm_train::registry::run(
        &split,
        &RunOptions { resume: true, stop_after_tokens: None },
        &clock,
    )
    .unwrap();
    let (x, y) = (a.eval["overall"], b.eval["overall"]);
    // The loss is a bf16 number (steps of 0.016 near 5.5), so only a loose bound holds on CPU.
    assert!(((x - y) / x).abs() < 3e-2, "{x} vs {y}");
}
