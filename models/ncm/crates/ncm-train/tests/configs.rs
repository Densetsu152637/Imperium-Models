//! The 20M configs build and have the sizes the test plan names.

use std::path::PathBuf;

use burn::module::Module;
use burn::tensor::Device;
use ncm_model::{Config, NcmLm, TokenLm};
use ncm_train::kinds::hybrid::param_counts;

fn config(name: &str) -> Config {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/test-20m")
        .join(format!("{name}.toml"));
    Config::parse(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// `(params the optimiser trains, inference params)` of a config's model.
fn counts(name: &str) -> (usize, usize) {
    let device = Device::flex();
    match config(name) {
        Config::Tok(c) => {
            let n = TokenLm::new(&c, &device).num_params();
            (n, n)
        }
        Config::Ncm(c) if c.hybrid.is_some() => param_counts(&c, &device),
        Config::Ncm(c) => {
            let n = NcmLm::new(&c, &device).num_params();
            (n, n)
        }
    }
}

const TARGET: f64 = 20e6;

#[test]
fn every_20m_config_is_within_five_percent_of_20m() {
    for name in [
        "tok-20m",
        "fallback-20m",
        "hybrid-20m",
        "hybrid-20m-wide-backbone",
        "hybrid-20m-wide-decoder",
    ] {
        let (trained, inference) = counts(name);
        println!("{name}: trained {trained}, inference {inference}");
        assert!(((trained as f64 - TARGET) / TARGET).abs() <= 0.05, "{name}: {trained}");
    }
}

#[test]
fn the_8h_splits_have_the_same_size_and_move_parameters_between_backbone_and_decoder() {
    let (a, _) = counts("hybrid-20m-wide-backbone");
    let (b, _) = counts("hybrid-20m-wide-decoder");
    assert!(((a as f64 - b as f64) / a as f64).abs() <= 0.02, "{a} vs {b}");
    let (Config::Ncm(x), Config::Ncm(y)) =
        (config("hybrid-20m-wide-backbone"), config("hybrid-20m-wide-decoder"))
    else {
        panic!("hybrid configs");
    };
    assert!(x.bb_layers > y.bb_layers && x.dec_layers < y.dec_layers);
    assert_eq!(x.hybrid, y.hybrid, "the tokenizer shape is shared");
}
