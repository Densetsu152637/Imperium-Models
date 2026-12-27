//! A long run of one repeated token (a padded prompt, a repetitive document) keeps the 250M
//! v2 token baseline's logits finite on CUDA. Random weights; the repeated input is what the
//! server's warm-up and a repetitive prompt feed it.
#![cfg(feature = "cuda")]

use burn::tensor::{Device, Int, Tensor, TensorData};
use cursus_model::{Config, TokenLm};

fn logits_after(len: usize) -> (usize, f32) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../configs/legacy/tok-250m-v2.toml");
    let Config::Tok(cfg) = Config::load(path).expect("config") else { panic!("a token config") };
    let device = Device::cuda(0);
    device.seed(0);
    let model = TokenLm::new(&cfg, &device);
    let mut caches = model.make_cache(len + 8, 1, &device);
    let prompt = Tensor::<2, Int>::from_data(TensorData::new(vec![100i32; len], [1, len]), &device);
    let _ = model.prefill(prompt, &mut caches, 8192);
    let token = Tensor::<2, Int>::from_data(TensorData::new(vec![100i32], [1, 1]), &device);
    let logits = model.step(token, &mut caches);
    let v: Vec<f32> = logits.into_data().convert::<f32>().to_vec().expect("floats");
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    let max = v.iter().copied().filter(|x| x.is_finite()).fold(f32::MIN, f32::max);
    (bad, max)
}

#[test]
fn repeated_tokens_keep_the_logits_finite() {
    for len in [2200, 2300, 4000] {
        let (bad, max) = logits_after(len);
        assert_eq!(bad, 0, "{len} repeated tokens: {bad} non-finite logits (largest finite {max})");
    }
}
