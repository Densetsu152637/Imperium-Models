#![cfg(feature = "cuda")]

#[test]
fn reaches_missing_cuda_train_symbol() {
    princeps_cuda_train_negative();
}
