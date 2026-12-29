#![cfg(feature = "cuda")]

#[test]
fn reaches_missing_cuda_server_symbol() {
    princeps_cuda_server_negative();
}
