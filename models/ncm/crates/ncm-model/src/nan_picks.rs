//! Reporting NaN logits. A token pick always names a valid index, because the embedding lookup
//! that follows is unchecked on CUDA; that alone would hide a broken model behind plausible
//! tokens, so every pick also notes a NaN it met, for the runtime to turn into an error.
//!
//! On CUDA the pick kernels set a flag in device memory, inside captured graphs too; elsewhere
//! the note is taken on the host. Both are per thread, as the device streams are: ask from the
//! thread that decodes. Stock Burn picks on CUDA (the fused kernels switched off) are not noted,
//! since that would cost a device read per token.

use std::cell::Cell;

use burn::tensor::{Device, Tensor};

thread_local! {
    static HOST: Cell<bool> = const { Cell::new(false) };
}

/// Notes a NaN among logits that are on the host.
pub fn note_host(logits: &[f32]) {
    if logits.iter().any(|v| v.is_nan()) {
        HOST.set(true);
    }
}

/// Notes a NaN in `logits`, except on CUDA (see the module docs).
pub(crate) fn note<const D: usize>(logits: &Tensor<D>) {
    if !crate::fused::on_cuda(&logits.device()) && any_nan(logits) {
        HOST.set(true);
    }
}

fn any_nan<const D: usize>(logits: &Tensor<D>) -> bool {
    let found = logits.clone().is_nan().any().into_data();
    found.iter::<bool>().any(|b| b)
}

/// Whether a pick on this thread met a NaN on `device` since the last call; clears the note.
pub fn take(device: &Device) -> bool {
    let host = HOST.replace(false);
    #[cfg(feature = "cuda")]
    if crate::fused::active(device) {
        return crate::kernels::take_nan_flag(device) || host;
    }
    let _ = device;
    host
}
