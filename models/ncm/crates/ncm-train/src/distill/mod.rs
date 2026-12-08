//! Arm 8i: the token baseline as a local logit teacher for the hybrid's token decoder.
//!
//! Two stages, both offline from the student's point of view:
//!
//! 1. **The cache** ([`teacher`], [`cache`]): `ncm-train distill-cache` scores the sequences the
//!    student will train on with the frozen 20M token baseline (on a non-autodiff device, so no
//!    gradient state exists), and keeps `k` entries per position instead of the whole
//!    distribution: the teacher's top-`k` tokens with their probabilities renormalised over
//!    those `k` (`topk`), or `k` tokens drawn from the teacher's distribution with their draw
//!    frequencies (`sampled`: the cross-entropy against the draws is an unbiased estimate of the
//!    one against the whole distribution). A record is keyed by the run's sequence number and
//!    carries a fingerprint of the window it was scored on, so a student that reads another
//!    window (another data seed) fails loudly instead of learning from the wrong teacher.
//! 2. **The loss** ([`mode`]): the `distill` train mode adds `weight` times the KL
//!    `Σ_k q_k (ln q_k - ln p_k)` to the loss, `q` the cached distribution and `p` the student
//!    token decoder's own log-probabilities at the cached ids (the final mixture of the
//!    vocabulary head and the copy head, as the training loss reads it). The ids go into the
//!    model's forward as a sparse gather ([`TrainHooks::sparse_ids`](ncm_model::hybrid::TrainHooks)),
//!    so the student never materialises `[B, N, V]` log-probabilities. The gather is exact: it
//!    equals the dense log-softmax at those ids (the `distill` test checks the loss against a
//!    dense reference).
//!
//! The teacher and the student share the 32k BPE tokenizer; nothing external and nothing the
//! owner did not approve is involved (the plan leaves whether a self-trained model may teach
//! logits to the owner).

pub mod cache;
pub mod mode;
pub mod teacher;

pub use cache::{CacheHeader, CacheReader, CacheWriter, Record, Selection};
pub use mode::{DistillMode, sparse_kl};
