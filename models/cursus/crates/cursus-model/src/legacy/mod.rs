//! The retired NCM (Next Concept Model) design and its token baseline, kept for the record.
//!
//! The design is retired: the code stays buildable and tested so that earlier results and weight
//! files can be reproduced and served, and nothing new is designed here.
//!
//! [`ncm`] is the k-token concept model, [`hybrid`] its block decoder, [`speculative`] its
//! self-speculative decoding and [`tok`] the same-size token baseline. They share
//! [`crate::config`], [`crate::layers`], [`crate::cache`], [`crate::delta`],
//! [`crate::retrieval`] and the fused kernels with the rest of the crate; the v2 and DeltaNet
//! parts of those shared modules serve only this design and its baseline.

pub mod hybrid;
pub mod ncm;
pub mod speculative;
pub mod tok;
