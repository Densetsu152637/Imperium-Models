- Added `experiments/princeps-text`: a versioned tokeniser interface and comparison harness on frozen
  source bytes, with the 32k byte BPE pinned as the control and a causal bits-per-byte scorer.
- Added `cursus_data::tokenizer::RawText`: encodes literal text without ever producing a control id
  and decodes exact bytes.
