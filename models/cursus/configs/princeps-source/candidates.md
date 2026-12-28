# Candidate ledger

Disposition as of 28 December 2026. The listed revisions and settings are screening leads from
model-card and configuration review notes. They require primary-source confirmation before
approval. Short revision prefixes below are locators and cannot authorize a load. No upstream
weights, complete tensor inventories, or full native tokenizer files were inspected for this
change. Upstream teacher and benchmark exposure are unknown unless specifically described.
License labels are leads. Review the exact revision's local-use and redistribution terms before
admitting any artifact.

| Checkpoint or stage | Revision prefix | License and provenance leads | Compatibility finding to verify |
| --- | --- | --- | --- |
| [Granite 4.0 350M Base](https://huggingface.co/ibm-granite/granite-4.0-350m-base) | `a50b46ce` | Apache-2.0 label. Open and proprietary training sources are described in aggregate. | 100,352 IDs, 28 full-attention layers, separate embedding/residual/logit/attention multipliers, and 32k trained context. Even with tied readout and RoPE base 1e7, no exact Cursus import was identified. |
| [Granite 4.0 1B Base](https://huggingface.co/ibm-granite/granite-4.0-1b-base) | `15148e99` | Apache-2.0 label. Aggregate training disclosure. | 100,352 IDs, larger full-attention cache than the 350M lead, and the same importer gap. |
| [OLMo 2 0425 1B](https://huggingface.co/allenai/OLMo-2-0425-1B/tree/stage1-step1907359-tokens4001B), stage 1 | `9d3e4365` | Apache-2.0 label and AI2 usage guidance. Screened the stage-1 data mix. Later Dolmino data includes model-generated examples. | 100,352 IDs, untied embeddings, full multi-head KV, RoPE base 5e5, and OLMo-specific block. |
| [Olmo Micro 275M](https://huggingface.co/allenai/olmicro-275m-base/tree/stage1-step0161186) and [810M](https://huggingface.co/allenai/olmicro-810m-base/tree/stage1-step0269926), stage 1 | `3d565f20`, `ea3106e7` | Apache-2.0 labels and AI2 usage guidance. Stage-1 Dolma data. Later Dolmino data includes model-generated examples. | Approximately four Gated DeltaNet blocks per attention block, different position handling, and vocabulary mismatch. |
| [Granite 3.0 1B A400M Base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) | `d91cbed8` | Apache-2.0 label. Training data summary by domain. | Sparse expert architecture and different tokenizer. Outside the dense-first comparison. |
| [EuroMoE 2.6B A0.6B](https://huggingface.co/utter-project/EuroMoE-2.6B-A0.6B-2512) | `4efd0747` | Training categories described. License grant and synthetic share still require confirmation. | Sparse expert architecture, short trained context, and different tokenizer. |
| [MiniCPM5 1B Base](https://huggingface.co/openbmb/MiniCPM5-1B-Base) | `777abd79` | Training recipe lists Ultra-FineWeb-L3 with model-written content. Stage-specific mixture and rights need confirmation. | 130,560 IDs, untied head and RoPE base 5e6. No exact loader or matched native control. |
| [Qwen2.5 Coder 0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B) | `8123ea2e` | Apache-2.0 label. Report describes model-written code in the data mixture. | 151,936 IDs, NFC normalizer and RoPE base 1e6. A small cache does not address vocabulary or loader compatibility. |
| [SmolLM2 360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | `f8027fd0` | Apache-2.0 label. Cosmopedia v2 includes model-written examples. | 49,152 IDs, different merges, RoPE base 1e5 and 32 attention layers. |

### Other families screened

- Gemma 3 and Llama 3.2 have documented distillation and gated terms. LFM2 reports distillation
  from LFM1-7B and uses a revenue-limited license. LFM2.5 ancestry and exact terms need review.
  Apertus v1.1 records pretraining distillation. These leads do not supply an approved source.
- MiniCPM5 2B, Qwen3, SmolLM3, Phi-1.5, Baguettotron, Testo, TinyNX and Granite 3.1/3.3 had
  reported or possible model-written examples. That fact alone leaves checkpoint eligibility
  undecided. No verified exact native artifact, full inventory and replay evidence was identified.
- Qwen3.5 combines linear and full attention. StarCoder2, Spark-X2.5, Falcon-H1 and Granite SWASH
  and hybrid Granite 4.0 leads use sliding windows, state-space blocks, or hybrid schedules.
  The dense Cursus checkpoint loader has no matching architecture for these leads.
- MobileLLM-R1 and Qwen2.5 Coder 3B had noncommercial or research-use license flags. Hunyuan
  1.8B and Youtu-LLM 2B had region-related flags that require rights review. No grant was approved.
- Pythia, CodeGen, SantaCoder, StarCoderBase, DeepSeek-Coder 1.3B, Stable Code 3B, Pleias,
  OpenCoder, EuroLLM 1.7B and Granite 4.1 3B had partial metadata coverage only, with short
  context, larger KV requirements or missing compatibility evidence. No exact tensor names,
  offsets, shapes or dtypes are inferred for any candidate.

The expected 32,000-ID control and current long-context requirements are in
[the tokenizer pin](../../../../experiments/princeps-text/pin.json) and
[the native contract](../../docs/long-context.md). The screened candidates supply no compatible
pretrained control under the current plan. Token overlap, corpus exposure, exact-use rights,
native loading and replay of an upstream checkpoint remain unverified.
