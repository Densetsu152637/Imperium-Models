# Candidate ledger

Public model metadata was reviewed on 28 December 2026. The links identify immutable checkpoint
revisions. The vocabulary figures are configured embedding capacities. Exact tokenizer byte
identity, full ID coverage, normalization, merges, and added-token behavior require inspection
of the complete tokenizer file. No checkpoint or tokenizer artifact was approved for import.

## Granite and EuroMoE

| Checkpoint | Configuration at the pinned revision | Publisher disclosure and available serialization metadata |
| --- | --- | --- |
| Granite 4.0 350M Base | 100,352 configured rows, tied readout, GPT2Tokenizer, 28 full-attention layers, 16 Q/4 KV heads, 64 values per head. Unscaled RoPE base 10⁷, 32,768 configured positions, and model-specific embedding, residual, attention, and logit multipliers. | IBM reports a four-stage mix of open and proprietary data. Hub lists one Safetensors file and reports BF16 in aggregate. [Pinned card and files](https://huggingface.co/ibm-granite/granite-4.0-350m-base/tree/a50b46cef21c8a86b15f0496cb794487a78a910b) |
| Granite 4.0 1B Base | 100,352 configured rows, tied readout, GPT2Tokenizer, 40 full-attention layers, 16 Q/4 KV heads, 128 values per head. Unscaled RoPE base 10⁷, 131,072 configured positions, and model-specific multipliers. | IBM reports the same four-stage training design. Hub lists one Safetensors file, about 1.63B parameters, and aggregate BF16. [Pinned card and files](https://huggingface.co/ibm-granite/granite-4.0-1b-base/tree/15148e99f8ca689325e2067ba282b23dec6670c7) |
| Granite 3.0 1B A400M Base | 49,152 configured rows, tied configuration, GPT2Tokenizer, 24 layers, 16 Q/8 KV heads, 32 experts with 8 selected, and 4,096 configured positions at RoPE base 10,000. | IBM reports 8T tokens followed by 2T curated tokens. Family documentation describes generated data without a measured share for this pin. Hub reports F32 in aggregate. The two-shard index lists 219 names, including distinct embedding and head keys and expert/router tensors. [Pinned card and files](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/tree/d91cbed802d85eb1b32374623331f6ab2b37403a) · [Granite 3.0 training disclosure](https://github.com/ibm-granite/granite-3.0-language-models#pre-training) |
| EuroMoE 2.6B A0.6B | 128,000 configured rows, tied configuration, LlamaTokenizer, 24 layers, 8 Q/2 KV heads, 64 experts with 8 selected, and 4,096 configured positions at RoPE base 500,000. | UTTER reports 8T pretraining tokens. Its EuroBlocks disclosure concerns the later instruct stage. Hub reports BF16 in aggregate. The two-shard index lists 4,778 names, including the embedding and per-expert `w1`, `w2`, and `w3`, without a separate head key. [Pinned card and files](https://huggingface.co/utter-project/EuroMoE-2.6B-A0.6B-2512/tree/4efd0747eb46113bbf4dc9fff8dcd6ef58da6b82) · [UTTER training disclosure](https://huggingface.co/utter-project/EuroMoE-2.6B-A0.6B-Instruct-2512#model-details) |

All four pinned cards declare Apache-2.0. Their file lists show no separate LICENSE or NOTICE.

## AI2 stage 1

| Checkpoint | Configuration at the pinned revision | Publisher disclosure and available serialization metadata |
| --- | --- | --- |
| OLMo 2 0425 1B, stage1-step1907359-tokens4001B | 100,352 configured rows, untied, 16 layers, 16 Q/16 KV heads, 4,096 positions at RoPE base 500,000, Q/K normalization and post-sublayer normalization. Stage wrapper is GPT2Tokenizer. | AI2 reports training from initialization on roughly 4T tokens from OLMo 2 Mix 1124. Later Dolmino annealing includes synthetic math. Hub reports F32 in aggregate. The two-shard index lists 179 names, including a separate head and Q/K normalization tensors. [Pinned stage files](https://huggingface.co/allenai/OLMo-2-0425-1B/tree/9d3e43659f00c17e6da23cf32333afd1fc39fa1a) · [Publisher report](https://arxiv.org/html/2501.00656v3#S2.SS3) |
| Olmicro 275M, stage1-step0161186 | 100,352 configured rows, untied, eight Gated DeltaNet and two full-attention layers, 8 Q/8 KV heads, 128 values per head, NoPE, and 8,192 positions. | AI2 reports 423B stage-1 tokens from Dolma 3. Hub reports one BF16 Safetensors file without an index. [Pinned stage files](https://huggingface.co/allenai/olmicro-275m-base/tree/3d565f20402b1ad7cae8d4dc046161666e15926b) · [Publisher report](https://allenai.org/papers/olmicro) |
| Olmicro 810M, stage1-step0269926 | 100,352 configured rows, untied, twelve Gated DeltaNet and three full-attention layers, 16 Q/8 KV heads, 128 values per head, NoPE, and 8,192 positions. | AI2 reports 1.42T stage-1 tokens from Dolma 3. Hub reports one BF16 Safetensors file without an index. [Pinned stage files](https://huggingface.co/allenai/olmicro-810m-base/tree/ea3106e74d6b70f99941818599d0dbbbe9b1b0f5) · [Publisher report](https://allenai.org/papers/olmicro) |

The Olmicro stage wrappers are TokenizersBackend. Dolma 3 includes model-assisted extraction
from PDFs. The later Dolmino mix separately includes generated QA and reasoning traces. Exact
checkpoint-level exposure remains unknown. [Dolma 3 composition](https://arxiv.org/html/2512.13961v1#S3.SS4) · [Dolmino composition](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025#mix-compositions)

The model repositories declare Apache-2.0. The exact stage trees omit standalone license and
notice files, and their API tags omit the license. Verify the grant for the specific artifact
and any applicable AI2 use terms before making a local-use or redistribution decision. [OLMo 2 card](https://huggingface.co/allenai/OLMo-2-0425-1B/blob/a1847dff35000b4271fa70afc5db10fd29fedbdf/README.md) · [Olmicro 275M card](https://huggingface.co/allenai/olmicro-275m-base/blob/04437a6ce781aa9fbd3063f74d372cf7e1999c06/README.md) · [Olmicro 810M card](https://huggingface.co/allenai/olmicro-810m-base/blob/20b0f7e2f60945e1c301a59587f093e934395854/README.md) · [AI2 use guidance](https://allenai.org/responsible-use)

## Other dense base checkpoints

| Checkpoint | Configuration at the pinned revision | Publisher disclosure |
| --- | --- | --- |
| Qwen2.5-Coder-0.5B | 151,936 configured rows, tied, byte-level BPE, 24 layers, 14 Q/2 KV heads, 32,768 positions at RoPE base 10⁶, and no sliding window. The referenced slow tokenizer normalizes NFC. Exact fast-tokenizer behavior is unverified. | The report lists 5.5T tokens, model-written code from CodeQwen1.5, and 10-gram filtering for selected benchmarks. Exact corpus mix, residual benchmark exposure and logit distillation remain unknown. [Pinned card and files](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/tree/8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301) · [Publisher report](https://arxiv.org/html/2409.12186v2) · [Slow tokenizer implementation](https://github.com/huggingface/transformers/blob/v4.43.1/src/transformers/models/qwen2/tokenization_qwen2.py) |
| SmolLM2-360M | 49,152 configured rows, tied, GPT2Tokenizer, 32 layers, 15 Q/5 KV heads, and 8,192 positions at RoPE base 10⁵. | The publisher reports 4T pretraining tokens and Cosmopedia for small-model training. It identifies Mixtral-generated Cosmopedia v2 for training the reused tokenizer. The exact 360M corpus version and share are unknown. SmolTalk and UltraFeedback appear in the post-training recipe. [Pinned card and files](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) · [Publisher report](https://arxiv.org/html/2502.02737v1) · [Cosmopedia v2 disclosure](https://huggingface.co/blog/smollm#from-cosmopedia-v1-to-v2) |
| MiniCPM5-1B-Base | 130,560 configured rows, untied, PreTrainedTokenizerFast, 24 layers, 16 Q/2 KV heads, 128 values per head, and 131,072 positions at RoPE base 5×10⁶. | The card identifies the base checkpoint as pretraining only. The family recipe describes Ultra-FineWeb, Ultra-FineWeb-L3 and UltraData-Math. Base-stage boundaries and generated-data share remain unknown. RL teachers and on-policy distillation are disclosed for the post-trained release. [Pinned card and files](https://huggingface.co/openbmb/MiniCPM5-1B-Base/tree/777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987) · [Publisher report](https://arxiv.org/html/2602.09003v1) |

All three pinned cards declare Apache-2.0. Qwen also ships a pinned LICENSE. MiniCPM explicitly
applies the grant to repository content and weights. The pinned SmolLM2 and MiniCPM trees
lack separate LICENSE or NOTICE files. [Qwen pinned LICENSE](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/raw/8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301/LICENSE) · [MiniCPM publisher license](https://github.com/OpenBMB/MiniCPM/blob/main/LICENSE)

## Disposition

Apache-2.0 permits use, modification and redistribution of covered artifacts subject to its
conditions. Redistribution requires the license, notices of changes and applicable source and
NOTICE attributions. Patent provisions and trademark limits also apply. Check corpus rights
separately. [Apache-2.0 §§2–4, 6–8](https://www.apache.org/licenses/LICENSE-2.0)

The configured vocabulary capacities all differ from the 32,000-row Cursus control. Granite 4.0
shares the required unscaled RoPE base and uses a different block implementation with additional
scaling. The screened MoE and Gated DeltaNet architectures also differ from the dense Cursus
layout. Published file and index metadata establish filenames, listed tensor names and aggregate
dtype reports where stated. Physical per-tensor shapes, offsets, dtypes, sharing, full tokenizer
identity, and native replay remain unverified. [Cursus tokenizer pin](../../../../experiments/princeps-text/pin.json) · [Native context contract](../../docs/long-context.md)

Model-generated corpus text, model-assisted extraction, and logit distillation are distinct
provenance facts. None of the reviewed publications establishes checkpoint-level teacher or
benchmark exposure on the Princeps samples. No compatible pretrained source was identified.
The initialized 250M pilot remains at the planning stage under its existing run holds.
