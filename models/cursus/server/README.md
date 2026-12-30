# cursus-server

Set `align_prefix: true` on an NCM chat completion to close its leading system
turn and tools with `<|eoc|>` and pad the rest of that concept. Requests without
a system turn or tools keep the standard prompt. The added tokens count against
the context and appear in prompt usage. The standard packing is the default
while the aligned packing is evaluated. `/apply-template` reports the rendered
chat text.

The [trained prefix comparison](PREFIX_COMPARISON.md#trained-quality-comparison)
documents the offline CPU diagnostic and its evidence requirements.

Chat completions default to `priority: "interactive"`. Use
`priority: "background"` for requests that should wait while interactive work
is queued. A running request keeps its slot until it finishes or is cancelled.
Closing the HTTP response cancels generation at the next prefill chunk or
decode step.

The Cursus runtime's OpenAI-compatible HTTP server, over the looped decoder and the retired NCM design with its token baseline (`cursus-model`, Burn 0.22), started and spoken to like llama.cpp's `llama-server`. It works today with random weights and loads trained weights once they exist.

```bash
# CPU (what CI builds)
cargo run --release -p cursus-server -- --arch legacy-ncm --random-weights -c 4096 --port 8080
# GPU: fused CUDA kernels and one captured CUDA graph replay per decode step (see "Decode paths")
cargo run --release -p cursus-server --features cuda -- --arch legacy-ncm --random-weights -c 4096 --port 8080
# ... with the v2 design, 4-bit weights and self-speculative greedy decoding (needs a draft head)
cargo run --release -p cursus-server --features cuda -- --arch legacy-ncm --random-weights \
    --config configs/legacy/ncm-250m-v2.toml --quant q4 --speculate -c 4096 --port 8080
# Trained weights (config in the file's header; tokenizer.json beside it or --tokenizer)
cursus-server --model weights/ncm-250m.safetensors --tokenizer tokenizer.json -c 1000000 --port 8080
curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":32}'
```

## Looped models

The looped decoder (`cursus_model::looped`) is the default architecture: `--arch looped` applies unless the weight header or `--config` names a legacy model, and a `--arch` that disagrees with either is refused.

```bash
cargo run --release -p cursus-server -- --random-weights -c 4096 --port 8080        # configs/loop-tiny.toml
cursus-server --model weights/loop.safetensors --tokenizer tokenizer.json -c 4096 --port 8080
```

- **Weights**: one safetensors file written by `LoopLm::save_checkpoint`. Its header holds `cursus_format = "cursus-loop-v1"` (the number is `LOOP_WEIGHTS_VERSION`) and `cursus_config` (the `LoopConfig` as JSON); tensor names are the model's module paths. Another version, a missing header key, or a missing, extra or mismatched tensor is refused. `--config` is optional and must equal the header's.
- **Config**: a TOML file with `model = "looped"` and the `LoopConfig` fields (`configs/loop-tiny.toml`, vocabulary 272 to match the built-in byte tokenizer). `--add-model` takes `random:loop-tiny`. An added model ignores the main command line's flags of the other family (`--depth` and `--readout` for a legacy one, `--quant` and `--speculate` for a looped one), and the launch log says so. A checkpoint header declaring more parameters than the file holds, or over 4096 middle passes, is refused.
- **Depth**: every token runs a fixed schedule. `--depth N` sets the middle passes (default: all) and `--readout N` the pass the output block reads (default: `--depth`). Untied weights run only the full depth.
- **One slot**: `--parallel N` is accepted for the `llama-server` contract, and the launch log says that requests run one at a time, interactive before background. The context is not divided: the slot has all of `--ctx-size`, `/props` reports `total_slots` 1, and `id_slot` may only be 0 (or -1, any).
- **Not supported**: `--quant` and `--speculate` are refused; `--prefill-chunk` and warm-up do nothing (one token per pass, no graphs).
- **Prefix reuse**: one `LoopState` serves every request. A prompt that extends the previous prompt, or prompt and reply, restores that snapshot; any other restores the empty one.
- **Memory**: the budget counts the unique parameters plus the K/V rows and attention scratch of a full context (`LoopConfig::work`); `cache_bytes` is the retained K/V rows.

The sampling, scoring, tool-call, structured-output and streaming behaviour below is the same for looped models.

### Split vocabulary serving

A positive `--cpu-vocab-suffix ROWS` requests mixed placement and returns
`unsupported route: split vocabulary serving is unavailable`. The refusal also
applies when `--add-model` inherits the request. The CLI checks placement before
starting the async runtime. Library callers pass an explicit `ServingPlacement`
to `plan_with_placement`, `load_engine_with_placement`, or a startup method
with the same suffix. Existing `Cli` literals and ordinary launch functions
continue to select ordinary serving. Zero rows are a command-line error.

The hosted server tests use a private single-slot F32 Flex route for plain chat
with a real looped checkpoint. The primary-only control skips the same prompt
projections as the serial and concurrent split controls. The tests compare
ordered rows from a history-sensitive checkpoint and witness cancellation,
queue retirement, and server-observed loss.

The test route charges checkpoint mapping and staging, both vocabulary
placements, cache descriptor growth, snapshot and gather overlap, attention and
feed-forward intermediates, and admitted request buffers. It accepts at most two
compacted waiting prompts and three live engine event channels. A channel's
quota remains charged while either half exists, including completed generation
whose receiver is still relaying tokens. Reservation estimates describe explicit
payloads. Backend allocator overhead and HTTP transport buffers are outside
these estimates. Cache hits require a private trusted scope. Native transfer
completion, driver-level loss containment and performance require separate
evidence.

## What Imperium needs (the `llama-server` contract)

Imperium (`imperium-local`) starts `llama-server --model <path> --host 127.0.0.1 --ctx-size <total> --parallel <slots> --n-gpu-layers <n> --cache-type-k <t> --cache-type-v <t> --jinja [--mmproj <path>] <extra args> --port <port>`, polls `GET /health` until it answers 2xx (503 while loading; it gives up if the process exits), then talks to `<base>/v1`. The agent loop streams `POST /v1/chat/completions` (`stream: true`, `stream_options.include_usage`, `tools`) and reads `delta.content`, `delta.tool_calls[]` (`index`, `id`, `function.name`, `function.arguments`) and the final `usage` chunk (`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`). For context breakdowns it also calls `POST /tokenize` (`content`, `add_special`, `parse_special`), `POST /apply-template` (`messages`, `tools` to `prompt`) and `GET /props` (`default_generation_settings.n_ctx`); all three are optional on Imperium's side.

| Endpoint | Status |
|---|---|
| `GET /health` | 200 `{"status":"ok"}` once every model is loaded; 503 while loading. The listener opens at once, the model loads in the background; a failed load prints the reason and exits non-zero. |
| `POST /v1/chat/completions` | Non-streaming and SSE streaming, `tools`, `tool_choice` (`auto`, `none`, `required`), `max_tokens` / `max_completion_tokens` / `n_predict`, `temperature`, `top_p`, `top_k`, `seed`, `stream_options.include_usage`. See below for scoring and structured outputs. Errors use llama-server's `{"error":{"code","message","type"}}`; a prompt over the context is a 400 `exceed_context_size_error` with `n_prompt_tokens` and `n_ctx`. |
| `GET /v1/models` | The one model (id is `--alias`, default the weight file's name). |
| `GET /props` | `default_generation_settings.n_ctx` (per request), `total_slots`, plus an `ncm` object: arch, parameters, dtype, device, `cache_bytes`, tokens per pass, and `models` (below). |
| `POST /tokenize`, `/detokenize`, `/apply-template` | As above. |

The runtime does not implement stop strings, penalties, named tool selection, `/slots`, `/metrics` or API keys. Image observation is an explicit opt-in; see [Vision inputs and labels](../docs/vision.md).

### Scoring and structured outputs

`GET /props` reports boolean flags under `capabilities` for `logprobs`, `n_probs`, `forced_continuation`, `json_schema` and `tool_choice_required`. On `POST /v1/chat/completions`, choose one of these three modes per request. All require a single non-streaming choice and omit `stop`. Zero is invalid for any supplied token limit, including a lower-priority alias. Required calls accept only function tools. Conflicting options, unsupported schemas and invalid parameters return HTTP 400. Incomplete forced text, missing or invalid token scores and failed schema checks return HTTP 422 without choices. An immediate valid stop produces an empty trace.

1. **Token scores.** Set `logprobs` to true and optionally set `top_logprobs` to an integer from 0 through 20. Alternatively set `n_probs` from 1 through 20 to enable scoring and request that many alternatives. Omit tools. Each entry in `choices[0].logprobs.content` gives the selected `token_id`, its `logprob` and the highest-probability alternatives as `top_logprobs` entries with the same two fields. Scores use natural logs of full-vocabulary probabilities before temperature or sampling filters. The selected token can fall outside the top list. `choices[0].logprobs.sequence_logprob` sums the selected scores. The trace follows emitted token IDs before chat parsing, including whitespace and reasoning markers. Prompt tokens, internal concept boundaries and the terminal stop are excluded. Usage can include a stop.
2. **JSON response.** Set `response_format.type` to `json_schema` and supply `response_format.json_schema.name` and `response_format.json_schema.schema`. Omit tools. The schema is enforced even when the optional boolean `strict` is omitted. Ordinary text also accepts `response_format.type` set to `text`.
3. **Required tool.** Set `tool_choice` to `required` and offer functions in `tools` with object parameter schemas. The reply must contain one call to an offered function with matching arguments. Both structured modes check the complete output and reject a length cutoff even if the prefix parses.

To score a fixed continuation, set `forced_continuation` to nonempty text. This enables token scores. The server tokenizes the continuation separately from the rendered chat prompt and requires exact byte round-trip with ordinary text tokens. Leading and trailing whitespace are preserved. The server sets the generation limit to the encoded length, rejecting text that exceeds the request limit or remaining context. A complete forced reply can therefore finish with `length`.

The scoring regression fixture forces IDs 299 then 0 against 300 logits with token 299 at −1000 and all others at zero. With three alternatives the first token falls outside the list. Its finite log probability is approximately −1000 − ln(299), and the sequence score is approximately −1000 − 2 ln(299).

## Decode paths

Every request resets or restores the caches (prefix reuse, below), prefills the rest of its prompt and decodes one of four ways (`timings.decode_path`). All of a model's GPU work runs on one engine thread, whatever thread the HTTP layer serves a request on: cubecl gives each thread its own stream, and the kept graphs replay in order only on the thread that captured them (a replay on another thread panics).

| Path | Requests | How |
|---|---|---|
| `graphed-greedy` | CUDA (fused kernels and graphs on), greedy (`temperature` 0), no tool-call constraint | NCM: `cursus_model::legacy::ncm::GraphedStep`, one CUDA graph replay per concept that appends the concept just written (encoder, cross-attention keys, pooling, backbone) and decodes the next (decoder, argmax); the first concept, from the prompt, runs eagerly. Token baseline: `cursus_model::legacy::tok::GraphedTok`, one replay per token. |
| `graphed-sampled` | The same, sampled | The same graphs with the pick replaced by the device sampler (`cursus_model::sample`): temperature, top-k and top-p as the host sampler keeps them, drawn by the Gumbel-max trick from a counter-based hash of the request's `seed` (a fresh one when none is given). A seed reproduces its reply on the device; it is not the host sampler's random stream. |
| `speculative` | `--speculate`, CUDA, an NCM with a draft head, greedy, unconstrained | Draft and verify passes per concept (`cursus_model::Speculator`, graphed), each written concept appended through `GraphedAppend`. Equal to plain greedy in f32; in bf16 a near tie of the two best logits may go the other way, hence off by default. |
| `eager` | Tool-call constrained requests (the grammar runs on the host), the CPU, CUDA with graphs off | The host picks every token from the logits (`sampling.rs`). |

Each graph is captured once, on the first request that can use it (for the NCM, once the cross-attention ring is full; about 40 to 80 ms at the 250M size, more on the very first request, which also compiles the kernels), and kept: resetting and restoring the caches writes into their own buffers on CUDA (DeltaNet states, attention rings, retrieval latents and 8-bit indexer keys), so later requests replay the same graph (`graph_capture_ms` 0). A kept NCM graph waits until a request's cross-attention ring is full again before it serves. Each step reads its token or concept back to stream it, and a concept cut by the end-of-concept token is padded on the host before it is appended, as on the eager path.

**Prompt-prefix reuse** (on by default, `--no-prefix-reuse` turns it off). The engine keeps two snapshots of the cache from the previous request (DeltaNet states and attention rings copied; append-only storage only remembers its length): right after the prompt's prefill, with the prompt's output, and at the end of the reply, holding the prompt and every token fed back. A request whose prompt starts with either restores the longer one and prefills only the new tokens; the same prompt again prefills nothing. Agent loops hit the reply snapshot: the next turn's prompt repeats the previous prompt and reply and appends the tool's answer. For the NCM the snapshots hold whole concepts (a pending partial concept is prefilled with the new tokens), so any extension reuses the previous prompt's whole concepts; the reply snapshot serves while the next prompt repeats the reply token for token, which a concept cut short by `<|eoc|>` (fed back padded) breaks. The token baseline reuses the prompt and all but the last reply token. `timings.cache_n` and `usage.prompt_tokens_details.cached_tokens` count the reused prompt tokens, `timings.prompt_n` the prefilled ones. Short runs (RTX 5080, bf16, a 2k-token chat prompt extended by about 220 tokens, warm): prefill 17 ms with reuse against 49 ms without for the NCM v2, 45 against 103 ms for the token baseline v2.

Short runs on an RTX 5080 (random weights, bf16, a 2,048-byte chat prompt, 256 tokens streamed, `predicted_per_second` of later requests): NCM v2 about 1,230 greedy and 1,080 sampled, with `--quant q4` about 1,430 and 1,400; token baseline v2 about 515 greedy and 495 sampled. `cursus-bench` measured 1,244, 1,588 and 564 greedy on the same card earlier.

## Several models in one server

`--add-model ALIAS=SOURCE[,slots=N][,ctx=N][,config=PATH]` (repeatable) serves more models beside `--model`. `SOURCE` is a weight file (config in its header, `tokenizer.json` beside it) or `random:legacy-tok` / `random:legacy-ncm` (needs `config=` for a small model). `slots` and `ctx` default to `--parallel` and `--ctx-size`. `--vram-budget <MiB>` caps what all models together may reserve (each model's weights at the run dtype plus its key/value cache (the engine's own `planned_cache_bytes`, so the two cannot drift), estimated before anything loads): the first model that would overflow is named in the launch error and nothing is loaded. Device and dtype are shared by all models. The budget is a declared number checked against steady-state weights and caches: activations, load-time peaks and the CUDA context are not counted, so leave headroom.

A request names its model in the `model` field (also accepted by `/tokenize` and `/detokenize`): an added alias, or the main model's `--alias` / file name; none means the main model. With several models an unknown name is a 404; with one model any name is accepted (generic OpenAI clients send their own), answered under the served model's name, and the first such mismatch is logged on stderr. `/health` stays 503 until every model has loaded; `/props` (`models`) and `/v1/models` report each model's `state` (`loading`, `ready`, `failed`), `slots`, `slots_processing` (requests admitted and not finished, queued ones included), `requests_served` (finished or aborted), `n_ctx` and `reserved_bytes`; `/props` adds `vram_budget_bytes` and `vram_reserved_bytes`. A request's `id_slot` must be -1 or below the model's slot count (else 400); it does not pin yet.

## Command line

CUDA starts are checked first: a full card is refused, raised clocks are a warning unless a ceiling is set, and a lost device ends the server with exit code 88 (`--max-core-offset`, `--max-memory-offset`, `--allow-raised-clocks`, `--vram-reserve`; see [GPU safeguards](../docs/gpu-safety.md)).

`--model/-m`, `--host`, `--port` (0 picks a free one), `--ctx-size/-c` (total, allocated at launch; each request gets `ctx / parallel`), `--parallel/-np` (slots decoding together, below), `--n-gpu-layers/-ngl` (0 means CPU), `--alias/-a`, `--temp`, `--top-k`, `--top-p` (llama-server's defaults: 0.8, 40, 0.95) are llama-server's. `--cache-type-k/-v`, `--jinja`, `--threads`, `--batch-size`, `--flash-attn`, `--mlock`, `--no-mmap` and a few more are accepted and ignored so the launch line works unchanged (`-ngl`, `-np`, `-fa`, `-ctk`, `-ctv`, `-ub`, `-tb`, `-cb` are mapped to their long forms). Cursus-specific: `--arch looped|legacy-tok|legacy-ncm` (the old `tok` and `ncm` are accepted), `--random-weights` (+ `--weights-seed`), `--tokenizer`, `--config`, `--device cpu|cuda`, `--dtype bf16|f32`, `--prefill-chunk` (default 8192 for the v2 design, whose fused prefill kernels want long chunks; 512 for the fallback), `--quant none|q8|q4` (+ `--quant-group`, `--dense-head`; weight-only quantisation at load, a dense bf16 file converted as it loads, see `../docs/quantisation.md`), `--speculate` (self-speculative decoding, below), `--add-model`, `--vram-budget` (several models, above). Defaults: CUDA with bf16 when built with `--features cuda` and `-ngl` is not 0, else CPU with f32.

The architecture and config come from `--config`, else the weight file's header, else `config.toml` beside the weights, else the 250M config of a legacy `--arch` (the fallback attention design; pass `--config configs/legacy/ncm-250m-v2.toml` or `tok-250m-v2.toml` for v2, see `../docs/attention.md`), else, for random looped weights, `loop-tiny`. The tokenizer is `--tokenizer`, else `tokenizer.json` beside the weights; with `--random-weights` and none, a built-in byte-level tokenizer (ids 0 to 10 are the special tokens, 11 to 15 reserved, 16 to 271 bytes) is used.

## Context and cache

The key/value caches are allocated at launch for the per-request context, rounded down to whole concepts for the NCM. `-c 1000000` allocates the 1M-token caches the architecture doc sizes (`cursus_model::cache_bytes`; about 1 GiB for the NCM and 5 GiB for the baseline in bf16); the launch line reports the bytes, `/props` and every response's `timings.cache_bytes` repeat them. Requests reset or restore the caches (prefix reuse); generation ends with `finish_reason: "length"` at the end of the context.

## Weight format

One safetensors file, written by `cursus_model::weights::save_weights` and read by `load_weights` (Burn's `SafetensorsStore`). Tensor names are Burn module paths, so a file loads only into the architecture and config it was saved from; a missing, extra or mismatched tensor is an error. The header's `__metadata__` holds `ncm_format = "ncm-safetensors-v1"` and `ncm_config` (the model config as TOML), so a file says which model it is. Tensors keep their saved dtype (bf16 from training); loading casts floats to the run's dtype (f32 on CPU, bf16 on CUDA). `save_weights` is for the training code to call. A quantised file (`cursus_model::quant::save_quantized`) holds `qweight` and `scales` in place of each quantised layer's `weight` and adds `ncm_quant` to the header; the server loads it as it is (`--quant` must then be `none` or the file's own spec), and `--quant` on a dense file quantises it at load (`../docs/quantisation.md`).

## Chat format

Identical to `cursus-sft`'s `format.rs`, which the models are fine-tuned on:

```text
<|im_start|>system
{system}

<tools>
{"name":"get_time","description":"...","parameters":{...}}
</tools>
<|im_end|>
<|im_start|>user
{text}
<|im_end|>
<|im_start|>assistant
<think>
{reasoning}
</think>
{text}
<tool_call>
{"name":"get_time","arguments":{"tz":"UTC"}}
</tool_call>
<|im_end|>
<|im_start|>tool
<tool_response>
{result}
</tool_response>
<|im_end|>
<|im_start|>assistant
```

Tool definitions go in the system turn (one compact `{"name","description","parameters"}` line each between `<tools>` and `</tools>`; with no system message the turn holds only that block). A request ends with `<|im_start|>assistant\n`. Reserved tags written inside message content are defused (`< |im_end|>`) so a user cannot end a turn. Generated output is parsed from token ids: `<think>…</think>` becomes `reasoning_content` (the field llama-server uses; Imperium does not read it yet), `<tool_call>` JSON becomes `tool_calls` (`finish_reason: "tool_calls"`; ids are `call_<request>_<index>`), and leading and trailing whitespace of each segment is dropped. A tool call whose JSON does not parse, or that is cut off, is returned as content text. Tool calls are parsed only when the request has tools. Generation stops at `<|im_end|>`, `<|endoftext|>` or `<|im_start|>`.

## NCM specifics (assumptions to confirm against the trained model)

- The decoder writes `k` tokens per pass. Output is streamed per concept. A `<|eoc|>` ends a concept early: tokens after it are dropped, and the concept is fed back as the tokens up to `<|eoc|>` followed by `<|pad|>`.
- Concepts are fixed `k`-token chunks from the start of the token stream, as in pretraining. The prompt's whole concepts are prefilled; its trailing partial concept (fewer than `k` tokens) stays pending and is forced, teacher-forced as in training, as the first tokens of the first decoded concept, which the decoder completes (those forced tokens are prompt, not output). Every path handles it: eager, graphed (the first concept is decoded eagerly anyway) and speculative (a first concept with pending tokens is decoded plainly). A prompt shorter than one concept is left-padded with `<|pad|>` to one.
- Sampling inside a concept uses `NcmLm::decode_concept_with`, which hands each position's logits to a callback (greedy unconstrained decoding stays on the device).

## Metrics

Every response has llama-server's `timings` object: `prompt_n`, `prompt_ms`, `prompt_per_second` (prompt processing) and `predicted_n`, `predicted_ms`, `predicted_per_second` (decoding), timed separately with a device sync, plus `cache_bytes`, `graph_capture_ms` (capturing the request's decode graph, counted in neither `prompt_ms` nor `predicted_ms`) and `decode_path` (below). Tokens are reference-tokenizer tokens (the NCM's `k` per pass are counted individually). `predicted_per_second` excludes the token baseline's first token, which comes out of the prompt pass. The streaming finish chunk carries `timings` and the usage chunk (with `include_usage`) repeats them.

## Grammar-constrained tool calls

The hook is `constrain::Constraint`: `allows(token)` is asked for the candidates the sampler tries, best logit first, and `advance(token)` follows each choice; no vocabulary-sized mask is built. `ToolCallGuard` is on for automatic tool selection: free text is unconstrained, and after `<tool_call>` every token must keep the text a prefix of one JSON object (a byte-level parser, `JsonState`), `</tool_call>` is allowed only once the object is closed, and special tokens and long runs of whitespace outside the object are refused, so a tool call is always syntactically valid JSON. With constraints active sampling looks at the top 256 allowed candidates.

For required tools and JSON responses, `SchemaGuard` constrains each token and validates the final reply. The supported subset includes objects with up to 64 declared properties and a `required` list, arrays with `items`, primitive JSON types, `const`, `enum` and `anyOf`. Only declared fields are generated, even when `additionalProperties` permits more. The server accepts `description` and `title` annotations. Unsupported keywords such as `pattern` are rejected.

Integer schemas accept decimal integers from `-9223372036854775808` through `18446744073709551615` inclusive. They exclude `-0` because the JSON parser interprets it as floating point. A `number` alternative can still accept larger values as floating point, which can lose precision.

String escapes must encode valid Unicode, so a lone surrogate is invalid. The grammar supports up to 1,024 simultaneous branches after merging identical continuations.

## Out of scope for now

Quantised KV cache (`--cache-type-k q8_0` warns), prompt reuse beyond each slot's previous request, parity tests against the training model (they need trained weights), and the 1M-context check (a launch option; the plan checks it separately).

## Tests

`cargo test -p cursus-server` (CPU, tiny configs, no network): chat rendering and parsing, JSON shapes including SSE chunks, the sampler and JSON constraint, both architectures' generation loops, weight save and load through the server, and in-process servers on ephemeral ports. `cursus-model`'s `tests/weights.rs` covers the weight file.

## Continuous batching (`--parallel N`)

With `--parallel N` above 1 the engine serves up to N requests at once (`src/batch.rs`), all on its one worker thread. Each slot has caches for `ctx-size / N` tokens and its own kept prompt prefixes. Every iteration starts queued requests on free slots (the slot whose kept prefix the prompt extends furthest, else the least recently used), runs one prefill chunk of one prefilling slot, so long prompts interleave with decoding, then one decode step over every decoding slot: one token each for the token baseline, one concept each for the NCM. The batched step runs the norms, input projections and MLPs over all rows at once and each slot's attention against its own caches. A request whose prompt equals one a slot is prefilling waits and is forked from it when that prefill ends (the caches are copied into its slot), so the samples of a self-consistency call are prefilled once. Tokens are chosen per request (own settings, seed and constraint). On CUDA the token baseline's unconstrained rows replay one captured graph per set of decoding slots (batched step plus the device sampler with one settings set and counter per row; up to 16 sets kept); constrained rows and the NCM step eagerly (TODO: NCM graphs per slot set), and self-speculation serves the one-slot engine only. `timings` add `queue_ms`, `mean_batch` and `forked`; `/props` adds `is_processing`, `n_processing` and `batching` (each slot's state and tokens, the queue, requests served, forks, mean batch). `--parallel 1` (the default) keeps the sequential engine unchanged. The NCM hybrid (a `[hybrid]` config) batches at block granularity: each slot has a fast decode session (`cursus_model::legacy::hybrid::FastSession`) with its own memory rings and open block; per iteration one batched block pass per pass mode (first pass, re-decode or recheck; rows = slots × block, acceptance per row on the device) and one batched autoregressive fill pass run over the slots due them, replayed from graphs per slot set on CUDA; prefill chunks of several slots go through one encoder pass, and identical prompts fork. Each request (one slot or many) restores the longest kept point the prompt extends (the last prompt and the end of its reply, at any offset in a block, as the k = 4 engine keeps them) and prefills the rest, and streams each block's tokens as it closes; constrained requests run in verified mode with the grammar scanning every check pass's tokens, `<tool_call>` switches a block to verified mode, and `timings.hybrid` reports blocks, mean first-pass accepted draft tokens, re-decodes, autoregressive tokens and whether the passes were graphed. Sampling applies temperature, top-k and top-p to the codes and, in verified mode, to the tokens (speculative sampling against the autoregressive path, on the device on CUDA).
