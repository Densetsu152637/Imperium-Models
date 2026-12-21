# Imperium Diffusion

Imperium Diffusion is a standalone local image-generation service for Imperium's
existing `media_image` client. It exposes the OpenAI Images API over HTTP and loads
only model artifacts named in an operator-owned TOML file. The service is separate
from the P9 voice sidecar. It does not download models or accept model paths from
requests.

## Requirements

- Python 3.11 or newer.
- A locally available Diffusers directory containing `model_index.json`, or a local
  `.safetensors` checkpoint with a local Diffusers configuration directory.
- A supported Stable Diffusion or Stable Diffusion XL artifact. Model files and their
  licenses are supplied and reviewed by the operator.
- For generation, install the project with its optional `inference` dependencies in
  the Python environment used to serve it. ML imports are lazy.

## Configure

Start with [examples/local.toml](examples/local.toml). Paths are local filesystem paths;
relative model and config paths are resolved from the TOML file's directory. Each model
entry has a unique request-facing `id`, an artifact `path`, and a `family` (`sd` or
`sdxl`). A single-file checkpoint also needs `config` pointing to its local Diffusers
configuration directory. Directory artifacts may set `variant = "fp16"` to select
FP16 weights. This is separate from runtime `dtype` and does not apply to single-file
checkpoints; all configured weight-bearing components must have matching FP16 files or
supported sharded indexes. For sharded weights, use the canonical index names
`diffusion_pytorch_model.safetensors.index.json` for Diffusers UNet/VAE components and
`model.safetensors.index.json` for other components. Add `.fp16` before `.json` for an
FP16 variant, for example `diffusion_pytorch_model.safetensors.index.fp16.json`.
Canonical ordering also works when the model path contains dots. The server binds only
to IPv4 loopback (`127.0.0.1`). Choose a free port and use the same port in Imperium's
endpoint configuration.

For a single-file Stable Diffusion model, if its local config declares a
`safety_checker`, the config directory must also provide local safety checker weights
and `feature_extractor` configuration. These components are loaded locally; do not
remove them from the config to bypass safety filtering. If the model config declares an
`image_encoder`, provide the local `image_encoder/config.json` and its safetensors
weights, or the canonical `model.safetensors.index.json` with its listed shards.

Set `token_env` to the name of an environment variable to require a bearer token. Put
the secret in that variable before starting the process; the value is never stored in
the TOML file. If configured but unset or blank, startup fails. Leaving `token_env`
unset disables bearer authentication, so keep the listener on loopback.

Settings include device and runtime dtype selection, idle unload duration, request timeout, and
a maximum generated pixel count. Automatic device selection prefers CUDA, then MPS,
then CPU. CPU uses float32. Configure limits to fit the machine; request bounds do not
guarantee that a chosen model fits available memory.

## Serve

From `models/diffusion`, install the project and optional inference dependencies into
your chosen Python 3.11+ environment, then run:

```console
python -m pip install '.[inference]'
python -m imperium_diffusion serve --config examples/local.toml
```

The process prints `Imperium Diffusion listening on http://127.0.0.1:<port>` after
startup. Stop it with Ctrl+C (or send SIGTERM on platforms that support it); it stops
accepting requests, cooperatively cancels active inference, and closes the server and
runtime cleanly.
This is an external local process: Imperium does not install, supervise, or start it.
Keep it running while using the configured image backend.

## Connect Imperium

Imperium's image backend uses an OpenAI-compatible base URL and a model ID. For the
default example port, add the endpoint and select it for image generation:

```toml
[endpoints.local-diffusion]
base_url = "http://127.0.0.1:7861/v1"

[media.image]
backend = "openai"
endpoint = "local-diffusion"
model = "local-sd"
```

The `model` value must match an `id` in the service's `[[models]]` entries. If bearer
authentication is enabled, configure the endpoint credential using Imperium's existing
endpoint secret mechanism. The media client sends one request to
`POST /v1/images/generations` with `model`, `prompt`, `n = 1`, `size`, and
`response_format = "b64_json"`; the service returns base64 PNG data in
`data[0].b64_json`. In Imperium-App, configure the image backend under `[media.image]`
and the OpenAI-compatible service under `[endpoints.<id>]`.

## HTTP interface and limits

- `GET /health` reports service readiness without model paths or secrets.
- `GET /v1/models` lists configured request-facing model IDs.
- `POST /v1/images/generations` accepts the Images API request above, plus optional
  `seed`, `steps`, `guidance_scale`, and `negative_prompt`. One image is supported.
- `POST /v1/models/unload` unloads the active model and accepts an empty JSON object.
- Request bodies are limited to 64 KiB; at most eight connections are admitted and
  inbound reads and response writes each have a five-second timeout. Model generation
  has its own configured deadline.
- The server requires the exact loopback Host for its listener, does not enable CORS,
  and rejects transfer-encoded request bodies. It is intended for a local client, not
  browser or network-facing deployment.
- Image dimensions must be multiples of eight, from 64 through 2048 per side, and
  within the configured pixel cap. Prompts are limited to 4096 characters; steps and
  guidance are bounded. The default request size is 1024x1024; if `max_pixels` is set
  below 1048576, Imperium callers must provide explicit width and height whose product
  fits the cap. Unsupported fields and unknown model IDs are rejected.
- Requests are serialized. A concurrent generation receives a busy response. Switching
  model IDs unloads the prior pipeline before loading the selected one. Idle timeout
  can release a warm pipeline; set `idle_seconds = 0` to disable idle eviction.

Errors use an OpenAI-style JSON error object with a stable category and message. Logs
must not include prompts, bearer tokens, or local model paths. The service does not
disable the pipeline's safety filtering.

## Model handling

Only configure artifacts you trust. Directory artifacts must use standard Diffusers
components for the declared family; single-file checkpoints require a local config.
Custom executable model code and remote model identifiers are not supported. The service
does not fetch, convert, or redistribute weights. Check each model's license and local
hardware requirements before configuring it. The validator reads local JSON metadata,
Safetensors headers, and shard indexes without loading tensor data. Sharded indexes must
include a `metadata` object and a nonempty `weight_map` whose shard names match the
component. Safetensors header metadata is optional; when present, its values must be
strings. Index names must use the canonical forms listed above for FP16 variants.
