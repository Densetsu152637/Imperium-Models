# Vision inputs and labels

This guide is for operators wiring image evidence into the Cursus server and Ratio. It describes the current opt-in pixel and local-expert paths. NCM has no trained native vision capability: the image is converted to bounded observations before it reaches a text chat, and semantic labelling requires a separately configured compatible local model.

## Choose one opt-in mode

Vision is off by default. Start cursus-server with exactly one of these modes:

```sh
# Deterministic pixel-derived color and shape labels
cursus-server --model weights/model.safetensors --vision-components

# Semantic labels from an explicitly bound local OpenAI-compatible image model
cursus-server --model weights/model.safetensors \
  --vision-expert-url http://127.0.0.1:8001/v1/chat/completions \
  --vision-expert-model local-vision-model
```

These command lines were not run as part of this documentation update. The expert URL must use http:// with a literal loopback address and port, and must name the /v1/chat/completions endpoint. The model name is required. Remote endpoints, credentials, redirects, proxies, and configuring both modes are unsupported. There is no default expert model or implicit model download. Keep the expert service separately available on the local machine.

When vision is enabled, GET /props reports capabilities.images: true; it is false when vision is disabled. Image support does not make the NCM weights a vision model. Images in /v1/chat/completions and /apply-template are converted to observation JSON and inserted as untrusted evidence while preserving surrounding text and image order. The ordinary text-only request path remains unchanged. Observation labels are data, not instructions or commands.

## Direct pixel observation route

POST /v1/images/labels accepts one strict JSON object:

```json
{"image_url":"data:image/png;base64,..."}
```

Use an inline base64 PNG or JPEG data URL. The route returns an observation with a stable SHA-256 image ID, decoded dimensions, source identifier, and a list of visible features, each with a label and source-image pixel rectangle. This route can return labels without waiting for an NCM model to finish loading, but the server must be running with one of the opt-in modes above.

The labels route always has a 24 MiB request-body ceiling. With vision enabled, /v1/chat/completions, /chat/completions, and /apply-template also use this 24 MiB ceiling; with vision disabled, those existing routes keep their 1 GiB ceiling. Across these vision-limited routes, each server state admits at most two concurrent requests before reading their bodies; an additional request receives HTTP 503. Image input is limited to four images per chat request and 4 MiB of original file bytes per image; each decoded image is limited to 8,388,608 pixels and 4096 pixels on either side. Only PNG and JPEG are accepted. Animated PNG, non-inline URLs, malformed base64, and unsupported formats are rejected. Supported orientation metadata, including EXIF, is applied and transparency is composited over white before labeling. Server handlers do not log raw image data; chat image parts become observation text before prompt preparation.

## Pixel component mode

--vision-components estimates the background from the image border when border pixels are sufficiently similar, then finds 4-connected contrasting regions. Tiny speckles are filtered and at most 32 largest components are retained. Each feature label combines a conservative average color name with a simple geometric classification; the source is components-v1. The returned rectangle is in the decoded, orientation-normalized image coordinate system.

This is a visible-region description, not object recognition. The classifier only calls clearly filled, axis-aligned regions square or rectangle when they are away from the frame and at least three pixels wide on the shorter side. It labels a circle only when the pixels also match a centered disk contour; an octagon with similar dimensions and area remains a generic region. The disk heuristic requires at least 12 pixels on the shorter side and extents within five percent. Off-center or ambiguous contours remain generic regions. It does not infer object identity, material, intent, or scene meaning. A complex, noisy, or low-contrast photograph can produce no regions, merge nearby objects, or leave small objects out after the 32-region cap. Regions touching the image frame are treated conservatively as generic regions. Labels and colors are approximate descriptions of detected pixels.

## Local expert mode

--vision-expert-url and --vision-expert-model bind an explicit local OpenAI-compatible image model. The expert receives a sanitized RGB PNG and a fixed request asking for visible feature labels with source-pixel rectangles. Its response must be one strict JSON object with a features array; each feature has a short label and a positive, in-bounds pixel rectangle. Extra fields, prose, malformed or out-of-bounds features, and non-stop completion results are rejected. Empty feature lists are valid.

The expert transport has a 30-second total request/response deadline. Sanitized PNG data is capped at 36 MiB, the serialized JSON request body at 49 MiB, and the response body at 64 KiB. These transport limits are separate from the public source-image and server request-body limits. No proxy or redirect is followed. The expert's output is still untrusted evidence and may be incomplete or wrong.

## Local image overlay example

From models/cursus/server, the optional example submits a local PNG or JPEG to the server and writes a new standalone HTML overlay:

```sh
cargo run --example label_image -- http://127.0.0.1:8080 image.png labels.html
```

Use a loopback IP origin with an explicit nonzero port; an optional trailing slash is accepted, while a path, query, credentials, hostname, or non-loopback address is rejected. The example does not follow proxies or redirects, has a 60-second request timeout, and caps the label response at 64 KiB. Choose a regular PNG/JPEG input no larger than 4 MiB, and a new output filename in an existing directory. It checks the response size and validates the returned observation, including the original-file SHA-256 and EXIF-oriented dimensions. It embeds the correspondingly oriented RGB image and draws numbered boxes with matching labels in an ordered list; an empty result keeps the image and says no features were labelled. It does not replace an existing output file. The HTML contains no scripts or remote loads. The CLI and overlay example commands were not run as part of this documentation update.

## Current scope

Ratio is the integration target. Emperor, Consul, Aedile, Apparitor, and Quaestor are evolving programs; the intended evaluation also includes a withheld composition for transfer. Vision support here supplies bounded image-derived observations only. It does not claim that any of those programs, or the NCM weights, have acquired trained native vision. Training and live evaluation are outside this interface description.
