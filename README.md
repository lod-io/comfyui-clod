# ComfyUI CLōD Nodes

Custom ComfyUI nodes for **[CLōD](https://clod.io)** — generate video and images with **Seedance 2.5 / 2.6**, **Kling 4.0**, **MiniMax H3**, **Veo 3.1**, **FLUX.2**, **Seedream 5.5**, **GPT Image 2.6**, and **Nano Banana** through one OpenAI-compatible API key.

## Nodes Included

| Node | Display Name | CLōD Endpoint | Capabilities |
| :--- | :--- | :--- | :--- |
| `ClodVideoGenerate` | **CLōD Video Generate** | `POST /v1/videos` | Text-to-video & image-to-video (accepts ComfyUI `IMAGE` start/end frames or URL), async polling, downloads MP4 to output directory |
| `ClodImageGenerate` | **CLōD Image Generate** | `POST /v1/images/generations` | Text-to-image returning a native ComfyUI `IMAGE` tensor |

## Supported Models

### Video (`ClodVideoGenerate`)
- **ByteDance Seedance:** `clod/dreamina-seedance-2-6-261215`, `clod/dreamina-seedance-2-5-260628`, `clod/dreamina-seedance-2-5-flash-261115`, `clod/dreamina-seedance-2-0-260128`, `clod/dreamina-seedance-2-0-fast-260128`
- **Kling:** `clod/kling-4p0`, `clod/kling-4p0-flash`
- **MiniMax:** `clod/minimax-h3`, `clod/minimax-h3-highspeed`, `clod/minimax-h3-lite`
- **Google Veo:** `clod/google-veo-3-1`, `clod/google-veo-3-1-fast`, `clod/google-veo-3-1-lite`
- **Open & Other:** `clod/ltx-2p5`, `clod/vidu-q4`, `clod/vidu-q3-pro`, `clod/wan3p0-video`, `clod/happywan`

### Image (`ClodImageGenerate`)
- **FLUX:** `clod/flux-2-dev`, `clod/flux-1-schnell`
- **Seedream:** `clod/dola-seedream-5-5-261028`, `clod/dola-seedream-5-0-pro-260628`, `clod/dola-seedream-5-0-flash-260915`
- **OpenAI GPT Image:** `clod/gpt-image-2-6-flare`, `clod/gpt-image-2-6-sunburst`
- **Google Nano Banana:** `clod/google-nano-banana-3`, `clod/google-nano-banana-2-1`, `clod/google-gemini-3-pro-image`
- **MiniMax & Qwen:** `clod/minimax-h3-image`, `clod/minimax-h3-image-highspeed`, `clod/qwen-image-3-0-pro`, `clod/qwen-image-3-0`

You can also pass any model ID from `GET https://api.clod.io/v1/models` via the `custom_model` input.

## Installation

### Option 1: ComfyUI Manager / Comfy CLI
```bash
comfy node install clod
```

### Option 2: Manual Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lod-io/comfyui-clod.git
pip install -r comfyui-clod/requirements.txt
```

## Authentication

Get an API key at [app.clod.io](https://app.clod.io) (includes free daily image and video generations with no credit card required).

Set your key via environment variable (recommended):
```bash
export CLOD_API_KEY="your-clod-api-key"
```
Or paste it directly into the optional `api_key` input on either node.

## Security

- **API key destination:** the API key (`CLOD_API_KEY` or the `api_key` input) is only ever sent to HTTPS URLs on `clod.io` or a subdomain of `clod.io` (for example `https://api.clod.io/v1`). The optional `base_url` input is checked against that allowlist, and `http://`, embedded credentials, IP addresses, localhost, and other hosts are rejected before any request is made.
- **Operator override:** set `CLOD_BASE_URL` (or `CLOD_API_BASE_URL`) to use a different CLōD API root. It is used when `base_url` is left at its default, and it must also be an HTTPS `clod.io` URL.
- **Downloads:** image URLs and video `download_url`s are fetched only from HTTPS `clod.io` / `*.clod.io` hosts, and every redirect is checked against the same allowlist. If a completed video job has no `download_url`, or one that is not on a CLōD host, the node downloads the MP4 from the authenticated `GET /v1/videos/{id}/content` endpoint instead.
- **Output folder:** `output_dir` on **CLōD Video Generate** must stay inside ComfyUI's output directory. Use an empty value for the output directory itself, or a relative subfolder such as `clod`. Absolute paths, `..` traversal, and symlinks that point outside the output directory are rejected, and the MP4 is never written through a symlink.
- **Errors:** API errors report the HTTP status and, when present, a short error `code`; raw response bodies are not included in error messages.

## Development & Tests

```bash
pytest
```

## Links
- Dashboard & API keys: https://app.clod.io
- Model catalog: https://app.clod.io/models
- OpenAPI spec: https://api.clod.io/openapi.json
- Docs: https://clod.io/docs
