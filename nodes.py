"""ComfyUI custom nodes for CLōD video and image generation."""

from __future__ import annotations

import base64
import io
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    from .clod_client import DEFAULT_BASE_URL, ClodClient, resolve_base_url
except ImportError:
    from clod_client import DEFAULT_BASE_URL, ClodClient, resolve_base_url

try:
    import torch
except ImportError:  # pragma: no cover - allows headless unit testing without torch
    torch = None

try:
    import folder_paths  # type: ignore
except ImportError:  # pragma: no cover - ComfyUI runtime module
    folder_paths = None


# Verified model IDs from https://app.clod.io/models.json
VIDEO_MODELS: List[str] = [
    "clod/dreamina-seedance-2-6-261215",
    "clod/dreamina-seedance-2-5-260628",
    "clod/dreamina-seedance-2-5-flash-261115",
    "clod/dreamina-seedance-2-0-260128",
    "clod/dreamina-seedance-2-0-fast-260128",
    "clod/kling-4p0",
    "clod/kling-4p0-flash",
    "clod/minimax-h3",
    "clod/minimax-h3-highspeed",
    "clod/minimax-h3-lite",
    "clod/google-veo-3-1",
    "clod/google-veo-3-1-fast",
    "clod/google-veo-3-1-lite",
    "clod/ltx-2p5",
    "clod/vidu-q4",
    "clod/vidu-q3-pro",
    "clod/wan3p0-video",
    "clod/happywan",
]

IMAGE_MODELS: List[str] = [
    "clod/flux-2-dev",
    "clod/flux-1-schnell",
    "clod/dola-seedream-5-5-261028",
    "clod/dola-seedream-5-0-pro-260628",
    "clod/dola-seedream-5-0-flash-260915",
    "clod/gpt-image-2-6-flare",
    "clod/gpt-image-2-6-sunburst",
    "clod/google-nano-banana-3",
    "clod/google-nano-banana-2-1",
    "clod/google-gemini-3-pro-image",
    "clod/minimax-h3-image",
    "clod/minimax-h3-image-highspeed",
    "clod/qwen-image-3-0-pro",
    "clod/qwen-image-3-0",
]


def _pil_to_comfy_image(img: Image.Image) -> Any:
    """Convert a PIL RGB image to a ComfyUI IMAGE tensor of shape (1, H, W, 3)."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    batch = np.expand_dims(arr, axis=0)
    if torch is not None:
        return torch.from_numpy(batch)
    return batch


def _comfy_image_to_data_uri(image_tensor: Any) -> str:
    """Convert the first frame of a ComfyUI IMAGE tensor (B, H, W, C) to a PNG data URI."""
    if hasattr(image_tensor, "detach"):
        arr = image_tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(image_tensor)

    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _output_root() -> str:
    """ComfyUI's output directory, or a fallback for standalone runs / unit tests."""
    if folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
        return os.path.abspath(folder_paths.get_output_directory())
    return os.path.abspath(os.path.join(tempfile.gettempdir(), "comfyui_clod"))


def _is_within(root_real: str, path: str) -> bool:
    """True if ``path`` resolves (following symlinks) to ``root_real`` or inside it."""
    resolved = os.path.realpath(path)
    try:
        return os.path.commonpath([root_real, resolved]) == root_real
    except ValueError:  # different drives (Windows)
        return False


def _resolve_output_dir(output_dir: str) -> str:
    """Resolve ``output_dir`` and keep it strictly inside ComfyUI's output directory.

    Empty means the output directory itself. Relative values are resolved against
    it; absolute values are accepted only if they point inside it. ``..``
    traversal and symlinks that resolve outside are rejected with ValueError
    before any directory is created.
    """
    root = _output_root()
    value = (output_dir or "").strip()
    if "\x00" in value:
        raise ValueError("output_dir must not contain NUL characters.")
    if not value:
        target = root
    elif os.path.isabs(value):
        target = os.path.normpath(value)
    else:
        target = os.path.normpath(os.path.join(root, value))

    root_real = os.path.realpath(root)
    if not _is_within(root_real, target):
        raise ValueError(
            f"output_dir must stay inside the ComfyUI output directory ({root}); got {output_dir!r}."
        )

    os.makedirs(root, exist_ok=True)
    os.makedirs(target, exist_ok=True)
    # Re-check after creation in case a path component was swapped for a symlink.
    if not _is_within(os.path.realpath(root), target):
        raise ValueError(
            f"output_dir must stay inside the ComfyUI output directory ({root}); got {output_dir!r}."
        )
    return target


def _output_file_path(target_dir: str, filename: str) -> str:
    """Return the path for ``filename`` inside ``target_dir``, rejecting escapes and symlinks."""
    if os.path.basename(filename) != filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid output filename: {filename!r}")
    path = os.path.join(target_dir, filename)
    root_real = os.path.realpath(_output_root())
    if os.path.islink(path):
        raise ValueError(f"Refusing to write through a symlink: {path}")
    if not _is_within(root_real, target_dir) or not _is_within(root_real, path):
        raise ValueError(f"Output file must stay inside the ComfyUI output directory ({root_real}).")
    return path


def _write_output_file(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` without following a symlink at the final component."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def _make_client(api_key: str, base_url: str) -> ClodClient:
    """Build a client after validating base_url, so the API key is only ever sent to CLōD hosts."""
    checked = resolve_base_url(base_url)
    return ClodClient(api_key=api_key, base_url=checked)


class ClodImageGenerate:
    """Generate images with FLUX.2, Seedream 5.5, GPT Image 2.6, Nano Banana, and more via CLōD."""

    CATEGORY = "CLōD"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "revised_prompt")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (IMAGE_MODELS, {"default": "clod/flux-2-dev"}),
                "size": (
                    ["1024x1024", "1024x1536", "1536x1024", "1280x720", "720x1280", "2K", "4K"],
                    {"default": "1024x1024"},
                ),
            },
            "optional": {
                "aspect_ratio": (
                    ["auto", "1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"],
                    {"default": "auto"},
                ),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "custom_model": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "base_url": (
                    "STRING",
                    {
                        "default": DEFAULT_BASE_URL,
                        "tooltip": "HTTPS URL on clod.io or *.clod.io only. Leave default to use CLOD_BASE_URL.",
                    },
                ),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        size: str = "1024x1024",
        aspect_ratio: str = "auto",
        negative_prompt: str = "",
        seed: int = -1,
        custom_model: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        client: Optional[ClodClient] = None,
    ) -> Tuple[Any, str]:
        clod = client or _make_client(api_key, base_url)
        selected_model = custom_model.strip() or model

        payload: Dict[str, Any] = {
            "model": selected_model,
            "prompt": prompt,
            "n": 1,
            "response_format": "b64_json",
        }
        if aspect_ratio and aspect_ratio != "auto":
            payload["aspect_ratio"] = aspect_ratio
        elif size:
            payload["size"] = size
        if negative_prompt.strip():
            payload["negative_prompt"] = negative_prompt.strip()
        if seed >= 0:
            payload["seed"] = seed

        res = clod.generate_image(payload)
        items = res.get("data") or []
        if not items:
            raise RuntimeError("CLōD returned no image data.")

        item = items[0]
        if item.get("b64_json"):
            img_bytes = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            # download_bytes refuses any URL that is not HTTPS on clod.io / *.clod.io.
            img_bytes = clod.download_bytes(item["url"], authenticated=False)
        else:
            raise RuntimeError("CLōD image response contained neither b64_json nor url.")

        pil_img = Image.open(io.BytesIO(img_bytes))
        tensor = _pil_to_comfy_image(pil_img)
        revised_prompt = item.get("revised_prompt") or prompt
        return (tensor, revised_prompt)


class ClodVideoGenerate:
    """Generate text-to-video or image-to-video clips with Seedance 2.5/2.6, Kling 4.0, MiniMax H3, Veo 3.1, and more via CLōD."""

    CATEGORY = "CLōD"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "download_url", "job_id")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (VIDEO_MODELS, {"default": "clod/dreamina-seedance-2-6-261215"}),
                "seconds": ("INT", {"default": 5, "min": 2, "max": 15}),
                "aspect_ratio": (
                    ["auto", "16:9", "9:16", "1:1", "4:3", "3:4"],
                    {"default": "16:9"},
                ),
                "resolution": (
                    ["auto", "480p", "720p", "1080p"],
                    {"default": "auto"},
                ),
            },
            "optional": {
                "image": ("IMAGE",),
                "end_frame": ("IMAGE",),
                "image_url": ("STRING", {"default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "generate_audio": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "custom_model": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "base_url": (
                    "STRING",
                    {
                        "default": DEFAULT_BASE_URL,
                        "tooltip": "HTTPS URL on clod.io or *.clod.io only. Leave default to use CLOD_BASE_URL.",
                    },
                ),
                "output_dir": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Subfolder inside the ComfyUI output directory. Paths outside it are rejected.",
                    },
                ),
                "poll_interval": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 60.0}),
                "timeout_seconds": ("INT", {"default": 600, "min": 30, "max": 3600}),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        seconds: int = 5,
        aspect_ratio: str = "16:9",
        resolution: str = "auto",
        image: Any = None,
        end_frame: Any = None,
        image_url: str = "",
        negative_prompt: str = "",
        generate_audio: bool = False,
        seed: int = -1,
        custom_model: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        output_dir: str = "",
        poll_interval: float = 5.0,
        timeout_seconds: int = 600,
        client: Optional[ClodClient] = None,
    ) -> Tuple[str, str, str]:
        # Validate the destination before any network call or directory creation.
        target_dir = _resolve_output_dir(output_dir)
        clod = client or _make_client(api_key, base_url)
        selected_model = custom_model.strip() or model

        payload: Dict[str, Any] = {
            "model": selected_model,
            "prompt": prompt,
            "seconds": seconds,
        }
        if aspect_ratio and aspect_ratio != "auto":
            payload["aspect_ratio"] = aspect_ratio
        if resolution and resolution != "auto":
            payload["resolution"] = resolution
        if image is not None:
            payload["image"] = _comfy_image_to_data_uri(image)
        elif image_url.strip():
            payload["image"] = image_url.strip()
        if end_frame is not None:
            payload["end_frame"] = _comfy_image_to_data_uri(end_frame)
        if negative_prompt.strip():
            payload["negative_prompt"] = negative_prompt.strip()
        if generate_audio:
            payload["generate_audio"] = True
        if seed >= 0:
            payload["seed"] = seed

        created = clod.create_video(payload)
        job_id = created["id"]

        if created.get("status") == "completed":
            finished = created
        else:
            finished = clod.poll_video(
                job_id,
                poll_interval=poll_interval,
                timeout_seconds=float(timeout_seconds),
            )

        mp4_bytes = clod.download_video_content(finished)
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(job_id))
        video_path = _output_file_path(target_dir, f"clod_{safe_id}.mp4")
        _write_output_file(video_path, mp4_bytes)

        download_url = finished.get("download_url") or f"{clod.base_url}/videos/{job_id}/content"
        return (video_path, download_url, job_id)


NODE_CLASS_MAPPINGS = {
    "ClodVideoGenerate": ClodVideoGenerate,
    "ClodImageGenerate": ClodImageGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ClodVideoGenerate": "CLōD Video Generate",
    "ClodImageGenerate": "CLōD Image Generate",
}
