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
    from .clod_client import DEFAULT_BASE_URL, ClodClient
except ImportError:
    from clod_client import DEFAULT_BASE_URL, ClodClient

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


def _resolve_output_dir(output_dir: str) -> str:
    if output_dir and output_dir.strip():
        target = output_dir.strip()
    elif folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
        target = folder_paths.get_output_directory()
    else:
        target = os.path.join(tempfile.gettempdir(), "comfyui_clod")
    os.makedirs(target, exist_ok=True)
    return target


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
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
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
        clod = client or ClodClient(api_key=api_key, base_url=base_url)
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
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "output_dir": ("STRING", {"default": ""}),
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
        clod = client or ClodClient(api_key=api_key, base_url=base_url)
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
        target_dir = _resolve_output_dir(output_dir)
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in job_id)
        video_path = os.path.join(target_dir, f"clod_{safe_id}.mp4")
        with open(video_path, "wb") as f:
            f.write(mp4_bytes)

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
