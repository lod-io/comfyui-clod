"""Unit tests for comfyui-clod nodes and Comfy Registry packaging."""

from __future__ import annotations

import base64
import io
import os
from types import SimpleNamespace
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import nodes
import pytest
from PIL import Image

from clod_client import ClodAPIError, ClodClient, resolve_api_key
from nodes import (
    IMAGE_MODELS,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    VIDEO_MODELS,
    ClodImageGenerate,
    ClodVideoGenerate,
    _comfy_image_to_data_uri,
)


def _make_png_b64(width: int = 8, height: int = 6) -> str:
    img = Image.new("RGB", (width, height), color=(120, 60, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mock_response(status_code: int = 200, json_data=None, content: bytes = b""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.json.return_value = json_data if json_data is not None else {}
    resp.content = content
    resp.text = str(json_data)
    return resp


def test_pyproject_comfy_registry_spec():
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)

    project = data["project"]
    assert project["name"] == "clod"
    assert "comfyui" not in project["name"].lower()
    assert project["version"] == "0.1.0"
    assert project["license"] == {"file": "LICENSE"}

    comfy = data["tool"]["comfy"]
    assert comfy["PublisherId"] == "lod-io"
    assert comfy["DisplayName"]
    assert "requires-comfyui" in comfy


def test_node_mappings_and_schemas():
    assert set(NODE_CLASS_MAPPINGS.keys()) == {"ClodVideoGenerate", "ClodImageGenerate"}
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == {"ClodVideoGenerate", "ClodImageGenerate"}

    img_inputs = ClodImageGenerate.INPUT_TYPES()
    assert "prompt" in img_inputs["required"]
    assert "model" in img_inputs["required"]

    vid_inputs = ClodVideoGenerate.INPUT_TYPES()
    assert "prompt" in vid_inputs["required"]
    assert "model" in vid_inputs["required"]
    assert "image" in vid_inputs["optional"]

    for m in VIDEO_MODELS + IMAGE_MODELS:
        assert m.startswith("clod/")
        assert "lip" not in m.lower()
        assert "upscal" not in m.lower()


def test_resolve_api_key(monkeypatch):
    monkeypatch.delenv("CLOD_API_KEY", raising=False)
    with pytest.raises(ClodAPIError):
        resolve_api_key("")

    monkeypatch.setenv("CLOD_API_KEY", "env-key-123")
    assert resolve_api_key("") == "env-key-123"
    assert resolve_api_key("explicit-key") == "explicit-key"


def test_image_generate_b64_json():
    session = MagicMock()
    session.post.return_value = _mock_response(
        200,
        json_data={
            "created": 1700000000,
            "data": [{"b64_json": _make_png_b64(16, 12), "revised_prompt": "A neon cat"}],
        },
    )
    client = ClodClient(api_key="test-key", session=session)
    node = ClodImageGenerate()
    tensor, revised = node.generate(
        prompt="neon cat",
        model="clod/flux-2-dev",
        size="1024x1024",
        seed=42,
        client=client,
    )

    assert revised == "A neon cat"
    assert tuple(tensor.shape) == (1, 12, 16, 3)
    call_kwargs = session.post.call_args.kwargs
    assert call_kwargs["json"]["model"] == "clod/flux-2-dev"
    assert call_kwargs["json"]["seed"] == 42
    assert call_kwargs["headers"]["Authorization"] == "Bearer test-key"


def test_image_generate_url_fallback():
    png_bytes = base64.b64decode(_make_png_b64(10, 10))
    session = MagicMock()
    session.post.return_value = _mock_response(
        200,
        json_data={"created": 1700000000, "data": [{"url": "https://cdn.clod.io/img.png"}]},
    )
    session.get.return_value = _mock_response(200, content=png_bytes)

    client = ClodClient(api_key="test-key", session=session)
    tensor, revised = ClodImageGenerate().generate(
        prompt="sunset",
        model="clod/dola-seedream-5-5-261028",
        aspect_ratio="16:9",
        client=client,
    )
    assert revised == "sunset"
    assert tuple(tensor.shape) == (1, 10, 10, 3)
    assert session.post.call_args.kwargs["json"]["aspect_ratio"] == "16:9"


def test_video_generate_t2v_and_i2v(tmp_path, monkeypatch):
    # output_dir must live inside ComfyUI's output directory.
    monkeypatch.setattr(nodes, "folder_paths", SimpleNamespace(get_output_directory=lambda: str(tmp_path)))
    session = MagicMock()
    session.post.return_value = _mock_response(
        200,
        json_data={"id": "vid_123", "status": "queued", "model": "clod/dreamina-seedance-2-6-261215"},
    )
    session.get.side_effect = [
        _mock_response(200, json_data={"id": "vid_123", "status": "in_progress", "progress": 50}),
        _mock_response(
            200,
            json_data={
                "id": "vid_123",
                "status": "completed",
                "download_url": "https://cdn.clod.io/vid_123.mp4",
            },
        ),
        _mock_response(200, content=b"FAKE_MP4_BYTES"),
    ]

    client = ClodClient(api_key="test-key", session=session)
    fake_frame = np.zeros((1, 8, 8, 3), dtype=np.float32)

    node = ClodVideoGenerate()
    video_path, download_url, job_id = node.generate(
        prompt="ocean waves at dusk",
        model="clod/dreamina-seedance-2-6-261215",
        seconds=5,
        aspect_ratio="16:9",
        resolution="720p",
        image=fake_frame,
        generate_audio=True,
        output_dir=str(tmp_path),
        poll_interval=0.01,
        client=client,
    )

    assert job_id == "vid_123"
    assert download_url == "https://cdn.clod.io/vid_123.mp4"
    assert os.path.exists(video_path)
    assert Path(video_path).read_bytes() == b"FAKE_MP4_BYTES"

    post_payload = session.post.call_args.kwargs["json"]
    assert post_payload["model"] == "clod/dreamina-seedance-2-6-261215"
    assert post_payload["image"].startswith("data:image/png;base64,")
    assert post_payload["generate_audio"] is True


def test_video_poll_failed_raises():
    session = MagicMock()
    session.get.return_value = _mock_response(
        200,
        json_data={
            "id": "vid_fail",
            "status": "failed",
            "error": {"category": "content_filter", "message": "Prompt blocked"},
        },
    )
    client = ClodClient(api_key="test-key", session=session)
    with pytest.raises(ClodAPIError, match="content_filter"):
        client.poll_video("vid_fail", poll_interval=0.01, sleep_fn=lambda _: None)


def test_comfy_image_to_data_uri():
    arr = np.ones((1, 4, 4, 3), dtype=np.float32) * 0.5
    uri = _comfy_image_to_data_uri(arr)
    assert uri.startswith("data:image/png;base64,")
