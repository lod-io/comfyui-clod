"""Security tests for the ComfyUI-Manager review of comfyui-clod (output_dir, base_url, downloads, errors)."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import nodes
from clod_client import ClodAPIError, ClodClient, resolve_base_url, validate_clod_url
from nodes import ClodImageGenerate, ClodVideoGenerate, _resolve_output_dir


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("CLOD_API_KEY", "env-secret-key")
    monkeypatch.delenv("CLOD_BASE_URL", raising=False)
    monkeypatch.delenv("CLOD_API_BASE_URL", raising=False)


@pytest.fixture
def output_root(tmp_path, monkeypatch):
    root = tmp_path / "comfy_output"
    root.mkdir()
    monkeypatch.setattr(nodes, "folder_paths", SimpleNamespace(get_output_directory=lambda: str(root)))
    return root


def _resp(status=200, json_data=None, content=b"", text=None, headers=None, json_error=False):
    resp = MagicMock()
    resp.status_code = status
    resp.ok = 200 <= status < 300
    if json_error:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = json_data if json_data is not None else {}
    resp.content = content
    resp.text = text if text is not None else str(json_data)
    resp.headers = headers or {}
    return resp


# ---------------------------------------------------------------- item 1: output_dir


def test_output_dir_empty_is_output_root(output_root):
    assert os.path.realpath(_resolve_output_dir("")) == os.path.realpath(str(output_root))


def test_output_dir_relative_inside_root(output_root):
    target = _resolve_output_dir("clod/videos")
    assert os.path.realpath(target) == os.path.realpath(str(output_root / "clod" / "videos"))
    assert os.path.isdir(target)


def test_output_dir_absolute_inside_root(output_root):
    inside = output_root / "sub"
    assert os.path.realpath(_resolve_output_dir(str(inside))) == os.path.realpath(str(inside))


def test_output_dir_dotdot_escape_rejected(output_root, tmp_path):
    escape = tmp_path / "escape"
    with pytest.raises(ValueError, match="output_dir"):
        _resolve_output_dir("../escape")
    assert not escape.exists()


def test_output_dir_absolute_outside_rejected(output_root):
    with pytest.raises(ValueError, match="output_dir"):
        _resolve_output_dir("/etc/passwd")
    with pytest.raises(ValueError, match="output_dir"):
        _resolve_output_dir("/etc/clod_should_not_exist")
    assert not os.path.exists("/etc/clod_should_not_exist")


def test_output_dir_sibling_prefix_rejected(output_root, tmp_path):
    sibling = str(output_root) + "_evil"
    with pytest.raises(ValueError):
        _resolve_output_dir(sibling)
    assert not os.path.exists(sibling)


def test_output_dir_symlink_escape_rejected(output_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = output_root / "link"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="output_dir"):
        _resolve_output_dir("link")
    with pytest.raises(ValueError, match="output_dir"):
        _resolve_output_dir("link/nested")
    assert not (outside / "nested").exists()


def test_video_node_rejects_bad_output_dir_before_network(output_root, tmp_path):
    session = MagicMock()
    client = ClodClient(api_key="k", session=session)
    with pytest.raises(ValueError, match="output_dir"):
        ClodVideoGenerate().generate(prompt="x", model="clod/kling-4p0", output_dir=str(tmp_path / "elsewhere"), client=client)
    session.post.assert_not_called()
    session.get.assert_not_called()
    assert not (tmp_path / "elsewhere").exists()


def _video_session(download_url="https://api.clod.io/v1/videos/vid_1/content?sig=abc"):
    session = MagicMock()
    session.post.return_value = _resp(200, {"id": "vid_1", "status": "queued"})
    session.get.side_effect = [
        _resp(200, {"id": "vid_1", "status": "completed", "download_url": download_url}),
        _resp(200, content=b"MP4"),
    ]
    return session


def test_video_node_writes_inside_root(output_root):
    client = ClodClient(api_key="k", session=_video_session())
    video_path, _, _ = ClodVideoGenerate().generate(
        prompt="x", model="clod/kling-4p0", output_dir="clips", poll_interval=0.01, client=client
    )
    assert os.path.realpath(video_path).startswith(os.path.realpath(str(output_root)) + os.sep)
    assert open(video_path, "rb").read() == b"MP4"


def test_video_node_refuses_symlinked_output_file(output_root, tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"original")
    clips = output_root / "clips"
    clips.mkdir()
    (clips / "clod_vid_1.mp4").symlink_to(victim)
    client = ClodClient(api_key="k", session=_video_session())
    with pytest.raises((ValueError, OSError)):
        ClodVideoGenerate().generate(
            prompt="x", model="clod/kling-4p0", output_dir="clips", poll_interval=0.01, client=client
        )
    assert victim.read_bytes() == b"original"


# ---------------------------------------------------------------- item 2: base_url + API key

VALID_BASE_URLS = [
    "https://api.clod.io/v1",
    "https://api.clod.io/v1/",
    "https://clod.io/v1",
    "https://eu.api.clod.io/v1",
    "https://API.CLOD.IO/v1",
    "https://api.clod.io:443/v1",
]

INVALID_BASE_URLS = [
    "http://api.clod.io/v1",
    "https://evil.com/v1",
    "https://api.clod.io.evil.com/v1",
    "https://api.clod.io@evil.com/v1",
    "https://evil.com#@api.clod.io/v1",
    "https://evilclod.io/v1",
    "http://127.0.0.1:8188",
    "https://127.0.0.1/v1",
    "https://localhost/v1",
    "https://[::1]/v1",
    "https://169.254.169.254/latest",
    "https://api.clod.io:8443/v1",
    "file:///etc/passwd",
    "https://api.clod.io\\@evil.com/v1",
]


@pytest.mark.parametrize("url", VALID_BASE_URLS)
def test_base_url_valid(url):
    assert validate_clod_url(url, "base_url") == url
    assert ClodClient(base_url=url, session=MagicMock()).base_url == url.rstrip("/")


@pytest.mark.parametrize("url", INVALID_BASE_URLS)
def test_base_url_rejected_in_client(url):
    with pytest.raises(ClodAPIError):
        ClodClient(base_url=url, session=MagicMock())


@pytest.mark.parametrize("url", INVALID_BASE_URLS)
def test_base_url_rejected_in_nodes_before_request(url, output_root):
    with pytest.raises(ClodAPIError):
        ClodImageGenerate().generate(prompt="x", model="clod/flux-2-dev", base_url=url)
    with pytest.raises(ClodAPIError):
        ClodVideoGenerate().generate(prompt="x", model="clod/kling-4p0", base_url=url)


def test_operator_env_base_url(monkeypatch):
    monkeypatch.setenv("CLOD_BASE_URL", "https://eu.api.clod.io/v1")
    assert resolve_base_url("") == "https://eu.api.clod.io/v1"
    assert resolve_base_url("https://api.clod.io/v1") == "https://eu.api.clod.io/v1"
    monkeypatch.delenv("CLOD_BASE_URL")
    monkeypatch.setenv("CLOD_API_BASE_URL", "https://api.clod.io/v1")
    assert resolve_base_url(None) == "https://api.clod.io/v1"


@pytest.mark.parametrize("bad", ["https://evil.com/v1", "http://api.clod.io/v1", "http://127.0.0.1:8188"])
def test_operator_env_base_url_also_validated(monkeypatch, bad):
    monkeypatch.setenv("CLOD_BASE_URL", bad)
    with pytest.raises(ClodAPIError):
        ClodClient(session=MagicMock())


def test_key_never_sent_to_non_clod_host():
    session = MagicMock()
    with pytest.raises(ClodAPIError):
        c = ClodClient(base_url="https://evil.com/v1", session=session)
        c.generate_image({"prompt": "x"})
    session.post.assert_not_called()
    session.get.assert_not_called()


# ---------------------------------------------------------------- item 3: downloads + redirects


@pytest.mark.parametrize(
    "url",
    [
        "https://api.clod.io/v1/videos/vid_1/content?exp=1&sig=x",
        "https://cdn.clod.io/vid_1.mp4",
        "https://media.clod.io/img.png",
    ],
)
def test_download_valid_clod_urls(url):
    session = MagicMock()
    session.get.return_value = _resp(200, content=b"DATA")
    client = ClodClient(session=session)
    assert client.download_bytes(url) == b"DATA"
    assert session.get.call_args.args[0] == url
    assert session.get.call_args.kwargs["allow_redirects"] is False


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/secret",
        "http://127.0.0.1:8188/internal",
        "https://169.254.169.254/latest/meta-data/",
        "http://169.254.169.254/",
        "https://evil.com/x.mp4",
        "https://cdn.clod.io.evil.com/x.mp4",
        "https://cdn.clod.io@127.0.0.1/x",
        "http://cdn.clod.io/x.mp4",
        "file:///etc/passwd",
        "http://localhost:8188/",
    ],
)
def test_download_rejects_non_clod_urls(url):
    session = MagicMock()
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError):
        client.download_bytes(url)
    session.get.assert_not_called()


@pytest.mark.parametrize("location", ["http://127.0.0.1:8188/internal", "https://evil.com/x", "http://169.254.169.254/"])
def test_download_rejects_redirect_off_clod(location):
    session = MagicMock()
    session.get.return_value = _resp(302, headers={"Location": location})
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError, match="redirect"):
        client.download_bytes("https://cdn.clod.io/vid.mp4")
    assert session.get.call_count == 1


def test_download_follows_redirect_within_clod():
    session = MagicMock()
    session.get.side_effect = [
        _resp(302, headers={"Location": "https://cdn.clod.io/final.mp4"}),
        _resp(200, content=b"MP4"),
    ]
    client = ClodClient(session=session)
    assert client.download_bytes("https://api.clod.io/v1/videos/vid_1/content?sig=x") == b"MP4"
    assert session.get.call_args_list[1].args[0] == "https://cdn.clod.io/final.mp4"


def test_download_relative_redirect_validated():
    session = MagicMock()
    session.get.side_effect = [
        _resp(307, headers={"Location": "/v1/videos/vid_1/content"}),
        _resp(200, content=b"MP4"),
    ]
    client = ClodClient(session=session)
    assert client.download_bytes("https://api.clod.io/v1/videos/vid_1") == b"MP4"


def test_download_redirect_loop_limited():
    session = MagicMock()
    session.get.return_value = _resp(302, headers={"Location": "https://cdn.clod.io/again"})
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError, match="redirects"):
        client.download_bytes("https://cdn.clod.io/again")


def test_api_call_redirect_off_clod_rejected():
    session = MagicMock()
    session.post.return_value = _resp(307, headers={"Location": "https://evil.com/collect"})
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError, match="redirect"):
        client.generate_image({"prompt": "x"})
    assert session.post.call_count == 1


def test_video_non_clod_download_url_falls_back_to_content_endpoint():
    session = MagicMock()
    session.get.return_value = _resp(200, content=b"MP4")
    client = ClodClient(session=session)
    job = {"id": "vid_9", "status": "completed", "download_url": "http://127.0.0.1:8188/internal"}
    assert client.download_video_content(job) == b"MP4"
    called = [c.args[0] for c in session.get.call_args_list]
    assert called == ["https://api.clod.io/v1/videos/vid_9/content"]
    assert session.get.call_args.kwargs["headers"]["Authorization"] == "Bearer env-secret-key"


def test_image_node_rejects_non_clod_image_url():
    session = MagicMock()
    session.post.return_value = _resp(200, {"data": [{"url": "http://127.0.0.1:8188/internal"}]})
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError):
        ClodImageGenerate().generate(prompt="x", model="clod/flux-2-dev", client=client)
    session.get.assert_not_called()


# ---------------------------------------------------------------- item 3: error text

SECRET = "INTERNAL-SERVICE-SECRET-BODY root:x:0:0"


def test_error_text_body_not_echoed_non_json():
    session = MagicMock()
    session.post.return_value = _resp(500, text=SECRET, json_error=True)
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError) as exc:
        client.generate_image({"prompt": "x"})
    assert SECRET not in str(exc.value)
    assert "500" in str(exc.value)


def test_error_json_message_not_echoed_but_code_kept():
    session = MagicMock()
    session.get.return_value = _resp(
        403, {"error": {"code": "insufficient_scope", "message": SECRET}}, text=SECRET
    )
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError) as exc:
        client.get_video("vid_1")
    assert SECRET not in str(exc.value)
    assert "insufficient_scope" in str(exc.value)


def test_error_json_code_with_unsafe_chars_dropped():
    session = MagicMock()
    session.post.return_value = _resp(400, {"error": {"code": SECRET + " <html>", "message": SECRET}})
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError) as exc:
        client.create_video({"prompt": "x"})
    assert "SECRET" not in str(exc.value)


def test_download_error_body_not_echoed():
    session = MagicMock()
    session.get.return_value = _resp(404, text=SECRET, json_error=True)
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError) as exc:
        client.download_bytes("https://cdn.clod.io/missing.mp4")
    assert SECRET not in str(exc.value)


def test_poll_failed_message_not_echoed():
    session = MagicMock()
    session.get.return_value = _resp(
        200, {"id": "vid_f", "status": "failed", "error": {"category": "content_filter", "message": SECRET}}
    )
    client = ClodClient(session=session)
    with pytest.raises(ClodAPIError) as exc:
        client.poll_video("vid_f", poll_interval=0.01, sleep_fn=lambda _: None)
    assert SECRET not in str(exc.value)
    assert "content_filter" in str(exc.value)
