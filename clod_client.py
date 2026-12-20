"""HTTP client for the CLōD OpenAI-compatible API (https://api.clod.io/v1)."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, Optional

import requests

DEFAULT_BASE_URL = "https://api.clod.io/v1"


class ClodAPIError(RuntimeError):
    """Raised when the CLōD API returns an error or a video job fails."""


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve API key from explicit input or CLOD_API_KEY environment variable."""
    key = (api_key or "").strip() or os.environ.get("CLOD_API_KEY", "").strip()
    if not key:
        raise ClodAPIError(
            "Missing CLōD API key. Set the CLOD_API_KEY environment variable or "
            "provide api_key in the node input. Get a key at https://app.clod.io"
        )
    return key


class ClodClient:
    """Minimal, dependency-light client for CLōD image and video endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        session: Optional[requests.Session] = None,
        timeout: float = 120.0,
    ) -> None:
        self.api_key = resolve_api_key(api_key)
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "comfyui-clod/0.1.0",
        }

    def _raise_for_error(self, response: requests.Response) -> None:
        if response.ok:
            return
        detail = response.text
        try:
            body = response.json()
            err = body.get("error", body)
            if isinstance(err, dict):
                msg = err.get("message") or str(err)
                code = err.get("code") or err.get("category")
                detail = f"{code}: {msg}" if code else msg
        except ValueError:
            pass
        raise ClodAPIError(f"CLōD API error ({response.status_code}): {detail}")

    def generate_image(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /v1/images/generations"""
        resp = self.session.post(
            f"{self.base_url}/images/generations",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        self._raise_for_error(resp)
        return resp.json()

    def create_video(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /v1/videos"""
        resp = self.session.post(
            f"{self.base_url}/videos",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        self._raise_for_error(resp)
        return resp.json()

    def get_video(self, job_id: str) -> Dict[str, Any]:
        """GET /v1/videos/{id}"""
        resp = self.session.get(
            f"{self.base_url}/videos/{job_id}",
            headers=self._headers(),
            timeout=self.timeout,
        )
        self._raise_for_error(resp)
        return resp.json()

    def poll_video(
        self,
        job_id: str,
        poll_interval: float = 5.0,
        timeout_seconds: float = 600.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> Dict[str, Any]:
        """Poll GET /v1/videos/{id} until status is completed or failed."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            job = self.get_video(job_id)
            status = job.get("status")
            if status == "completed":
                return job
            if status == "failed":
                err = job.get("error") or {}
                if isinstance(err, dict):
                    msg = err.get("message") or str(err)
                    cat = err.get("category") or err.get("code")
                    raise ClodAPIError(
                        f"Video job {job_id} failed ({cat}): {msg}" if cat else f"Video job {job_id} failed: {msg}"
                    )
                raise ClodAPIError(f"Video job {job_id} failed: {err}")
            if time.monotonic() >= deadline:
                raise ClodAPIError(
                    f"Timed out waiting for video job {job_id} after {timeout_seconds}s (last status: {status})"
                )
            sleep_fn(max(0.1, poll_interval))

    def download_bytes(self, url: str, authenticated: bool = False) -> bytes:
        """Download binary content from a signed URL or authenticated CLōD endpoint."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if authenticated else {}
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        self._raise_for_error(resp)
        return resp.content

    def download_video_content(self, job: Dict[str, Any]) -> bytes:
        """Download finished MP4 via download_url or GET /v1/videos/{id}/content."""
        download_url = job.get("download_url")
        if download_url:
            return self.download_bytes(download_url, authenticated=False)
        job_id = job["id"]
        return self.download_bytes(f"{self.base_url}/videos/{job_id}/content", authenticated=True)
