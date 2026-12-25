"""HTTP client for the CLōD OpenAI-compatible API (https://api.clod.io/v1)."""

from __future__ import annotations

import ipaddress
import os
import re
import time
from typing import Any, Callable, Dict, Optional
from urllib.parse import urljoin, urlsplit

import requests

DEFAULT_BASE_URL = "https://api.clod.io/v1"

# Only HTTPS URLs on clod.io or one of its subdomains are ever contacted.
CLOD_ROOT_DOMAIN = "clod.io"
# Operator-only overrides for the API root.
BASE_URL_ENV_VARS = ("CLOD_BASE_URL", "CLOD_API_BASE_URL")
MAX_REDIRECTS = 5
_REDIRECT_STATUSES = (301, 302, 303, 307, 308)
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_HOSTNAME_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$")


class ClodAPIError(RuntimeError):
    """Raised when the CLōD API returns an error or a video job fails."""


def _is_clod_hostname(host: str) -> bool:
    if not host or not _HOSTNAME_RE.match(host):
        return False
    try:
        ipaddress.ip_address(host)
        return False  # IP literals are never allowed
    except ValueError:
        pass
    return host == CLOD_ROOT_DOMAIN or host.endswith("." + CLOD_ROOT_DOMAIN)


def validate_clod_url(url: Any, what: str = "URL") -> str:
    """Return ``url`` unchanged if it is an HTTPS URL on clod.io or *.clod.io.

    Rejects non-HTTPS schemes, embedded credentials (userinfo), IP literals,
    localhost, ports other than 443, and any host outside clod.io.
    """
    if not isinstance(url, str) or not url.strip():
        raise ClodAPIError(f"Invalid {what}: expected an https:// URL on clod.io.")
    candidate = url.strip()
    if any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in candidate) or "\\" in candidate:
        raise ClodAPIError(f"Invalid {what}: contains whitespace, control characters, or backslashes.")
    try:
        parts = urlsplit(candidate)
        port = parts.port
    except ValueError:
        raise ClodAPIError(f"Invalid {what}: could not be parsed.") from None
    if parts.scheme.lower() != "https":
        raise ClodAPIError(f"Invalid {what}: only https:// URLs on clod.io are allowed.")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ClodAPIError(f"Invalid {what}: URLs with embedded credentials are not allowed.")
    host = (parts.hostname or "").lower()
    if host.endswith("."):
        host = host[:-1]
    if port not in (None, 443):
        raise ClodAPIError(f"Invalid {what}: only the default HTTPS port (443) is allowed.")
    if not _is_clod_hostname(host):
        raise ClodAPIError(f"Invalid {what}: host must be clod.io or a subdomain of clod.io.")
    return candidate


def is_clod_url(url: Any) -> bool:
    try:
        validate_clod_url(url)
        return True
    except ClodAPIError:
        return False


def resolve_base_url(base_url: Optional[str] = None) -> str:
    """Pick and validate the API root.

    An explicit value other than the default (e.g. the node input) wins;
    otherwise the operator environment variables CLOD_BASE_URL /
    CLOD_API_BASE_URL are used, then the default. Whatever the source, the
    result must be an HTTPS clod.io URL.
    """
    candidate = (base_url or "").strip()
    if not candidate or candidate.rstrip("/") == DEFAULT_BASE_URL:
        for var in BASE_URL_ENV_VARS:
            env_val = os.environ.get(var, "").strip()
            if env_val:
                candidate = env_val
                break
    if not candidate:
        candidate = DEFAULT_BASE_URL
    return validate_clod_url(candidate, what="base_url").rstrip("/")


def _safe_job_id(job_id: Any) -> str:
    job_id = str(job_id)
    if not _SAFE_JOB_ID_RE.match(job_id):
        raise ClodAPIError("CLōD returned an invalid video job id.")
    return job_id


def _safe_token(value: Any) -> Optional[str]:
    if isinstance(value, str) and _SAFE_TOKEN_RE.match(value):
        return value
    return None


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
        base_url: Optional[str] = None,
        session: Optional[requests.Session] = None,
        timeout: float = 120.0,
    ) -> None:
        # Validate the destination before the key is read; never keep a non-CLōD root.
        self.base_url = resolve_base_url(base_url)
        self.api_key = resolve_api_key(api_key)
        self.session = session or requests.Session()
        self.timeout = timeout

    def _headers(self, authenticated: bool = True) -> Dict[str, str]:
        headers = {"User-Agent": "comfyui-clod/0.1.0"}
        if authenticated:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["Content-Type"] = "application/json"
        return headers

    def _request(
        self,
        method: str,
        url: str,
        *,
        authenticated: bool,
        json: Optional[Dict[str, Any]] = None,
        what: str = "URL",
    ) -> requests.Response:
        """Send a request, validating the URL and every redirect hop against the CLōD allowlist."""
        current = validate_clod_url(url, what=what)
        for _hop in range(MAX_REDIRECTS + 1):
            kwargs: Dict[str, Any] = {
                "headers": self._headers(authenticated),
                "timeout": self.timeout,
                "allow_redirects": False,
            }
            if method == "POST":
                kwargs["json"] = json
                resp = self.session.post(current, **kwargs)
            else:
                resp = self.session.get(current, **kwargs)
            status = getattr(resp, "status_code", None)
            if not (isinstance(status, int) and status in _REDIRECT_STATUSES):
                return resp
            location = resp.headers.get("Location") if hasattr(resp, "headers") else None
            if not isinstance(location, str) or not location.strip():
                raise ClodAPIError(f"CLōD returned a redirect ({status}) without a valid Location.")
            target = urljoin(current, location.strip())
            validate_clod_url(target, what="redirect target")
            if status == 303:
                method, json = "GET", None
            current = target
        raise ClodAPIError(f"Too many redirects (more than {MAX_REDIRECTS}).")

    def _raise_for_error(self, response: requests.Response) -> None:
        """Raise a sanitized error: HTTP status plus, at most, a short JSON error code.

        Raw response bodies and free-form messages are never copied into the exception.
        """
        if response.ok:
            return
        code = None
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            err = body.get("error", body)
            if isinstance(err, dict):
                for key in ("code", "type", "category"):
                    code = _safe_token(err.get(key))
                    if code:
                        break
        status = response.status_code
        raise ClodAPIError(f"CLōD API error ({status})" + (f": {code}" if code else ""))

    def generate_image(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /v1/images/generations"""
        resp = self._request(
            "POST", f"{self.base_url}/images/generations", authenticated=True, json=payload, what="base_url"
        )
        self._raise_for_error(resp)
        return resp.json()

    def create_video(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /v1/videos"""
        resp = self._request("POST", f"{self.base_url}/videos", authenticated=True, json=payload, what="base_url")
        self._raise_for_error(resp)
        return resp.json()

    def get_video(self, job_id: str) -> Dict[str, Any]:
        """GET /v1/videos/{id}"""
        resp = self._request(
            "GET", f"{self.base_url}/videos/{_safe_job_id(job_id)}", authenticated=True, what="base_url"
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
                err = job.get("error")
                cat = None
                if isinstance(err, dict):
                    cat = _safe_token(err.get("category")) or _safe_token(err.get("code"))
                raise ClodAPIError(
                    f"Video job {job_id} failed ({cat})" if cat else f"Video job {job_id} failed"
                )
            if time.monotonic() >= deadline:
                safe_status = _safe_token(status) or "unknown"
                raise ClodAPIError(
                    f"Timed out waiting for video job {job_id} after {timeout_seconds}s (last status: {safe_status})"
                )
            sleep_fn(max(0.1, poll_interval))

    def download_bytes(self, url: str, authenticated: bool = False) -> bytes:
        """Download binary content from an HTTPS CLōD URL (signed link or authenticated endpoint)."""
        validate_clod_url(url, what="download URL")
        resp = self._request("GET", url, authenticated=authenticated, what="download URL")
        self._raise_for_error(resp)
        return resp.content

    def download_video_content(self, job: Dict[str, Any]) -> bytes:
        """Download finished MP4 via a CLōD download_url, else GET /v1/videos/{id}/content."""
        download_url = job.get("download_url")
        if download_url and is_clod_url(download_url):
            return self.download_bytes(download_url, authenticated=False)
        # No download_url, or one that is not an HTTPS clod.io URL: never fetch it;
        # use the authenticated content endpoint on the validated API root instead.
        job_id = _safe_job_id(job["id"])
        return self.download_bytes(f"{self.base_url}/videos/{job_id}/content", authenticated=True)
