"""HTTP utilities with retry, backoff, and polite rate limiting."""

from __future__ import annotations

import time
from typing import Any

import httpx

DEFAULT_HEADERS = {
    "User-Agent": "NW-India-Weather-ML/0.1 (open-source meteorological research)",
    "Accept": "application/json, text/plain, */*",
}


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float = 45.0,
    max_retries: int = 5,
    base_sleep: float = 2.0,
) -> Any:
    """GET JSON with exponential backoff on transient failures, TLS timeouts, and HTTP 429."""
    last_err: Exception | None = None
    client_timeout = httpx.Timeout(timeout, connect=20.0)
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=client_timeout, follow_redirects=True) as client:
        for attempt in range(max_retries):
            try:
                resp = client.get(url, params=params)
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 62.0))
                    time.sleep(min(max(retry_after, 15.0), 70.0))
                    continue
                if 400 <= resp.status_code < 500:
                    resp.raise_for_status()
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as exc:
                if exc.response is not None and 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise RuntimeError(f"HTTP {exc.response.status_code} for {url}") from exc
                last_err = exc
                if attempt < max_retries - 1:
                    time.sleep(base_sleep * (2**attempt))
            except Exception as exc:
                last_err = exc
                if attempt < max_retries - 1:
                    time.sleep(base_sleep * (2**attempt))
    raise RuntimeError(f"Failed GET {url} after {max_retries} attempts: {last_err}")
