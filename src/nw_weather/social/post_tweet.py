"""Automated daily X/Twitter poster for NW India IMD Extremes (zero external OAuth deps).

Posts daily tweets (`plains`, `himalayas`, `delhi`, and optional `rain_24h`) using X API v2
(`POST https://api.twitter.com/2/tweets`) with standard-library OAuth 1.0a HMAC-SHA1 signing.

Required GitHub Secrets / env vars (skips safely with exit 0 if not yet configured):
  - X_API_KEY
  - X_API_SECRET
  - X_ACCESS_TOKEN
  - X_ACCESS_TOKEN_SECRET
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import httpx

from nw_weather.config import DATA_DIR
from nw_weather.ingest.imd_extremes import fetch_imd_daily_extremes

logger = logging.getLogger(__name__)

TWEET_API_URL = "https://api.twitter.com/2/tweets"
LAST_POSTED_PATH = DATA_DIR / "imd" / "last_tweeted_date.txt"
POST_ORDER = ["plains", "himalayas", "delhi", "rain_24h"]


def _pct(val: str) -> str:
    return urllib.parse.quote(val, safe="~")


def _oauth1_header(
    method: str,
    url: str,
    api_key: str,
    api_secret: str,
    access_token: str,
    access_secret: str,
) -> str:
    oauth_params = {
        "oauth_consumer_key": api_key,
        "oauth_nonce": secrets.token_hex(16),
        "oauth_signature_method": "HMAC-SHA1",
        "oauth_timestamp": str(int(time.time())),
        "oauth_token": access_token,
        "oauth_version": "1.0",
    }
    param_str = "&".join(f"{_pct(k)}={_pct(v)}" for k, v in sorted(oauth_params.items()))
    base_str = "&".join([method.upper(), _pct(url), _pct(param_str)])
    signing_key = f"{_pct(api_secret)}&{_pct(access_secret)}"
    digest = hmac.new(signing_key.encode("utf-8"), base_str.encode("utf-8"), hashlib.sha1).digest()
    oauth_params["oauth_signature"] = base64.b64encode(digest).decode("utf-8")
    header_parts = ", ".join(f'{_pct(k)}="{_pct(v)}"' for k, v in sorted(oauth_params.items()))
    return f"OAuth {header_parts}"


def _post_single_tweet(
    client: httpx.Client,
    text: str,
    api_key: str,
    api_secret: str,
    access_token: str,
    access_secret: str,
) -> dict:
    auth = _oauth1_header("POST", TWEET_API_URL, api_key, api_secret, access_token, access_secret)
    r = client.post(
        TWEET_API_URL,
        headers={"Authorization": auth, "Content-Type": "application/json"},
        content=json.dumps({"text": text}),
        timeout=20.0,
    )
    if r.status_code not in (200, 201):
        raise RuntimeError(f"X API {r.status_code}: {r.text}")
    return r.json()


def run_daily_tweet_job() -> None:
    payload = fetch_imd_daily_extremes()
    obs_date = payload.get("obs_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tweets = payload.get("tweets") or {}
    if not tweets:
        logger.warning("No tweets generated for %s; skipping.", obs_date)
        return

    # Guard against posting duplicates on the same date
    if LAST_POSTED_PATH.exists() and LAST_POSTED_PATH.read_text(encoding="utf-8").strip() == obs_date:
        logger.info("Tweets for %s already marked posted; skipping duplicate run.", obs_date)
        return

    api_key = os.getenv("X_API_KEY", "").strip()
    api_secret = os.getenv("X_API_SECRET", "").strip()
    access_token = os.getenv("X_ACCESS_TOKEN", "").strip()
    access_secret = os.getenv("X_ACCESS_TOKEN_SECRET", "").strip()

    if not all([api_key, api_secret, access_token, access_secret]):
        logger.info(
            "X API credentials not configured yet — prepared %d tweets for %s (%s) without posting.",
            len(tweets),
            obs_date,
            ", ".join(k for k in POST_ORDER if k in tweets),
        )
        return

    posted_ids: list[str] = []
    with httpx.Client() as client:
        for key in POST_ORDER:
            tw = tweets.get(key)
            if not tw:
                continue
            text = tw["text"]
            res = _post_single_tweet(client, text, api_key, api_secret, access_token, access_secret)
            tid = res.get("data", {}).get("id", "unknown")
            posted_ids.append(f"{key}:{tid}")
            logger.info("Posted [%s] (%d chars) -> tweet id %s", key, len(text), tid)
            time.sleep(2.5)

    LAST_POSTED_PATH.write_text(obs_date, encoding="utf-8")
    logger.info("Completed daily automated tweets for %s: %s", obs_date, ", ".join(posted_ids))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_daily_tweet_job()
