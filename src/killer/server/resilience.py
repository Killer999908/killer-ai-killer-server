"""Resilience helpers: retries, stale-context handling, and multi-source fact merging.

Provides utilities for hardening the assistant against network failures,
stale data, and conflicting facts from multiple sources.
Everything stays on this machine.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


def retry(fn: Callable, *args, max_attempts: int = 3, delay: float = 1.0, **kwargs) -> Any:
    """Retry a function call with exponential backoff.

    Returns the result on success, or raises the last exception.
    """
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            logger.warning("Retry %d/%d failed: %s", attempt + 1, max_attempts, exc)
            if attempt < max_attempts - 1:
                time.sleep(delay * (2 ** attempt))
    if last_exc is not None:
        raise last_exc
    return None


def retry_safe(fn: Callable, *args, default: Any = None, max_attempts: int = 3, delay: float = 1.0, **kwargs) -> Any:
    """Retry a function call, returning default on failure instead of raising."""
    try:
        return retry(fn, *args, max_attempts=max_attempts, delay=delay, **kwargs)
    except Exception:
        return default


def is_stale(ts: float, max_age_seconds: float = 3600) -> bool:
    """Check if a timestamp is older than max_age_seconds."""
    return (time.time() - ts) > max_age_seconds


def filter_stale(items: list[dict[str, Any]], ts_key: str = "ts", max_age_seconds: float = 3600) -> list[dict[str, Any]]:
    """Filter out stale items based on timestamp."""
    return [item for item in items if not is_stale(item.get(ts_key, 0), max_age_seconds)]


def merge_facts(sources: list[list[str]], dedup: bool = True) -> list[str]:
    """Merge facts from multiple sources with deduplication.

    sources: list of lists of fact strings.
    Returns a merged, deduplicated list (preserving order).
    """
    seen = set()
    merged = []
    for source in sources:
        for fact in source:
            key = fact.strip().lower()
            if dedup and key in seen:
                continue
            seen.add(key)
            merged.append(fact)
    return merged


def merge_dicts(sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple dict sources, later sources overriding earlier ones."""
    result = {}
    for source in sources:
        if isinstance(source, dict):
            result.update(source)
    return result


def safe_call(fn: Callable, *args, default: Any = None, **kwargs) -> Any:
    """Call a function safely, returning default on any exception."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        logger.debug("Safe call failed: %s", exc)
        return default


def validate_fact(fact: str, min_len: int = 8, max_len: int = 180) -> bool:
    """Validate a fact string for storage."""
    if not isinstance(fact, str):
        return False
    fact = fact.strip()
    if len(fact) < min_len or len(fact) > max_len:
        return False
    # Reject secrets
    secret_patterns = ["password", "otp", "api key", "token", "secret", "card number"]
    lower = fact.lower()
    return not any(p in lower for p in secret_patterns)


def deduplicate_facts(facts: list[str]) -> list[str]:
    """Remove duplicate facts (case-insensitive)."""
    seen = set()
    out = []
    for f in facts:
        key = f.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


if __name__ == "__main__":
    print("resilience module loaded")
    print("merge_facts test:", merge_facts([["a", "b"], ["b", "c"]]))
    print("is_stale test:", is_stale(time.time() - 7200, 3600))
