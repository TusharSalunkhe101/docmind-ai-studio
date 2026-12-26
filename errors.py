"""Error classification, secret redaction, timeout/retry wrapper, and full-page error screens."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import re
import time
import traceback
import uuid
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

import streamlit as st

from db import DatabaseError
from security import (
    FileValidationError,
    RateLimitExceededError,
    SecurityError,
    ValidationError,
    escape_html,
)

logger = logging.getLogger("docmind.errors")

T = TypeVar("T")

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"tvly-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[^\s'\"]+"),
]


class MissingAPIKeyError(Exception):
    """Raised when the required LLM provider API key is missing."""


class InvalidAPIKeyError(Exception):
    """Raised when the LLM provider rejects the configured API key."""


class NetworkConnectionError(Exception):
    """Raised when network/DNS connectivity to an external service fails."""


class OperationTimeoutError(TimeoutError):
    """Raised when an AI, search, or embedding call exceeds its hard timeout."""


class GoogleAuthError(Exception):
    """Raised when Google OIDC login fails or is cancelled."""


class SessionExpiredError(Exception):
    """Raised when a user session exceeds the inactivity timeout."""


class PageNotFoundError(Exception):
    """Raised when a requested page route does not exist."""


@dataclass
class ClassifiedError:
    """User-safe structured representation of an exception."""

    code: str
    icon: str
    title: str
    message: str
    fix: str
    ref_id: str
    retry_after: Optional[int] = None


def redact_secrets(text: str) -> str:
    """Redact potential API keys, tokens, or passwords from any log or debug string."""
    cleaned = text or ""
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def is_debug_mode() -> bool:
    """Return True only when DEBUG=true is explicitly set in environment."""
    return os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes"}


def classify_error(exc: BaseException) -> ClassifiedError:
    """Classify an exception into a safe, user-friendly error descriptor."""
    ref_id = uuid.uuid4().hex[:8].upper()
    raw_msg = redact_secrets(str(exc))
    lower_msg = raw_msg.lower()
    exc_name = type(exc).__name__.lower()

    # 1. Session expired
    if isinstance(exc, SessionExpiredError):
        return ClassifiedError(
            code="SESSION_EXPIRED",
            icon="⏳",
            title="Session expired",
            message="Your session timed out due to inactivity to keep your workspace secure.",
            fix="Sign in again to continue right where you left off.",
            ref_id=ref_id,
        )

    # 2. Google login failed / cancelled
    if isinstance(exc, GoogleAuthError) or (
        "oauth" in lower_msg or "oidc" in lower_msg or "access_denied" in lower_msg
    ):
        return ClassifiedError(
            code="GOOGLE_AUTH_FAILED",
            icon="🔐",
            title="Google sign-in didn't complete",
            message="Google login was cancelled or could not be verified.",
            fix="Try signing in with Google again, or check your .streamlit/secrets.toml OAuth settings.",
            ref_id=ref_id,
        )

    # 3. Page not found
    if isinstance(exc, PageNotFoundError):
        return ClassifiedError(
            code="PAGE_NOT_FOUND",
            icon="🧭",
            title="Page not found",
            message="We couldn't find the workspace page you requested.",
            fix="Return to Home and pick one of the four AI tools from the sidebar.",
            ref_id=ref_id,
        )

    # 4. File validation / PDF errors
    if isinstance(exc, FileValidationError) or (
        "pdf" in lower_msg and ("corrupt" in lower_msg or "stream" in lower_msg or "eof" in lower_msg)
    ):
        return ClassifiedError(
            code="FILE_ERROR",
            icon="📄",
            title="Couldn't process that file",
            message=raw_msg or "The uploaded file is unsupported, too large, or corrupted.",
            fix="Upload a valid .pdf or .txt file under 10 MB (up to 5 files per user).",
            ref_id=ref_id,
        )

    # 5. Database errors
    if isinstance(exc, DatabaseError) or "sqlite" in lower_msg:
        return ClassifiedError(
            code="DATABASE_ERROR",
            icon="🗄️",
            title="Storage temporarily unavailable",
            message="We hit an unexpected issue reading or saving workspace data.",
            fix="Wait a few seconds and click Try again. Your existing files remain safe.",
            ref_id=ref_id,
        )

    # 6. Missing or invalid API key
    if isinstance(exc, (MissingAPIKeyError, InvalidAPIKeyError)) or any(
        k in lower_msg
        for k in (
            "api_key_invalid",
            "invalid api key",
            "incorrect api key",
            "api key not valid",
            "authenticationerror",
            "401 unauthorized",
            "permission_denied",
        )
    ):
        return ClassifiedError(
            code="API_KEY_ERROR",
            icon="🔑",
            title="Invalid or missing API key",
            message=raw_msg
            if isinstance(exc, MissingAPIKeyError)
            else "The AI provider rejected the configured API key.",
            fix="Check GOOGLE_API_KEY (or OPENAI_API_KEY) in your .env file and reload the app.",
            ref_id=ref_id,
        )

    # 7. Rate limit or quota exceeded
    if isinstance(exc, RateLimitExceededError) or any(
        k in lower_msg
        for k in ("rate limit", "ratelimit", "quota", "resource_exhausted", "429", "too many requests")
    ):
        retry_after = getattr(exc, "retry_after", None) or 60
        return ClassifiedError(
            code="RATE_LIMIT",
            icon="🚦",
            title="Rate limit or quota reached",
            message=raw_msg if isinstance(exc, RateLimitExceededError) else "Too many AI requests were sent in a short window.",
            fix=f"Please wait about {retry_after} seconds before retrying, or switch providers in the sidebar.",
            ref_id=ref_id,
            retry_after=retry_after,
        )

    # 8. Request timeout
    if isinstance(exc, (OperationTimeoutError, TimeoutError, concurrent.futures.TimeoutError)) or (
        "timed out" in lower_msg or "timeout" in lower_msg or "deadline exceeded" in lower_msg
    ):
        return ClassifiedError(
            code="TIMEOUT",
            icon="⏱️",
            title="This is taking too long.",
            message="The AI service or web search didn't respond within the timeout window.",
            fix="Try a shorter prompt or fewer documents, then click Try again.",
            ref_id=ref_id,
        )

    # 9. Network / no internet
    if isinstance(exc, (NetworkConnectionError, ConnectionError)) or any(
        k in lower_msg or k in exc_name
        for k in (
            "connectionerror",
            "connecttimeout",
            "name resolution",
            "getaddrinfo",
            "nodename nor servname",
            "failed to establish a new connection",
            "network is unreachable",
            "dns",
            "connection refused",
            "connection reset",
        )
    ):
        return ClassifiedError(
            code="NETWORK_ERROR",
            icon="📡",
            title="Can't reach the network. Check your connection.",
            message="DocMind couldn't connect to the AI provider or search service.",
            fix="Verify your internet connection, firewall, or proxy settings, then click Try again.",
            ref_id=ref_id,
        )

    # 10. Validation or security errors
    if isinstance(exc, (ValidationError, SecurityError)):
        return ClassifiedError(
            code="SECURITY_OR_VALIDATION",
            icon="🛡️",
            title="Request blocked for safety",
            message=raw_msg or "The submitted input did not pass validation checks.",
            fix="Review your input and ensure it follows length and file guidelines.",
            ref_id=ref_id,
        )

    # 11. Unknown error (log full details privately; show only reference ID)
    logger.error("Unhandled error [ref=%s]: %s", ref_id, redact_secrets(traceback.format_exc()))
    return ClassifiedError(
        code="UNKNOWN_ERROR",
        icon="⚠️",
        title="Something went wrong",
        message=f"An unexpected error occurred while processing your request (Reference ID: {ref_id}).",
        fix="Try again or return to Home. If this persists, check your application logs with the reference ID.",
        ref_id=ref_id,
    )


def render_error_page(
    exc: BaseException,
    *,
    home_page_key: str = "Home",
    allow_home: bool = True,
) -> None:
    """Render a full-page, mobile-friendly error screen without exposing raw stack traces."""
    info = classify_error(exc)
    safe_icon = escape_html(info.icon)
    safe_title = escape_html(info.title)
    safe_msg = escape_html(info.message)
    safe_fix = escape_html(info.fix)
    safe_ref = escape_html(info.ref_id)

    html_block = "\n".join(
        line.strip()
        for line in f"""
        <div class="dm-error-card" role="alert">
            <div class="dm-error-icon">{safe_icon}</div>
            <h2 class="dm-error-title">{safe_title}</h2>
            <p class="dm-error-message">{safe_msg}</p>
            <div class="dm-error-fix">
                <strong>How to fix:</strong> {safe_fix}
            </div>
            <div class="dm-error-ref">Reference ID: <code>{safe_ref}</code></div>
        </div>
        """.splitlines()
        if line.strip()
    )
    st.markdown(html_block, unsafe_allow_html=True)

    def _on_go_home() -> None:
        st.session_state["current_page"] = home_page_key
        st.session_state["sidebar_nav_radio"] = home_page_key

    col1, col2 = st.columns(2)
    with col1:
        st.button("🔄 Try again", use_container_width=True, type="primary", key=f"err_retry_{info.ref_id}")
    with col2:
        if allow_home:
            st.button(
                "🏠 Go to Home",
                use_container_width=True,
                key=f"err_home_{info.ref_id}",
                on_click=_on_go_home,
            )

    if is_debug_mode():
        with st.expander("Technical details (DEBUG=true)", expanded=False):
            st.code(redact_secrets(traceback.format_exc()), language="text")


def _is_retryable(exc: BaseException) -> bool:
    info = classify_error(exc)
    return info.code in {"NETWORK_ERROR", "TIMEOUT"}


def run_with_timeout_and_retry(
    fn: Callable[[], T],
    *,
    timeout_seconds: float = 45.0,
    max_retries: int = 2,
    slow_threshold_seconds: float = 15.0,
    show_slow_banner: bool = False,
    operation_label: str = "Processing request",
) -> T:
    """
    Execute a blocking I/O or LLM call with a hard timeout and exponential backoff retries.
    If show_slow_banner is True and execution exceeds slow_threshold_seconds, displays
    a non-blocking status notice with Keep waiting / Retry guidance.
    """
    last_exc: Optional[BaseException] = None
    slow_placeholder = st.empty() if show_slow_banner else None

    for attempt in range(max_retries + 1):
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fn)
        start = time.monotonic()
        shown_slow = False

        try:
            while True:
                elapsed = time.monotonic() - start
                remaining = timeout_seconds - elapsed
                if remaining <= 0:
                    future.cancel()
                    raise OperationTimeoutError(
                        f"{operation_label} timed out after {int(timeout_seconds)} seconds."
                    )

                if show_slow_banner and not shown_slow and elapsed >= slow_threshold_seconds:
                    shown_slow = True
                    with slow_placeholder.container():
                        st.warning("This is taking longer than usual…")
                        c1, c2 = st.columns(2)
                        with c1:
                            st.button(
                                "⏳ Keep waiting",
                                key=f"keep_wait_{attempt}_{int(start)}",
                                use_container_width=True,
                                disabled=True,
                                help="Continuing in the background up to the safety timeout.",
                            )
                        with c2:
                            if st.button(
                                "🔄 Retry",
                                key=f"slow_retry_{attempt}_{int(start)}",
                                use_container_width=True,
                            ):
                                future.cancel()
                                st.rerun()

                try:
                    result = future.result(timeout=min(0.4, remaining))
                    if slow_placeholder is not None:
                        slow_placeholder.empty()
                    return result
                except concurrent.futures.TimeoutError:
                    continue
        except BaseException as exc:
            last_exc = exc
            if slow_placeholder is not None:
                slow_placeholder.empty()
            if attempt < max_retries and _is_retryable(exc):
                backoff = float(2**attempt)
                logger.warning(
                    "%s failed (attempt %d/%d), retrying in %.1fs: %s",
                    operation_label,
                    attempt + 1,
                    max_retries + 1,
                    backoff,
                    redact_secrets(str(exc)),
                )
                time.sleep(backoff)
                continue
            raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    assert last_exc is not None
    raise last_exc
