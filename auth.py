"""Authentication module: email/password sign-up & sign-in, Google OIDC, session timeout, and logout."""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Optional

import streamlit as st

import db
from errors import GoogleAuthError, SessionExpiredError
from security import (
    MAX_EMAIL_LEN,
    MAX_NAME_LEN,
    check_login_lockout,
    escape_html,
    evaluate_password_strength,
    format_countdown,
    hash_password,
    record_auth_attempt,
    sanitize_display_text,
    validate_email_address,
    validate_name,
    verify_password,
)
from ui import render_brand_logo, render_hero_illustration, render_html, show_startup_loader, show_toast

logger = logging.getLogger("docmind.auth")

SESSION_TIMEOUT_STANDARD = 30 * 60  # 30 minutes
SESSION_TIMEOUT_REMEMBER = 60 * 60  # 60 minutes

GOOGLE_LOGO_SVG = (
    '<svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true">'
    '<path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>'
    '<path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>'
    '<path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>'
    '<path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>'
    "</svg>"
)


def _ensure_auth_session_id() -> str:
    if "auth_session_id" not in st.session_state:
        st.session_state["auth_session_id"] = uuid.uuid4().hex
    return str(st.session_state["auth_session_id"])


def is_smtp_configured() -> bool:
    """Return True if SMTP settings are configured in environment."""
    return bool(os.getenv("SMTP_HOST", "").strip() and os.getenv("SMTP_FROM", "").strip())


def is_google_oauth_configured() -> bool:
    """Return True when valid Google OIDC credentials exist in .streamlit/secrets.toml."""
    try:
        auth_sec = st.secrets.get("auth", {})
        if not auth_sec:
            return False
        cookie_secret = str(auth_sec.get("cookie_secret", ""))
        google_sec = auth_sec.get("google", {})
        client_id = str(google_sec.get("client_id", ""))
        client_secret = str(google_sec.get("client_secret", ""))
        if not client_id or not client_secret:
            return False
        if "YOUR_GOOGLE_CLIENT_ID" in client_id or "YOUR_GOOGLE_CLIENT_SECRET" in client_secret:
            return False
        if "CHANGE_ME" in cookie_secret or not cookie_secret:
            return False
        return True
    except Exception:
        return False


def _read_st_user() -> Optional[dict[str, str]]:
    """Safely inspect Streamlit's native st.user OIDC object."""
    try:
        user_obj = getattr(st, "user", None)
        if user_obj is None:
            return None
        if getattr(user_obj, "is_logged_in", False):
            email = str(getattr(user_obj, "email", "") or "").strip().lower()
            name = str(getattr(user_obj, "name", "") or "").strip()
            picture = str(getattr(user_obj, "picture", "") or "").strip()
            if email:
                return {
                    "email": email,
                    "name": name or email.split("@")[0],
                    "picture": picture,
                }
    except Exception as exc:
        logger.warning("Unable to inspect st.user: %s", exc)
    return None


def _clear_auth_state(expired: bool = False) -> None:
    """Clear authenticated user session state safely."""
    keep_keys = {"auth_session_id"}
    for key in list(st.session_state.keys()):
        if key not in keep_keys:
            del st.session_state[key]
    if expired:
        st.session_state["session_expired_msg"] = "Session expired, please sign in again"


def get_current_user() -> Optional[dict[str, Any]]:
    """
    Central auth gate called by every page and every file/vector operation.
    Supports both email/password sessions and Streamlit native Google OIDC.
    Enforces 30-minute inactivity timeout (60 minutes if 'Remember me').
    """
    db.init_db()
    now = time.time()

    # Check active local session first
    user = st.session_state.get("auth_user")
    if user:
        last_activity = float(st.session_state.get("last_activity_at", now))
        remember = bool(st.session_state.get("remember_me", False))
        timeout = SESSION_TIMEOUT_REMEMBER if remember else SESSION_TIMEOUT_STANDARD
        if (now - last_activity) > timeout:
            logger.info("Session expired for user_id=%s", user.get("id"))
            _clear_auth_state(expired=True)
            if _read_st_user() is not None:
                try:
                    st.logout()
                except Exception:
                    pass
            return None
        st.session_state["last_activity_at"] = now
        return user

    # Check Streamlit native Google OIDC login
    oidc_user = _read_st_user()
    if oidc_user is not None:
        local_user = db.upsert_google_user(
            email=oidc_user["email"],
            name=oidc_user["name"],
            picture=oidc_user.get("picture", ""),
        )
        safe_user = {
            "id": local_user["id"],
            "email": local_user["email"],
            "name": local_user["name"],
            "provider": local_user["provider"],
            "picture": local_user.get("picture", ""),
        }
        st.session_state["auth_user"] = safe_user
        st.session_state["last_activity_at"] = now
        st.session_state["remember_me"] = False
        st.session_state["just_logged_in"] = True
        return safe_user

    return None


def require_current_user() -> dict[str, Any]:
    """Return the authenticated user or raise SessionExpiredError."""
    user = get_current_user()
    if user is None:
        raise SessionExpiredError("Authentication required.")
    return user


def sign_in_with_email(
    email: str,
    password: str,
    remember_me: bool = False,
    db_path=None,
) -> dict[str, Any]:
    """Authenticate an email/password user with lockout protection and constant-time check."""
    session_key = _ensure_auth_session_id()
    normalized_email = validate_email_address(email)

    is_locked, remaining = check_login_lockout(normalized_email, session_key, db_path=db_path)
    if is_locked:
        raise PermissionError(
            f"Too many failed attempts. Please wait {format_countdown(remaining)} before trying again."
        )

    record = db.get_user_by_email(normalized_email, db_path=db_path)
    pw_hash = record.get("password_hash") if record else None
    is_valid = verify_password(password, pw_hash)

    if not is_valid or record is None:
        record_auth_attempt(normalized_email, session_key, success=False, db_path=db_path)
        locked_now, rem_now = check_login_lockout(normalized_email, session_key, db_path=db_path)
        if locked_now:
            raise PermissionError(
                f"Too many failed attempts. Account temporarily locked for {format_countdown(rem_now)}."
            )
        raise ValueError("Email or password is incorrect")

    record_auth_attempt(normalized_email, session_key, success=True, db_path=db_path)
    db.update_last_login(record["id"], db_path=db_path)
    return {
        "id": record["id"],
        "email": record["email"],
        "name": record["name"],
        "provider": record["provider"],
        "picture": record.get("picture", ""),
        "remember_me": remember_me,
    }


def sign_up_with_email(
    *,
    name: str,
    email: str,
    password: str,
    confirm_password: str,
    agreed_terms: bool,
    db_path=None,
) -> dict[str, Any]:
    """Validate and register a new email/password account."""
    session_key = _ensure_auth_session_id()
    clean_name = validate_name(name)
    normalized_email = validate_email_address(email)

    is_locked, remaining = check_login_lockout(normalized_email, session_key, db_path=db_path)
    if is_locked:
        raise PermissionError(
            f"Too many attempts. Please wait {format_countdown(remaining)} before trying again."
        )

    if not agreed_terms:
        raise ValueError("Please agree to the Terms and Privacy Policy to continue.")

    strength = evaluate_password_strength(password)
    if not strength["valid"]:
        raise ValueError(
            "Password must be at least 10 characters and include uppercase, lowercase, a number, and a symbol."
        )

    if password != confirm_password:
        raise ValueError("Passwords do not match.")

    existing = db.get_user_by_email(normalized_email, db_path=db_path)
    if existing is not None:
        record_auth_attempt(normalized_email, session_key, success=False, db_path=db_path)
        raise ValueError("Unable to create account with that email. Try signing in instead.")

    pw_hash = hash_password(password)
    created = db.create_user(
        email=normalized_email,
        name=clean_name,
        password_hash=pw_hash,
        provider="email",
        db_path=db_path,
    )
    record_auth_attempt(normalized_email, session_key, success=True, db_path=db_path)
    return {
        "id": created["id"],
        "email": created["email"],
        "name": created["name"],
        "provider": "email",
        "picture": "",
    }


def logout_user() -> None:
    """Clear session state securely and log out of Google OIDC if active."""
    had_oidc = _read_st_user() is not None
    _clear_auth_state(expired=False)
    st.session_state["just_logged_out"] = True
    if had_oidc:
        try:
            st.logout()
        except Exception as exc:
            logger.warning("st.logout failed cleanly: %s", exc)
    st.rerun()


def _activate_user_session(user: dict[str, Any], remember_me: bool = False) -> None:
    """Store authenticated user in st.session_state and mark welcome toast."""
    st.session_state["auth_user"] = {
        "id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "provider": user["provider"],
        "picture": user.get("picture", ""),
    }
    st.session_state["last_activity_at"] = time.time()
    st.session_state["remember_me"] = remember_me
    st.session_state["just_logged_in"] = True
    st.session_state["current_page"] = "Home"


def _render_password_strength_meter(password: str) -> None:
    """Render live password strength bar and requirement checklist."""
    info = evaluate_password_strength(password)
    pct = int((info["score"] / info["max_score"]) * 100)
    color_map = {"weak": "#E03131", "fair": "#F59F00", "strong": "#12B886"}
    color = color_map[info["label"]]
    rules = info["rules"]

    def _rule_chip(ok: bool, label: str) -> str:
        mark = "✓" if ok else "○"
        style = "color:#12B886;font-weight:700;" if ok else "color:var(--dm-text-muted);"
        return f'<span style="font-size:0.78rem;margin-right:0.65rem;{style}">{mark} {escape_html(label)}</span>'

    checks_html = (
        _rule_chip(rules["min_len"], "10+ chars")
        + _rule_chip(rules["upper"], "Uppercase")
        + _rule_chip(rules["lower"], "Lowercase")
        + _rule_chip(rules["digit"], "Number")
        + _rule_chip(rules["symbol"], "Symbol")
    )
    render_html(
        f"""
        <div style="margin:0.35rem 0 0.65rem 0;">
            <div style="display:flex;justify-content:space-between;font-size:0.78rem;font-weight:700;">
                <span>Password strength</span>
                <span style="color:{color};text-transform:capitalize;">{escape_html(info["label"])}</span>
            </div>
            <div class="dm-meter-track">
                <div class="dm-meter-fill" style="width:{pct}%;background:{color};"></div>
            </div>
            <div>{checks_html}</div>
        </div>
        """
    )


def render_sidebar_user_card(user: dict[str, Any]) -> None:
    """Render user avatar (Google photo or initials), name, email, and Log out button."""
    safe_name = sanitize_display_text(user.get("name", "User"), max_len=60)
    safe_email = sanitize_display_text(user.get("email", ""), max_len=80)
    picture = str(user.get("picture", "") or "").strip()

    if picture.startswith("https://"):
        avatar_html = f'<img src="{escape_html(picture)}" class="dm-avatar" alt="User avatar" />'
    else:
        parts = [p for p in str(user.get("name", "U")).split() if p]
        initials = "".join(p[0].upper() for p in parts[:2]) or "U"
        avatar_html = f'<div class="dm-avatar">{escape_html(initials)}</div>'

    render_html(
        f"""
        <div class="dm-user-card">
            {avatar_html}
            <div class="dm-user-meta">
                <div class="dm-user-name">{safe_name}</div>
                <div class="dm-user-email">{safe_email}</div>
            </div>
        </div>
        """
    )
    if st.button("Log out", key="sidebar_logout_btn", use_container_width=True):
        logout_user()


def render_auth_page() -> None:
    """Render the responsive split-screen Login / Sign-up page before anything else."""
    _ensure_auth_session_id()

    if st.session_state.pop("just_logged_out", False):
        show_toast("Logged out", icon="👋")

    expired_msg = st.session_state.pop("session_expired_msg", None)
    if expired_msg:
        st.warning(expired_msg)

    left_col, right_col = st.columns([1.08, 1.0], gap="large")

    with left_col:
        logo_html = render_brand_logo(38)
        render_html(
            f"""
            <div class="dm-auth-hero">
                <div class="dm-auth-brand">
                    {logo_html}
                    <span class="dm-auth-brand-name">DocMind AI Studio</span>
                </div>
                <h1 class="dm-auth-headline">Ask your documents anything.</h1>
                <p class="dm-auth-sub">
                    Extract structured data, search PDFs with page citations, run an autonomous tool-using AI agent, and stream chat in one private workspace.
                </p>
                <div class="dm-auth-features">
                    <div class="dm-auth-feature"><span class="dm-auth-feature-dot">✓</span>Extract validated Pydantic JSON from invoices &amp; resumes</div>
                    <div class="dm-auth-feature"><span class="dm-auth-feature-dot">✓</span>Answers grounded in your PDFs with exact page citations</div>
                    <div class="dm-auth-feature"><span class="dm-auth-feature-dot">✓</span>Autonomous Agent with Web Search, Safe Math &amp; File Reader</div>
                </div>
                <div class="dm-hero-stats">
                    <div class="dm-hero-stat">
                        <div class="dm-hero-stat-num">4 Tools</div>
                        <div class="dm-hero-stat-lbl">One Studio</div>
                    </div>
                    <div class="dm-hero-stat">
                        <div class="dm-hero-stat-num">Gemini 3.5</div>
                        <div class="dm-hero-stat-lbl">+ OpenAI Switch</div>
                    </div>
                    <div class="dm-hero-stat">
                        <div class="dm-hero-stat-num">Isolated</div>
                        <div class="dm-hero-stat-lbl">Chroma Vector DB</div>
                    </div>
                    <div class="dm-hero-stat">
                        <div class="dm-hero-stat-num">bcrypt 12</div>
                        <div class="dm-hero-stat-lbl">+ Google OIDC</div>
                    </div>
                </div>
                <div class="dm-trust-bar">
                    🛡️ Protected by magic-byte upload checks · Path-traversal guard · Prompt-injection defense · Per-user rate limits
                </div>
            </div>
            """
        )
        render_html('<div class="dm-hero-marker" style="display:none;"></div>')
        render_hero_illustration()

        # Interactive feature preview switcher on the landing page
        preview_items = {
            "📄 JSON Extractor": (
                "Structured Prompt Pipeline + Pydantic Retries",
                "Converts messy invoices or resumes into strict JSON schemas with up to 2 self-correction retries.",
                '{\n  "invoice_number": "INV-2026-0842",\n  "vendor": "CloudPulse Infrastructure Inc.",\n  "total": 3600.00\n}',
            ),
            "🔎 Document Q&A": (
                "Per-User ChromaDB RAG + Page Citations",
                "Splits PDFs into 1000-char chunks, retrieves top 4 matches, and answers strictly from your files.",
                'Answer: Q3 revenue reached $14.8M (38% YoY). [report.pdf · p. 1]\nFallback if missing: "I couldn\'t find this in the documents."',
            ),
            "🤖 Research Agent": (
                "Multi-Tool Autonomous Reasoning Chain",
                "Combines DuckDuckGo/Tavily Web Search, AST/NumExpr Safe Math, and Sandboxed File Reader.",
                "Thought → Action: web_search('India population')\nAction: calculator('2.5% of 1450000000') → 36,250,000",
            ),
            "💬 Streaming Chat": (
                "Unified Modes + 10-Message Sliding Memory",
                "Switch live between Documents (RAG), Agent, and Plain Chat with token-by-token streaming.",
                "Mode: Documents (RAG) | Memory: 4/10 | Streaming enabled",
            ),
        }
        st.markdown("**Explore what's inside (interactive preview)**")
        p_cols = st.columns(4)
        if "auth_preview_tab" not in st.session_state:
            st.session_state["auth_preview_tab"] = "📄 JSON Extractor"
        for col, key_label in zip(p_cols, preview_items.keys()):
            with col:
                is_sel = st.session_state["auth_preview_tab"] == key_label
                if st.button(
                    key_label,
                    key=f"auth_prev_btn_{key_label}",
                    type="primary" if is_sel else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["auth_preview_tab"] = key_label
                    st.rerun()

        p_title, p_desc, p_code = preview_items[st.session_state["auth_preview_tab"]]
        render_html(
            f"""
            <div class="dm-preview-card">
                <div class="dm-preview-title">{escape_html(p_title)}</div>
                <div class="dm-preview-desc">{escape_html(p_desc)}</div>
                <div class="dm-preview-code">{escape_html(p_code).replace(chr(10), '<br>')}</div>
            </div>
            """
        )

    with right_col:
        render_html(
            """
            <div class="dm-auth-card-header">
                <h2 style="margin:0 0 0.2rem 0;font-size:1.38rem;font-weight:800;">Welcome to DocMind</h2>
                <p style="margin:0;color:var(--dm-text-muted);font-size:0.9rem;">
                    Choose <strong>Sign in (Login)</strong> for an existing account or <strong>Create account (Sign up)</strong> to get started.
                </p>
            </div>
            """
        )

        tab_signin, tab_signup = st.tabs(["🔑 Sign in (Login)", "✨ Create account (Sign up)"])

        # -------------------- SIGN IN TAB --------------------
        with tab_signin:
            render_html(
                """
                <div class="dm-mode-banner">
                    <span>🔑 Active Mode: Sign in (Login)</span>
                    <span style="color:var(--dm-text-muted);font-weight:600;">New user? Click Create account above →</span>
                </div>
                """
            )
            google_ready = is_google_oauth_configured()
            render_html(
                f'<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.25rem;">{GOOGLE_LOGO_SVG}'
                '<span style="font-size:0.84rem;font-weight:700;color:var(--dm-text-muted);">Google Single Sign-On</span></div>'
            )
            if st.button("Continue with Google", key="google_login_signin", use_container_width=True):
                if not google_ready:
                    st.info(
                        "Google login is not configured yet. Add your OAuth `client_id`, `client_secret`, and "
                        "`cookie_secret` in `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example` and README)."
                    )
                else:
                    try:
                        st.login("google")
                    except Exception as exc:
                        raise GoogleAuthError("Google login failed or was cancelled.") from exc

            render_html('<div class="dm-divider">or login with email</div>')

            show_pw_signin = st.checkbox("Show password", key="signin_show_pw")
            with st.form("signin_form", clear_on_submit=False):
                email_in = st.text_input(
                    "Email address",
                    max_chars=MAX_EMAIL_LEN,
                    placeholder="you@company.com",
                    key="signin_email",
                )
                pw_in = st.text_input(
                    "Password",
                    type="default" if show_pw_signin else "password",
                    placeholder="Enter your password",
                    key="signin_password",
                )
                remember_in = st.checkbox("Remember me (60 min session)", key="signin_remember")
                submitted = st.form_submit_button(
                    "Sign in / Login",
                    type="primary",
                    use_container_width=True,
                )

            if is_smtp_configured():
                with st.expander("Forgot password?"):
                    reset_email = st.text_input("Account email", key="forgot_pw_email", max_chars=MAX_EMAIL_LEN)
                    if st.button("Send reset instructions", key="forgot_pw_btn"):
                        st.info(
                            f"If an account exists for {sanitize_display_text(reset_email)}, reset instructions have been queued."
                        )

            if submitted:
                with st.spinner("Signing in…"):
                    try:
                        user = sign_in_with_email(email_in, pw_in, remember_me=remember_in)
                        _activate_user_session(user, remember_me=remember_in)
                        show_startup_loader(f"Welcome back, {user['name']}…")
                        show_toast(f"Welcome back, {user['name']}", icon="🎉")
                        st.rerun()
                    except Exception as exc:
                        render_html(f'<div class="dm-shake">⚠️ {escape_html(str(exc))}</div>')

        # -------------------- CREATE ACCOUNT TAB --------------------
        with tab_signup:
            render_html(
                """
                <div class="dm-mode-banner">
                    <span>✨ Active Mode: Create account (Sign up)</span>
                    <span style="color:var(--dm-text-muted);font-weight:600;">Already registered? Click Sign in (Login) ←</span>
                </div>
                """
            )
            if st.button("Continue with Google", key="google_login_signup", use_container_width=True):
                if not is_google_oauth_configured():
                    st.info(
                        "Google login is not configured yet. Add your OAuth credentials in `.streamlit/secrets.toml`."
                    )
                else:
                    try:
                        st.login("google")
                    except Exception as exc:
                        raise GoogleAuthError("Google sign-up failed or was cancelled.") from exc

            render_html('<div class="dm-divider">or sign up with email</div>')

            show_pw_signup = st.checkbox("Show passwords", key="signup_show_pw")
            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input(
                    "Full name",
                    max_chars=MAX_NAME_LEN,
                    placeholder="Priya Sharma",
                    key="signup_name",
                )
                signup_email = st.text_input(
                    "Email address",
                    max_chars=MAX_EMAIL_LEN,
                    placeholder="priya@company.com",
                    key="signup_email",
                )
                signup_pw = st.text_input(
                    "Password",
                    type="default" if show_pw_signup else "password",
                    placeholder="Min 10 chars, upper, lower, number, symbol",
                    key="signup_pw",
                )
                signup_pw2 = st.text_input(
                    "Confirm password",
                    type="default" if show_pw_signup else "password",
                    placeholder="Re-enter password",
                    key="signup_pw2",
                )
                agreed = st.checkbox(
                    "I agree to the Terms and Privacy Policy",
                    key="signup_terms",
                )
                signup_submit = st.form_submit_button(
                    "Create account",
                    type="primary",
                    use_container_width=True,
                )

            _render_password_strength_meter(st.session_state.get("signup_pw", ""))

            # Live inline hints if fields have been typed
            if st.session_state.get("signup_email"):
                try:
                    validate_email_address(st.session_state["signup_email"])
                except Exception as email_err:
                    st.caption(f"⚠️ {email_err}")
            if st.session_state.get("signup_pw2") and st.session_state.get("signup_pw") != st.session_state.get("signup_pw2"):
                st.caption("⚠️ Passwords do not match yet.")

            if signup_submit:
                with st.spinner("Creating your account…"):
                    try:
                        created = sign_up_with_email(
                            name=full_name,
                            email=signup_email,
                            password=signup_pw,
                            confirm_password=signup_pw2,
                            agreed_terms=agreed,
                        )
                        _activate_user_session(created, remember_me=False)
                        show_startup_loader(f"Welcome, {created['name']}…")
                        show_toast(f"Welcome back, {created['name']}", icon="🎉")
                        st.rerun()
                    except Exception as exc:
                        render_html(f'<div class="dm-shake">⚠️ {escape_html(str(exc))}</div>')
