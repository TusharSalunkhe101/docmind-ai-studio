"""DocMind AI Studio — Main Streamlit Application Entry Point."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure local imports resolve cleanly regardless of working directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

load_dotenv(APP_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("docmind.app")

ICON_PNG = APP_DIR / "assets" / "icon-512.png"
ICON_SVG = APP_DIR / "assets" / "logo.svg"
PAGE_ICON = str(ICON_PNG) if ICON_PNG.exists() else (str(ICON_SVG) if ICON_SVG.exists() else "📄")

st.set_page_config(
    page_title="DocMind AI Studio",
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="auto",
)

from agent import render_agent_page
from auth import get_current_user, render_auth_page, render_sidebar_user_card
from chat import MAX_MEMORY_MESSAGES, render_chat_page
from errors import PageNotFoundError, render_error_page
from extractor import render_extractor_page
from rag import get_stored_chunk_count, list_user_uploaded_files, render_rag_page
from security import MAX_FILES_PER_USER, escape_html
from ui import (
    get_connection_status_chip,
    inject_meta_and_styles,
    render_brand_logo,
    render_footer,
    render_html,
    render_page_header,
    show_startup_loader,
    show_toast,
)

PAGES = [
    "Home",
    "1 JSON Extractor",
    "2 Document Q&A",
    "3 Research Agent",
    "4 Chat",
]


def _render_home_page(provider: str, user: dict) -> None:
    """Render the authenticated Home dashboard with live workspace metrics and 4 clickable task cards."""
    render_page_header(
        "Four AI tools, one workspace",
        "Extract structured JSON, search your PDFs with citations, run an autonomous tool-using agent, and chat.",
        provider=provider,
        page_key="home",
    )

    status_label, model_name, is_ready = get_connection_status_chip(provider)
    key_chip = "API key loaded" if is_ready else "API key missing"
    key_cls = "dm-chip dm-chip-ok" if is_ready else "dm-chip dm-chip-warn"
    chunk_count = get_stored_chunk_count(user["id"], provider)
    file_count = len(list_user_uploaded_files(user["id"]))

    render_html(
        f"""
        <div class="dm-chip-row">
            <span class="{key_cls}">🔑 {escape_html(key_chip)}</span>
            <span class="dm-chip dm-chip-accent">🤖 Model: {escape_html(model_name)}</span>
            <span class="dm-chip">🧠 Memory: last {MAX_MEMORY_MESSAGES} messages</span>
            <span class="dm-chip">📡 {escape_html(status_label)}</span>
        </div>
        <div class="dm-stat-grid">
            <div class="dm-stat-pill">
                <div class="dm-stat-label">Knowledge Files</div>
                <div class="dm-stat-value">{file_count} / {MAX_FILES_PER_USER}</div>
            </div>
            <div class="dm-stat-pill">
                <div class="dm-stat-label">Indexed Chunks</div>
                <div class="dm-stat-value">{chunk_count}</div>
            </div>
            <div class="dm-stat-pill">
                <div class="dm-stat-label">Active Provider</div>
                <div class="dm-stat-value">{escape_html(provider)}</div>
            </div>
            <div class="dm-stat-pill">
                <div class="dm-stat-label">Chat Window</div>
                <div class="dm-stat-value">{MAX_MEMORY_MESSAGES} msgs</div>
            </div>
        </div>
        """
    )

    cards = [
        (
            "1 JSON Extractor",
            "Task 1 · Beginner",
            "Structured JSON Extractor",
            "Turn invoices and resumes into validated Pydantic JSON with few-shot prompting.",
            "Open Extractor →",
        ),
        (
            "2 Document Q&A",
            "Task 2 · Intermediate",
            "Document Q&A (RAG)",
            "Upload PDF or TXT files into ChromaDB and get grounded answers with page citations.",
            "Open Document Q&A →",
        ),
        (
            "3 Research Agent",
            "Task 3 · Intermediate",
            "Multi-Tool Research Agent",
            "Run a reasoning agent with Web Search, Safe Calculator, and Sandboxed File Reader.",
            "Open Research Agent →",
        ),
        (
            "4 Chat",
            "Task 4 · Intermediate",
            "Unified Streaming Chat",
            "Stream answers across Documents, Agent, and Plain Chat with 10-message memory.",
            "Open Chat →",
        ),
    ]

    row1 = st.columns(2, gap="medium")
    row2 = st.columns(2, gap="medium")
    slots = [row1[0], row1[1], row2[0], row2[1]]

    def _navigate_to(page_name: str) -> None:
        st.session_state["current_page"] = page_name
        st.session_state["sidebar_nav_radio"] = page_name

    for slot, (target_page, badge, title, desc, btn_label) in zip(slots, cards):
        with slot:
            render_html(
                f"""
                <div class="dm-task-card">
                    <div>
                        <div class="dm-task-badge">{escape_html(badge)}</div>
                        <h3 class="dm-task-title">{escape_html(title)}</h3>
                        <p class="dm-task-desc">{escape_html(desc)}</p>
                    </div>
                </div>
                """
            )
            st.button(
                btn_label,
                key=f"home_nav_{target_page}",
                use_container_width=True,
                on_click=_navigate_to,
                args=(target_page,),
            )


def _render_sidebar(user: dict) -> tuple[str, str]:
    """Render sidebar navigation, model/provider selector, status chip, and user card."""
    with st.sidebar:
        logo_html = render_brand_logo(34)
        render_html(
            f"""
            <div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.85rem;">
                {logo_html}
                <div>
                    <div style="font-weight:800;font-size:1.08rem;line-height:1.1;">DocMind</div>
                    <div style="font-size:0.75rem;color:var(--dm-text-muted);">AI Studio</div>
                </div>
            </div>
            """
        )

        if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGES:
            st.session_state["current_page"] = "Home"
        if "sidebar_nav_radio" not in st.session_state or st.session_state["sidebar_nav_radio"] not in PAGES:
            st.session_state["sidebar_nav_radio"] = st.session_state["current_page"]

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["current_page"] = selected_page

        st.divider()
        provider = st.selectbox(
            "AI Provider",
            options=["Gemini", "OpenAI"],
            index=0,
            key="llm_provider_select",
        )

        status_label, model_name, is_ready = get_connection_status_chip(provider)
        dot_cls = "dm-dot" if is_ready else "dm-dot dm-dot-warn"
        chip_cls = "dm-chip dm-chip-ok" if is_ready else "dm-chip dm-chip-warn"
        render_html(
            f"""
            <div class="dm-chip-row" style="margin-top:0.25rem;">
                <span class="{chip_cls}"><span class="{dot_cls}"></span>{escape_html(status_label)}</span>
            </div>
            <div style="font-size:0.78rem;color:var(--dm-text-muted);margin-bottom:0.75rem;">
                Active model: <code>{escape_html(model_name)}</code>
            </div>
            """
        )

        st.divider()
        render_sidebar_user_card(user)

    return st.session_state["current_page"], provider


def main() -> None:
    """Application bootstrap with auth gate and global exception boundary."""
    inject_meta_and_styles()

    if not st.session_state.get("app_booted"):
        st.session_state["app_booted"] = True
        show_startup_loader("Starting DocMind AI Studio…")

    try:
        user = get_current_user()
        if user is None:
            render_auth_page()
            render_footer()
            return

        if st.session_state.pop("just_logged_in", False):
            show_toast(f"Welcome back, {user['name']}", icon="🎉")

        page, provider = _render_sidebar(user)

        if page == "Home":
            _render_home_page(provider, user)
        elif page == "1 JSON Extractor":
            render_extractor_page(provider)
        elif page == "2 Document Q&A":
            render_rag_page(provider)
        elif page == "3 Research Agent":
            render_agent_page(provider)
        elif page == "4 Chat":
            render_chat_page(provider)
        else:
            raise PageNotFoundError(f"Unknown page: {page}")

        render_footer()

    except Exception as exc:
        render_error_page(exc, allow_home=st.session_state.get("auth_user") is not None)
        render_footer()


if __name__ == "__main__":
    main()
