"""UI theme, responsive CSS, SVG assets, loading skeletons, and status headers."""

from __future__ import annotations

import base64
import html
import os
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st
import streamlit.components.v1 as components

from security import escape_html

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"


def load_svg_text(filename: str) -> str:
    """Read an SVG file from assets/ safely."""
    path = (ASSETS_DIR / filename).resolve()
    if not path.is_relative_to(ASSETS_DIR.resolve()) or not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def get_logo_data_uri() -> str:
    """Return a base64 data URI for assets/logo.svg."""
    svg = load_svg_text("logo.svg")
    if not svg:
        return ""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def render_html(raw_html: str, container: Optional[Any] = None) -> None:
    """Render raw HTML via st.markdown safely without CommonMark indented-code-block issues."""
    compact = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    target = container if container is not None else st
    target.markdown(compact, unsafe_allow_html=True)


def load_css_text(filename: str = "styles.css") -> str:
    """Load a CSS stylesheet from assets/ safely."""
    path = (ASSETS_DIR / filename).resolve()
    if not path.is_relative_to(ASSETS_DIR.resolve()) or not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def inject_meta_and_styles() -> None:
    """Inject mobile viewport meta tags, Plus Jakarta Sans font, and responsive light/dark CSS."""
    css_raw = load_css_text("styles.css")
    css_compact = "\n".join(line.strip() for line in css_raw.splitlines() if line.strip())
    meta_and_css = (
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        '<meta name="theme-color" content="#2A2F35">\n'
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">\n'
        f"<style>\n{css_compact}\n</style>"
    )
    st.markdown(meta_and_css, unsafe_allow_html=True)


def render_hero_illustration() -> None:
    """Render the animated hero SVG inside a sandboxed HTML component."""
    svg = load_svg_text("hero.svg")
    if not svg:
        return
    html_doc = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          background: transparent;
          overflow: hidden;
          display: flex;
          justify-content: center;
          align-items: center;
        }}
        svg {{
          width: 100%;
          height: auto;
          max-height: 270px;
          display: block;
        }}
      </style>
    </head>
    <body>{svg}</body>
    </html>
    """
    components.html(html_doc, height=275, scrolling=False)


def render_brand_logo(size: int = 36) -> str:
    """Return an inline safe <img> tag for the DocMind SVG logo."""
    uri = get_logo_data_uri()
    if not uri:
        return "<span>📄</span>"
    return f'<img src="{uri}" width="{size}" height="{size}" alt="DocMind logo" style="border-radius:10px;display:block;" />'


def show_startup_loader(message: str = "Preparing your DocMind workspace…") -> None:
    """Show a brief branded full-screen loader with the animated logo."""
    uri = get_logo_data_uri()
    safe_msg = escape_html(message)
    placeholder = st.empty()
    render_html(
        f"""
        <div class="dm-fullscreen-loader">
            <img src="{uri}" class="dm-loader-logo" alt="DocMind AI Studio" />
            <div style="font-weight:700;font-size:1.1rem;">DocMind AI Studio</div>
            <div style="color:var(--dm-text-muted);font-size:0.92rem;">{safe_msg}</div>
        </div>
        """,
        container=placeholder,
    )
    time.sleep(0.45)
    placeholder.empty()


def render_skeleton_cards(count: int = 3) -> None:
    """Render shimmer skeleton loading placeholders."""
    blocks = "".join('<div class="dm-skeleton"></div>' for _ in range(count))
    st.markdown(blocks, unsafe_allow_html=True)


def get_connection_status_chip(provider: str) -> tuple[str, str, bool]:
    """Return (status_label, model_name, is_ready) for the active LLM provider."""
    if provider == "OpenAI":
        has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        return (
            "OpenAI connected" if has_key else "OpenAI key missing",
            model_name,
            has_key,
        )
    has_key = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    return (
        "Gemini connected" if has_key else "Gemini key missing",
        model_name,
        has_key,
    )


def render_page_header(
    title: str,
    subtitle: str,
    *,
    provider: str,
    page_key: str,
) -> None:
    """Render consistent page title, connection-status chip, and Reload button."""
    status_label, model_name, is_ready = get_connection_status_chip(provider)
    dot_cls = "dm-dot" if is_ready else "dm-dot dm-dot-warn"
    chip_cls = "dm-chip dm-chip-ok" if is_ready else "dm-chip dm-chip-warn"

    col_title, col_actions = st.columns([4, 1], vertical_alignment="center")
    with col_title:
        render_html(
            f"""
            <h1 style="margin:0 0 0.25rem 0;font-size:1.75rem;font-weight:800;letter-spacing:-0.02em;">
                {escape_html(title)}
            </h1>
            <p style="margin:0;color:var(--dm-text-muted);font-size:0.95rem;">
                {escape_html(subtitle)}
            </p>
            <div class="dm-chip-row">
                <span class="{chip_cls}"><span class="{dot_cls}"></span>{escape_html(status_label)}</span>
                <span class="dm-chip dm-chip-accent">{escape_html(model_name)}</span>
            </div>
            """
        )
    with col_actions:
        if st.button("↻ Reload", key=f"reload_{page_key}", use_container_width=True):
            st.rerun()


def render_footer() -> None:
    """Render the subtle app footer."""
    st.markdown(
        '<div class="dm-footer">DocMind AI Studio</div>',
        unsafe_allow_html=True,
    )


def show_toast(message: str, icon: str = "✅") -> None:
    """Display a Streamlit toast notification safely."""
    try:
        st.toast(message, icon=icon)
    except Exception:
        pass
