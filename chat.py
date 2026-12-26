"""Task 4: Interactive Full-Stack AI Chatbot wrapping Documents (RAG), Agent, and Plain Chat."""

from __future__ import annotations

import logging
import time
from typing import Any, Iterator

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent import render_reasoning_steps, run_research_agent
from auth import require_current_user
from errors import run_with_timeout_and_retry
from llm_factory import get_cached_llm
from rag import NOT_FOUND_RESPONSE, render_citations, stream_rag_answer
from security import (
    MAX_CHAT_LEN,
    PROMPT_INJECTION_GUARD,
    check_and_consume_llm_quota,
    validate_text_length,
)
from ui import render_page_header, show_toast

logger = logging.getLogger("docmind.chat")

MAX_MEMORY_MESSAGES = 10

MODE_SUGGESTIONS: dict[str, list[str]] = {
    "Documents (RAG)": [
        "Summarize the key points from my uploaded documents.",
        "What dates, totals, or metrics are mentioned in the documents?",
        "What security policies are described in the uploaded files?",
    ],
    "Agent": [
        "Search the current population of India, then calculate 2.5% of it.",
        "Search the current USD to INR exchange rate and convert 1,250 USD.",
        "Read my uploaded document and verify any numbers or totals in it.",
    ],
    "Plain chat": [
        "Explain how Retrieval-Augmented Generation prevents hallucinations.",
        "Compare Pydantic schema validation with raw JSON parsing.",
        "Write a concise checklist for securing a Streamlit AI app.",
    ],
}

MODE_EMPTY_TEXT: dict[str, str] = {
    "Documents (RAG)": "Ask questions answered strictly from your uploaded PDF/TXT knowledge base with page citations.",
    "Agent": "Give the autonomous agent a multi-step goal using Web Search, Calculator, and Local File Reader.",
    "Plain chat": "Chat directly with the selected LLM with a 10-message sliding memory window.",
}


def build_memory_window(history: list[dict[str, Any]], limit: int = MAX_MEMORY_MESSAGES) -> list[dict[str, Any]]:
    """Return the most recent `limit` messages for LLM context."""
    return history[-limit:] if history else []


def _to_langchain_history(messages: list[dict[str, Any]]) -> list[Any]:
    converted: list[Any] = [
        SystemMessage(
            content=(
                f"{PROMPT_INJECTION_GUARD}\n\n"
                "You are DocMind AI Assistant, a helpful, concise workspace assistant."
            )
        )
    ]
    for msg in messages:
        if msg["role"] == "user":
            converted.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            converted.append(AIMessage(content=msg["content"]))
    return converted


def _stream_plain_chat(provider: str, history_slice: list[dict[str, Any]]) -> Iterator[str]:
    llm = get_cached_llm(provider, temperature=0.3, streaming=True)
    lc_messages = _to_langchain_history(history_slice)
    for chunk in llm.stream(lc_messages):
        text = getattr(chunk, "content", chunk)
        if isinstance(text, list):
            text = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in text
            )
        if text:
            yield str(text)


def _stream_text_tokens(text: str) -> Iterator[str]:
    """Yield pre-computed answer text smoothly as streaming chunks for st.write_stream."""
    words = text.split(" ")
    for idx, word in enumerate(words):
        yield word if idx == 0 else f" {word}"
        time.sleep(0.012)


def render_chat_page(provider: str) -> None:
    """Render Task 4 UI: Unified Streaming Chat with Mode Selector and 10-Message Memory."""
    user = require_current_user()
    user_id = user["id"]

    render_page_header(
        "4 · Unified AI Chat",
        "Stream responses across Documents (RAG), Autonomous Agent, and Plain Chat with 10-message memory.",
        provider=provider,
        page_key="chat",
    )

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    history: list[dict[str, Any]] = st.session_state["chat_messages"]
    active_mem_count = min(len(history), MAX_MEMORY_MESSAGES)

    c_mode, c_mem, c_new = st.columns([2.4, 1.1, 1.0], vertical_alignment="center")
    with c_mode:
        mode = st.radio(
            "Chat mode",
            options=["Documents (RAG)", "Agent", "Plain chat"],
            horizontal=True,
            key="chat_mode_selector",
        )
    with c_mem:
        st.markdown(
            f'<div class="dm-chip dm-chip-accent">🧠 Memory {active_mem_count}/{MAX_MEMORY_MESSAGES}</div>',
            unsafe_allow_html=True,
        )
    with c_new:
        if st.button("New chat", key="chat_new_btn", use_container_width=True):
            st.session_state["chat_messages"] = []
            show_toast("Started a new chat", icon="💬")
            st.rerun()

    # Suggestion chips for the active mode
    st.markdown("**Try a prompt**")
    suggestions = MODE_SUGGESTIONS[mode]
    s1, s2, s3 = st.columns(3)
    chosen_suggestion = None
    for col, s_text, idx in zip([s1, s2, s3], suggestions, [1, 2, 3]):
        with col:
            if st.button(s_text, key=f"chat_sug_{mode}_{idx}", use_container_width=True):
                chosen_suggestion = s_text

    if not history:
        st.info(f"**{mode} mode:** {MODE_EMPTY_TEXT[mode]}")

    for idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    render_citations(msg["sources"], key_prefix=f"chat_hist_{idx}")
                if msg.get("agent_steps"):
                    with st.expander("Agent reasoning", expanded=False):
                        render_reasoning_steps(msg["agent_steps"])

    prompt_input = st.chat_input(f"Message DocMind ({mode})…", key="unified_chat_input")
    active_prompt = chosen_suggestion or prompt_input

    if active_prompt:
        clean_prompt = validate_text_length(active_prompt, MAX_CHAT_LEN, "Chat message")
        history.append({"role": "user", "content": clean_prompt})
        with st.chat_message("user"):
            st.markdown(clean_prompt)

        memory_slice = build_memory_window(history, MAX_MEMORY_MESSAGES)

        with st.chat_message("assistant"):
            check_and_consume_llm_quota(user_id)
            sources = []
            agent_steps = []

            if mode == "Documents (RAG)":
                with st.spinner("Searching your documents…"):
                    token_iter, sources = stream_rag_answer(
                        user_id,
                        clean_prompt,
                        provider=provider,
                    )
                full_reply = st.write_stream(token_iter)
                if str(full_reply).strip() != NOT_FOUND_RESPONSE and sources:
                    render_citations(sources, key_prefix=f"chat_live_{len(history)}")
                else:
                    sources = []

            elif mode == "Agent":
                recent_context = "\n".join(
                    f"{m['role'].upper()}: {m['content'][:400]}" for m in memory_slice[:-1]
                )
                agent_goal = (
                    f"Conversation context:\n{recent_context}\n\nCurrent request: {clean_prompt}"
                    if recent_context
                    else clean_prompt
                )
                with st.spinner("Running agent tools…"):
                    res = run_research_agent(
                        agent_goal,
                        user_id=user_id,
                        provider=provider,
                        use_timeout_wrapper=True,
                    )
                agent_steps = res["steps"]
                full_reply = st.write_stream(_stream_text_tokens(res["final_answer"]))
                with st.expander("Agent reasoning", expanded=False):
                    render_reasoning_steps(agent_steps)

            else:
                def _collect_and_prepare() -> Iterator[str]:
                    return _stream_plain_chat(provider, memory_slice)

                with st.spinner("Thinking…"):
                    stream_iter = run_with_timeout_and_retry(
                        _collect_and_prepare,
                        timeout_seconds=45.0,
                        max_retries=2,
                        show_slow_banner=False,
                        operation_label="Streaming chat",
                    )
                full_reply = st.write_stream(stream_iter)

        history.append(
            {
                "role": "assistant",
                "content": str(full_reply),
                "sources": sources,
                "agent_steps": agent_steps,
            }
        )
        st.rerun()
