"""Task 3: Multi-Tool Autonomous AI Agent with Web Search, Safe Calculator, and Sandboxed File Reader."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

try:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
except ImportError:  # Fallback for older LangChain <1.0
    from langchain.agents import AgentExecutor, create_tool_calling_agent  # type: ignore

from pypdf import PdfReader

from auth import require_current_user
from errors import run_with_timeout_and_retry
from llm_factory import build_chat_model, extract_text_content, get_cached_llm
from security import (
    ALLOWED_AGENT_READ_EXTENSIONS,
    MAX_CHAT_LEN,
    PROMPT_INJECTION_GUARD,
    check_and_consume_llm_quota,
    get_user_upload_dir,
    safe_calculate,
    safe_resolve_path,
    validate_text_length,
    wrap_untrusted_content,
)
from ui import render_page_header, show_toast

load_dotenv()
logger = logging.getLogger("docmind.agent")

MAX_AGENT_ITERATIONS = 6
MAX_AGENT_SECONDS = 60.0


def _web_search_raw(query: str) -> str:
    """Search the web via Tavily (if TAVILY_API_KEY is set) or DuckDuckGo."""
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            from langchain_community.tools.tavily_search import TavilySearchResults

            tavily = TavilySearchResults(max_results=4, tavily_api_key=tavily_key)
            results = tavily.invoke({"query": query})
            return wrap_untrusted_content("web_search_tavily", str(results))
        except Exception as exc:
            logger.warning("Tavily search failed, falling back to DuckDuckGo: %s", exc)

    from duckduckgo_search import DDGS

    results_list: list[str] = []
    with DDGS() as ddgs:
        for idx, item in enumerate(ddgs.text(query, max_results=5), start=1):
            title = item.get("title", "")
            body = item.get("body", "")
            href = item.get("href", "")
            results_list.append(f"[{idx}] {title}\n{body}\nURL: {href}")

    joined = "\n\n".join(results_list) if results_list else "No web search results found."
    return wrap_untrusted_content("web_search_duckduckgo", joined)


def _read_local_file_raw(file_path: str, allowed_roots: list[Path]) -> str:
    """Read a .txt, .md, or .pdf file strictly within allowed_roots with traversal checks."""
    resolved = safe_resolve_path(allowed_roots, file_path)
    ext = resolved.suffix.lower()
    if ext not in ALLOWED_AGENT_READ_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}'. Only .txt, .md, and .pdf are allowed.")

    if ext == ".pdf":
        reader = PdfReader(str(resolved))
        pages = []
        for idx, page in enumerate(reader.pages[:15], start=1):
            pages.append(f"--- Page {idx} ---\n{page.extract_text() or ''}")
        text = "\n".join(pages)
    else:
        text = resolved.read_text(encoding="utf-8", errors="replace")

    if len(text) > 12000:
        text = text[:12000] + "\n...[truncated]"
    return wrap_untrusted_content(resolved.name, text)


def build_agent_tools(
    user_id: Optional[str] = None,
    *,
    enable_search: bool = True,
    enable_calculator: bool = True,
    enable_file_reader: bool = True,
) -> list[Any]:
    """Create the scoped LangChain tools for Task 3."""
    allowed_roots: list[Path] = []
    if user_id:
        allowed_roots.append(get_user_upload_dir(user_id, create=True))

    tools: list[Any] = []

    if enable_search:
        @tool
        def web_search(query: str) -> str:
            """Search the web for current facts, statistics, or news."""
            try:
                return _web_search_raw(query)
            except Exception as exc:
                return f"Web search error: {exc}"

        tools.append(web_search)

    if enable_calculator:
        @tool
        def calculator(expression: str) -> str:
            """Evaluate a mathematical expression safely (supports arithmetic, percentages, sqrt, powers)."""
            try:
                return safe_calculate(expression)
            except Exception as exc:
                return f"Calculator error: {exc}"

        tools.append(calculator)

    if enable_file_reader:
        @tool
        def local_file_reader(file_path: str) -> str:
            """Read a .txt, .md, or .pdf file from the current user's uploads folder."""
            try:
                if not allowed_roots:
                    return "File reader info: Upload a file in Document Q&A first to inspect local files."
                return _read_local_file_raw(file_path, allowed_roots)
            except Exception as exc:
                return f"File reader error: {exc}"

        tools.append(local_file_reader)

    return tools


class AgentTimelineCallback(BaseCallbackHandler):
    """Capture Thought / Action / Action Input / Observation steps live for the UI."""

    def __init__(self, on_step: Optional[Callable[[dict[str, str]], None]] = None) -> None:
        self.steps: list[dict[str, str]] = []
        self.on_step = on_step

    def on_agent_action(self, action: Any, **kwargs: Any) -> Any:
        thought = extract_text_content(getattr(action, "log", "") or "")
        entry = {
            "type": "action",
            "thought": thought,
            "tool": str(getattr(action, "tool", "")),
            "tool_input": str(getattr(action, "tool_input", "")),
        }
        self.steps.append(entry)
        if self.on_step:
            try:
                self.on_step(entry)
            except Exception:
                pass

    def on_tool_end(self, output: Any, **kwargs: Any) -> Any:
        text = extract_text_content(output)
        if len(text) > 900:
            text = text[:900] + "…"
        entry = {
            "type": "observation",
            "observation": text,
        }
        self.steps.append(entry)
        if self.on_step:
            try:
                self.on_step(entry)
            except Exception:
                pass


def format_intermediate_steps(intermediate_steps: list[Any]) -> list[dict[str, str]]:
    """Normalize AgentExecutor intermediate_steps into Thought/Action/Input/Observation records."""
    formatted: list[dict[str, str]] = []
    for item in intermediate_steps or []:
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        action, observation = item
        log_text = str(getattr(action, "log", "") or "").strip()
        formatted.append(
            {
                "thought": log_text or f"Calling tool `{getattr(action, 'tool', '')}`.",
                "action": str(getattr(action, "tool", "")),
                "action_input": str(getattr(action, "tool_input", "")),
                "observation": str(observation)[:1200],
            }
        )
    return formatted


def run_research_agent(
    goal: str,
    *,
    user_id: Optional[str] = None,
    provider: str = "Gemini",
    llm: Optional[Any] = None,
    tools: Optional[list[Any]] = None,
    enable_search: bool = True,
    enable_calculator: bool = True,
    enable_file_reader: bool = True,
    step_callback: Optional[Callable[[dict[str, str]], None]] = None,
    use_timeout_wrapper: bool = True,
) -> dict[str, Any]:
    """Execute the LangChain tool-calling agent with a 6-iteration and 60s cap."""
    clean_goal = validate_text_length(goal, MAX_CHAT_LEN, "Agent goal")
    active_tools = (
        tools
        if tools is not None
        else build_agent_tools(
            user_id,
            enable_search=enable_search,
            enable_calculator=enable_calculator,
            enable_file_reader=enable_file_reader,
        )
    )
    if not active_tools:
        raise ValueError("Enable at least one tool before running the Research Agent.")

    active_llm = llm or (
        get_cached_llm(provider, temperature=0.0, streaming=False)
        if use_timeout_wrapper
        else build_chat_model(provider, temperature=0.0, streaming=False)
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"{PROMPT_INJECTION_GUARD}\n\n"
                "You are DocMind Research Agent. Use the available tools step-by-step to solve the user's goal.\n"
                "Before each tool call, briefly state your Thought. Never fabricate tool outputs or math results; "
                "always use the calculator tool for arithmetic and web_search for current facts.",
            ),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(active_llm, active_tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=active_tools,
        verbose=True,
        return_intermediate_steps=True,
        max_iterations=MAX_AGENT_ITERATIONS,
        max_execution_time=MAX_AGENT_SECONDS,
        handle_parsing_errors=True,
    )

    cb = AgentTimelineCallback(on_step=step_callback)

    def _run() -> dict[str, Any]:
        return executor.invoke({"input": clean_goal}, config={"callbacks": [cb]})

    if use_timeout_wrapper:
        try:
            from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

            ctx = get_script_run_ctx()

            def _run_with_ctx() -> dict[str, Any]:
                if ctx is not None:
                    add_script_run_ctx(ctx=ctx)
                return _run()

            runner = _run_with_ctx
        except Exception:
            runner = _run

        result = run_with_timeout_and_retry(
            runner,
            timeout_seconds=MAX_AGENT_SECONDS,
            max_retries=1,
            show_slow_banner=True,
            operation_label="Research Agent",
        )
    else:
        result = _run()

    steps = format_intermediate_steps(result.get("intermediate_steps", []))
    output_text = extract_text_content(result.get("output", ""))
    return {
        "final_answer": output_text,
        "steps": steps,
    }


def render_reasoning_steps(steps: list[dict[str, str]]) -> None:
    """Render Thought / Action / Action Input / Observation timeline cleanly."""
    if not steps:
        st.caption("Completed directly without external tool calls.")
        return
    for idx, step in enumerate(steps, start=1):
        st.markdown(f"**Step {idx} · Tool `{step['action']}`**")
        if step.get("thought"):
            st.caption(f"Thought: {step['thought']}")
        st.code(f"Action Input: {step['action_input']}", language="text")
        st.text_area(
            f"Observation {idx}",
            value=step["observation"],
            height=90,
            disabled=True,
            key=f"obs_{idx}_{hash(step['observation']) & 0xFFFF}",
        )


# ---------------------------------------------------------------------------
# Streamlit UI Page
# ---------------------------------------------------------------------------

def render_agent_page(provider: str) -> None:
    """Render Task 3 UI: Multi-Tool Autonomous AI Agent."""
    user = require_current_user()
    render_page_header(
        "3 · Research Agent",
        "Autonomous LangChain tool-calling agent with Web Search, Safe Calculator, and Sandboxed File Reader.",
        provider=provider,
        page_key="agent",
    )

    t1, t2, t3 = st.columns(3)
    with t1:
        use_search = st.toggle("🌐 Web Search", value=True, key="agent_toggle_search")
    with t2:
        use_calc = st.toggle("🧮 Safe Calculator", value=True, key="agent_toggle_calc")
    with t3:
        use_files = st.toggle("📂 Local File Reader", value=True, key="agent_toggle_files")

    st.markdown("**Preset goals**")
    presets = [
        "Search the current population of India, then calculate 2.5% of it.",
        "Search the current USD to INR exchange rate, then calculate 1,250 USD in INR.",
        "Search the current speed of light in km/s and calculate how far light travels in 8 minutes.",
    ]
    p1, p2, p3 = st.columns(3)
    for col, preset_text, idx in zip([p1, p2, p3], presets, [1, 2, 3]):
        with col:
            if st.button(preset_text, key=f"agent_preset_{idx}", use_container_width=True):
                st.session_state["agent_goal_input"] = preset_text

    goal_input = st.text_area(
        "Agent goal",
        height=100,
        max_chars=MAX_CHAT_LEN,
        placeholder="Ask the agent to research, calculate, or inspect your uploaded files…",
        key="agent_goal_input",
    )

    if st.button("Run Agent", type="primary", key="agent_run_btn", use_container_width=True):
        check_and_consume_llm_quota(user["id"])

        with st.status("Agent reasoning timeline…", expanded=True) as status_box:
            timeline_container = st.container()

            def _live_step(entry: dict[str, str]) -> None:
                with timeline_container:
                    if entry["type"] == "action":
                        st.markdown(f"🔧 **Action:** `{entry['tool']}` — `{entry['tool_input']}`")
                        if entry.get("thought"):
                            st.caption(f"Thought: {entry['thought']}")
                    elif entry["type"] == "observation":
                        st.info(f"👁️ **Observation:** {entry['observation']}")

            result = run_research_agent(
                goal_input,
                user_id=user["id"],
                provider=provider,
                enable_search=use_search,
                enable_calculator=use_calc,
                enable_file_reader=use_files,
                step_callback=_live_step,
                use_timeout_wrapper=True,
            )
            status_box.update(label="Agent finished", state="complete", expanded=True)

        st.session_state["agent_last_result"] = result
        show_toast("Agent run complete", icon="🤖")

    last_res = st.session_state.get("agent_last_result")
    if last_res:
        st.success(f"**Final Answer**\n\n{last_res['final_answer']}")
        with st.expander("Full Reasoning Chain (Thought · Action · Observation)", expanded=False):
            render_reasoning_steps(last_res["steps"])


# ---------------------------------------------------------------------------
# Console Mode: python agent.py
# ---------------------------------------------------------------------------

def _console_loop() -> int:
    print("DocMind Research Agent — Console Mode (type 'exit' to quit)")
    provider = "OpenAI" if (not os.getenv("GOOGLE_API_KEY") and os.getenv("OPENAI_API_KEY")) else "Gemini"
    while True:
        try:
            goal = input("\nGoal> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0
        if not goal or goal.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return 0
        try:
            res = run_research_agent(goal, provider=provider, use_timeout_wrapper=False)
            print("\n--- Reasoning Steps ---")
            for idx, step in enumerate(res["steps"], start=1):
                print(f"[{idx}] Thought: {step['thought']}")
                print(f"    Action: {step['action']} | Input: {step['action_input']}")
                print(f"    Observation: {step['observation'][:400]}")
            print(f"\nFinal Answer: {res['final_answer']}")
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(_console_loop())
