"""Cached LLM and embedding client factories for Gemini (default) and OpenAI."""

from __future__ import annotations

import logging
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from errors import MissingAPIKeyError

load_dotenv()
logger = logging.getLogger("docmind.llm")

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
DEFAULT_GEMINI_EMBEDDING = (
    os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
    or "models/gemini-embedding-001"
)
DEFAULT_OPENAI_EMBEDDING = "text-embedding-3-small"


def get_active_api_key(provider: str) -> str:
    """Return the configured API key for the chosen provider or raise MissingAPIKeyError."""
    if provider == "OpenAI":
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise MissingAPIKeyError(
                "OPENAI_API_KEY is missing. Add it to your .env file or switch to Gemini."
            )
        return key

    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise MissingAPIKeyError(
            "GOOGLE_API_KEY is missing. Add your Gemini API key to .env to run AI features."
        )
    return key


def build_chat_model(
    provider: str = "Gemini",
    *,
    temperature: float = 0.0,
    streaming: bool = False,
) -> Any:
    """Construct a LangChain chat model (uncached, safe for CLI and cached wrappers)."""
    api_key = get_active_api_key(provider)
    if provider == "OpenAI":
        return ChatOpenAI(
            model=DEFAULT_OPENAI_MODEL,
            api_key=api_key,
            temperature=temperature,
            streaming=streaming,
            timeout=45,
            max_retries=1,
        )
    return ChatGoogleGenerativeAI(
        model=DEFAULT_GEMINI_MODEL,
        google_api_key=api_key,
        temperature=temperature,
        timeout=45,
        max_retries=1,
    )


@st.cache_resource(show_spinner=False)
def get_cached_llm(provider: str = "Gemini", temperature: float = 0.0, streaming: bool = False) -> Any:
    """Return a cached LLM client instance keyed by provider, temperature, and streaming flag."""
    # Verify key dynamically before returning cached resource when key was updated
    _ = get_active_api_key(provider)
    return build_chat_model(provider, temperature=temperature, streaming=streaming)


def build_embeddings(provider: str = "Gemini") -> Any:
    """Construct an embeddings client (uncached)."""
    api_key = get_active_api_key(provider)
    if provider == "OpenAI":
        return OpenAIEmbeddings(
            model=DEFAULT_OPENAI_EMBEDDING,
            api_key=api_key,
            timeout=45,
            max_retries=1,
        )
    return GoogleGenerativeAIEmbeddings(
        model=DEFAULT_GEMINI_EMBEDDING,
        google_api_key=api_key,
    )


@st.cache_resource(show_spinner=False)
def get_cached_embeddings(provider: str = "Gemini") -> Any:
    """Return a cached embeddings client keyed by provider."""
    _ = get_active_api_key(provider)
    return build_embeddings(provider)


def extract_text_content(content: Any) -> str:
    """Normalize string or Gemini 3.x list-of-blocks message content into clean text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    return str(content).strip()
