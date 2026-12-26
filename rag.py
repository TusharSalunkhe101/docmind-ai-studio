"""Task 2: Document Q&A Assistant with RAG, per-user ChromaDB isolation, and page citations."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Any, Iterator, Optional

import chromadb
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from auth import require_current_user
from errors import run_with_timeout_and_retry
from llm_factory import build_chat_model, build_embeddings, get_cached_embeddings, get_cached_llm
from security import (
    MAX_CHAT_LEN,
    MAX_FILES_PER_USER,
    PROMPT_INJECTION_GUARD,
    FileValidationError,
    check_and_consume_llm_quota,
    escape_html,
    get_user_upload_dir,
    save_validated_upload,
    validate_text_length,
    validate_user_id,
    wrap_untrusted_content,
)
from ui import render_html, render_page_header, render_skeleton_cards, show_toast

logger = logging.getLogger("docmind.rag")

BASE_DIR = Path(__file__).resolve().parent
CHROMA_ROOT = BASE_DIR / "chroma_db"
NOT_FOUND_RESPONSE = "I couldn't find this in the documents."


@st.cache_resource(show_spinner=False)
def get_chroma_client() -> chromadb.PersistentClient:
    """Return a cached persistent ChromaDB client."""
    CHROMA_ROOT.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_ROOT))


def get_user_collection_name(user_id: str, provider: str = "Gemini") -> str:
    """Return a deterministic, isolated Chroma collection name per user and embedding space."""
    uid = validate_user_id(user_id)
    prov = re.sub(r"[^a-z0-9]", "", provider.lower()) or "gemini"
    return f"docmind_{uid}_{prov}"


def get_user_vectorstore(
    user_id: str,
    provider: str = "Gemini",
    *,
    embeddings: Optional[Any] = None,
    use_cache: bool = True,
) -> Chroma:
    """Return the per-user Chroma vector store."""
    client = get_chroma_client()
    embed_fn = embeddings or (
        get_cached_embeddings(provider) if use_cache else build_embeddings(provider)
    )
    return Chroma(
        client=client,
        collection_name=get_user_collection_name(user_id, provider),
        embedding_function=embed_fn,
    )


def get_stored_chunk_count(user_id: str, provider: str = "Gemini") -> int:
    """Return the number of chunks stored in the user's Chroma collection."""
    try:
        client = get_chroma_client()
        col_name = get_user_collection_name(user_id, provider)
        existing = [c.name for c in client.list_collections()]
        if col_name not in existing:
            return 0
        col = client.get_collection(name=col_name)
        return int(col.count())
    except Exception as exc:
        logger.warning("Unable to read Chroma count for user=%s: %s", user_id, exc)
        return 0


def list_user_uploaded_files(user_id: str) -> list[Path]:
    """List files stored in the user's isolated upload directory."""
    user_dir = get_user_upload_dir(user_id, create=True)
    return sorted([p for p in user_dir.iterdir() if p.is_file()], key=lambda p: p.name)


def load_and_split_document(file_path: Path, display_name: Optional[str] = None) -> list[Document]:
    """Load a PDF or TXT file safely and split into 1000-char chunks with 200-char overlap."""
    ext = file_path.suffix.lower()
    source_label = display_name or file_path.name

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
        elif ext == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
            docs = loader.load()
        else:
            raise FileValidationError(f"Unsupported file extension: {ext}")
    except FileValidationError:
        raise
    except Exception as exc:
        logger.warning("Failed to parse document %s: %s", source_label, exc)
        raise FileValidationError(
            f"Could not read '{source_label}'. The file may be corrupted or password-protected."
        ) from exc

    if not docs or not any((d.page_content or "").strip() for d in docs):
        raise FileValidationError(f"No readable text was found inside '{source_label}'.")

    for d in docs:
        raw_page = d.metadata.get("page")
        if isinstance(raw_page, int):
            d.metadata["page_display"] = raw_page + 1
        else:
            d.metadata["page_display"] = 1
        d.metadata["source_file"] = source_label

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if (c.page_content or "").strip()]


def ingest_file_bytes(
    user_id: str,
    filename: str,
    data: bytes,
    *,
    provider: str = "Gemini",
    embeddings: Optional[Any] = None,
    use_cache: bool = True,
) -> int:
    """Validate, save, split, and index a file into the user's Chroma collection."""
    saved_path = save_validated_upload(user_id, filename, data)
    try:
        chunks = load_and_split_document(saved_path, display_name=Path(filename).name)
        vectorstore = get_user_vectorstore(
            user_id, provider, embeddings=embeddings, use_cache=use_cache
        )

        def _add() -> None:
            vectorstore.add_documents(chunks)

        if use_cache:
            run_with_timeout_and_retry(
                _add,
                timeout_seconds=45.0,
                max_retries=2,
                show_slow_banner=False,
                operation_label="Indexing document embeddings",
            )
        else:
            _add()
        return len(chunks)
    except Exception:
        # Clean up saved file if parsing/embedding failed
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def clear_user_knowledge_base(user_id: str, provider: Optional[str] = None) -> None:
    """Delete all uploaded files and Chroma collections belonging to user_id."""
    uid = validate_user_id(user_id)
    user_dir = get_user_upload_dir(uid, create=False)
    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)
    user_dir.mkdir(parents=True, exist_ok=True)

    client = get_chroma_client()
    providers = [provider] if provider else ["Gemini", "OpenAI"]
    for prov in providers:
        col_name = get_user_collection_name(uid, prov)
        try:
            client.delete_collection(name=col_name)
        except Exception:
            pass


def build_rag_messages(question: str, retrieved_docs: list[Document]) -> list[Any]:
    """Build strictly grounded RAG prompt messages with prompt-injection defenses."""
    context_blocks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        src = doc.metadata.get("source_file", "document")
        page = doc.metadata.get("page_display", 1)
        label = f"{src} (page {page}, chunk {idx})"
        context_blocks.append(wrap_untrusted_content(label, doc.page_content))

    joined_context = "\n\n".join(context_blocks) if context_blocks else "<empty_context/>"
    system_prompt = (
        f"{PROMPT_INJECTION_GUARD}\n\n"
        "You are DocMind Document Q&A Assistant.\n"
        "Answer the user's question ONLY from the provided <untrusted_data> context chunks below.\n"
        "Do NOT use outside knowledge, do NOT guess, and do NOT extrapolate.\n"
        f'If the answer is not found in the provided context, reply with EXACTLY: "{NOT_FOUND_RESPONSE}"\n'
        "When the answer IS found, be concise and cite the file name and page number (e.g., [document.pdf, p. 2])."
    )
    user_prompt = (
        f"Context:\n{joined_context}\n\n"
        f"Question: {question}"
    )
    return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]


def retrieve_top_chunks(
    user_id: str,
    question: str,
    *,
    provider: str = "Gemini",
    embeddings: Optional[Any] = None,
    k: int = 4,
    use_cache: bool = True,
) -> list[Document]:
    """Retrieve the top k relevant chunks for the user's question."""
    if get_stored_chunk_count(user_id, provider) == 0:
        return []
    vectorstore = get_user_vectorstore(
        user_id, provider, embeddings=embeddings, use_cache=use_cache
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(question)


def answer_question_rag(
    user_id: str,
    question: str,
    *,
    provider: str = "Gemini",
    llm: Optional[Any] = None,
    embeddings: Optional[Any] = None,
    k: int = 4,
    use_cache: bool = True,
) -> tuple[str, list[Document]]:
    """Run Retrieval-Augmented Generation for a user's question and return (answer, source_docs)."""
    clean_q = validate_text_length(question, MAX_CHAT_LEN, "Question")

    docs = retrieve_top_chunks(
        user_id,
        clean_q,
        provider=provider,
        embeddings=embeddings,
        k=k,
        use_cache=use_cache,
    )
    if not docs:
        return NOT_FOUND_RESPONSE, []

    active_llm = llm or (
        get_cached_llm(provider, temperature=0.0, streaming=False)
        if use_cache
        else build_chat_model(provider, temperature=0.0, streaming=False)
    )
    messages = build_rag_messages(clean_q, docs)

    if use_cache:
        resp = run_with_timeout_and_retry(
            lambda: active_llm.invoke(messages),
            timeout_seconds=45.0,
            max_retries=2,
            show_slow_banner=True,
            operation_label="Document Q&A",
        )
    else:
        resp = active_llm.invoke(messages)

    content = getattr(resp, "content", resp)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content).strip(), docs


def stream_rag_answer(
    user_id: str,
    question: str,
    *,
    provider: str = "Gemini",
    llm: Optional[Any] = None,
    embeddings: Optional[Any] = None,
    k: int = 4,
) -> tuple[Iterator[str], list[Document]]:
    """Retrieve top chunks and return a token stream + source documents for Task 4 chat."""
    clean_q = validate_text_length(question, MAX_CHAT_LEN, "Message")
    docs = retrieve_top_chunks(
        user_id, clean_q, provider=provider, embeddings=embeddings, k=k, use_cache=True
    )
    if not docs:
        def _empty_stream() -> Iterator[str]:
            yield NOT_FOUND_RESPONSE
        return _empty_stream(), []

    active_llm = llm or get_cached_llm(provider, temperature=0.0, streaming=True)
    messages = build_rag_messages(clean_q, docs)

    def _token_gen() -> Iterator[str]:
        for chunk in active_llm.stream(messages):
            text = getattr(chunk, "content", chunk)
            if isinstance(text, list):
                text = "".join(
                    p.get("text", "") if isinstance(p, dict) else str(p) for p in text
                )
            if text:
                yield str(text)

    return _token_gen(), docs


def render_citations(source_docs: list[Document], key_prefix: str = "rag") -> None:
    """Render citation chips (file name + page) with source chunk expanders."""
    if not source_docs:
        return

    chips_html = []
    seen = set()
    for doc in source_docs:
        src = str(doc.metadata.get("source_file", "document"))
        page = doc.metadata.get("page_display", 1)
        sig = (src, page)
        if sig in seen:
            continue
        seen.add(sig)
        chips_html.append(
            f'<span class="dm-chip dm-chip-ok">📄 {escape_html(src)} · p. {escape_html(page)}</span>'
        )

    st.markdown(f'<div class="dm-chip-row">{"".join(chips_html)}</div>', unsafe_allow_html=True)

    with st.expander("View cited source chunks", expanded=False):
        for idx, doc in enumerate(source_docs, start=1):
            src = str(doc.metadata.get("source_file", "document"))
            page = doc.metadata.get("page_display", 1)
            st.markdown(f"**Chunk {idx} — {escape_html(src)} (Page {escape_html(page)})**")
            st.code(doc.page_content, language="text")


# ---------------------------------------------------------------------------
# Streamlit UI Page
# ---------------------------------------------------------------------------

def render_rag_page(provider: str) -> None:
    """Render Task 2 UI: Document Q&A Assistant with RAG & Vector Embeddings."""
    user = require_current_user()
    user_id = user["id"]

    render_page_header(
        "2 · Document Q&A (RAG)",
        "Upload PDF or TXT files, index embeddings in ChromaDB, and ask grounded questions with page citations.",
        provider=provider,
        page_key="rag",
    )

    chunk_count = get_stored_chunk_count(user_id, provider)
    user_files = list_user_uploaded_files(user_id)

    c_stat, c_clear = st.columns([2.4, 1.3], vertical_alignment="center")
    with c_stat:
        render_html(
            f"""
            <div class="dm-chip-row" style="margin:0;">
                <span class="dm-chip dm-chip-accent">📦 {chunk_count} chunks stored</span>
                <span class="dm-chip">📁 {len(user_files)}/{MAX_FILES_PER_USER} files</span>
            </div>
            """
        )
    with c_clear:
        if st.button("Clear my knowledge base", key="rag_clear_kb", use_container_width=True):
            clear_user_knowledge_base(user_id)
            st.session_state["rag_messages"] = []
            show_toast("Knowledge base cleared", icon="🧹")
            st.rerun()

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT documents (max 10 MB each, up to 5 files)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="rag_file_uploader",
    )

    if uploaded_files and st.button("Index uploaded documents", type="primary", key="rag_index_btn"):
        progress = st.progress(0, text="Validating and splitting files…")
        total = len(uploaded_files)
        total_chunks = 0
        for idx, uf in enumerate(uploaded_files, start=1):
            progress.progress(
                int(((idx - 1) / total) * 100),
                text=f"Reading {uf.name} ({idx}/{total})…",
            )
            added = ingest_file_bytes(
                user_id,
                uf.name,
                uf.getvalue(),
                provider=provider,
            )
            total_chunks += added
            progress.progress(int((idx / total) * 100), text=f"Indexed {uf.name}")
        progress.empty()
        show_toast(f"Document ready ({total_chunks} chunks stored)", icon="✅")
        st.rerun()

    st.markdown("**Suggested questions**")
    sq1, sq2, sq3 = st.columns(3)
    suggested = [
        "Summarize the key points and main conclusions in my documents.",
        "What dates, totals, or key metrics are mentioned in the documents?",
        "What security controls, rules, or requirements are specified?",
    ]
    chosen_prompt: Optional[str] = None
    for col, q_text, idx in zip([sq1, sq2, sq3], suggested, [1, 2, 3]):
        with col:
            if st.button(q_text, key=f"rag_suggest_{idx}", use_container_width=True):
                chosen_prompt = q_text

    if "rag_messages" not in st.session_state:
        st.session_state["rag_messages"] = []

    if not st.session_state["rag_messages"]:
        st.info(
            "Upload a PDF or TXT document above and ask a question below. "
            "Answers come strictly from your documents with page citations."
        )

    for msg in st.session_state["rag_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_citations(msg["sources"], key_prefix="hist")

    user_q = st.chat_input("Ask a question about your uploaded documents…", key="rag_chat_input")
    active_q = chosen_prompt or user_q

    if active_q:
        clean_q = validate_text_length(active_q, MAX_CHAT_LEN, "Question")
        st.session_state["rag_messages"].append({"role": "user", "content": clean_q})
        with st.chat_message("user"):
            st.markdown(clean_q)

        with st.chat_message("assistant"):
            check_and_consume_llm_quota(user_id)
            skel = st.empty()
            with skel.container():
                render_skeleton_cards(2)
            with st.spinner("Reading your document…"):
                answer, docs = answer_question_rag(
                    user_id,
                    clean_q,
                    provider=provider,
                )
            skel.empty()
            st.markdown(answer)
            if answer.strip() != NOT_FOUND_RESPONSE and docs:
                render_citations(docs, key_prefix=f"turn_{len(st.session_state['rag_messages'])}")

        st.session_state["rag_messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "sources": docs if answer.strip() != NOT_FOUND_RESPONSE else [],
            }
        )
