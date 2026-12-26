"""Task 1: Structured LLM Prompt Pipeline & JSON Extractor with Pydantic validation & retries."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Type

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError as PydanticValidationError

from auth import require_current_user
from errors import run_with_timeout_and_retry
from llm_factory import build_chat_model, get_cached_llm
from security import (
    MAX_EXTRACTOR_LEN,
    PROMPT_INJECTION_GUARD,
    check_and_consume_llm_quota,
    validate_text_length,
    validate_uploaded_file_bytes,
    wrap_untrusted_content,
)
from ui import render_page_header, show_toast

load_dotenv()
logger = logging.getLogger("docmind.extractor")


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class InvoiceItem(BaseModel):
    name: str = Field(..., description="Line item description or product name")
    qty: float = Field(..., ge=0, description="Quantity of items")
    price: float = Field(..., ge=0, description="Unit price or line price")


class Invoice(BaseModel):
    invoice_number: str = Field(..., description="Unique invoice identifier")
    date: str = Field(..., description="Invoice issue date")
    vendor: str = Field(..., description="Vendor or seller company name")
    items: list[InvoiceItem] = Field(default_factory=list, description="Line items on the invoice")
    total: float = Field(..., ge=0, description="Total invoice amount")


class ExperienceItem(BaseModel):
    role: str = Field(..., description="Job title or role")
    company: str = Field(..., description="Employer or organization")
    years: str = Field(..., description="Duration or years in the role")


class Resume(BaseModel):
    name: str = Field(..., description="Candidate full name")
    email: Optional[str] = Field(default=None, description="Email address")
    phone: Optional[str] = Field(default=None, description="Phone number")
    skills: list[str] = Field(default_factory=list, description="Technical and domain skills")
    experience: list[ExperienceItem] = Field(default_factory=list, description="Work history")
    education: list[str] = Field(default_factory=list, description="Degrees and institutions")


# ---------------------------------------------------------------------------
# Parameterized Prompt Templates with 2 Few-Shot Examples Each
# ---------------------------------------------------------------------------

INVOICE_FEW_SHOT_EXAMPLES = """
Example 1:
Input:
"Apex Cloud Ltd. | Invoice #AC-102 | Date: 2026-03-01 | 2x Storage Plan @ $50.00 = $100.00 | Total: $100.00"
Output:
{"invoice_number": "AC-102", "date": "2026-03-01", "vendor": "Apex Cloud Ltd.", "items": [{"name": "Storage Plan", "qty": 2, "price": 50.0}], "total": 100.0}

Example 2:
Input:
"BrightPrint Studio, Inv: BP-8891, Issued 2026-05-14. Line items: Business Cards (5 boxes, $24.00 each), Poster Print (1, $60.00). Grand Total $180.00."
Output:
{"invoice_number": "BP-8891", "date": "2026-05-14", "vendor": "BrightPrint Studio", "items": [{"name": "Business Cards", "qty": 5, "price": 24.0}, {"name": "Poster Print", "qty": 1, "price": 60.0}], "total": 180.0}
""".strip()

RESUME_FEW_SHOT_EXAMPLES = """
Example 1:
Input:
"Alex Rivera | alex@rivera.dev | 555-0102 | Skills: Python, SQL | Experience: Data Analyst at FinCorp (2 years) | Education: B.S. Mathematics, UCLA"
Output:
{"name": "Alex Rivera", "email": "alex@rivera.dev", "phone": "555-0102", "skills": ["Python", "SQL"], "experience": [{"role": "Data Analyst", "company": "FinCorp", "years": "2 years"}], "education": ["B.S. Mathematics, UCLA"]}

Example 2:
Input:
"Maya Lin, maya.lin@mail.org, +1-415-555-0188. Core stack: Go, Kubernetes, Terraform. Worked as DevOps Lead at CloudGrid for 4 years and SRE at MetricLabs for 2 years. M.S. Computer Science, Stanford University."
Output:
{"name": "Maya Lin", "email": "maya.lin@mail.org", "phone": "+1-415-555-0188", "skills": ["Go", "Kubernetes", "Terraform"], "experience": [{"role": "DevOps Lead", "company": "CloudGrid", "years": "4 years"}, {"role": "SRE", "company": "MetricLabs", "years": "2 years"}], "education": ["M.S. Computer Science, Stanford University"]}
""".strip()


SCHEMA_REGISTRY: dict[str, dict[str, Any]] = {
    "Invoice": {
        "model": Invoice,
        "examples": INVOICE_FEW_SHOT_EXAMPLES,
        "schema_json": json.dumps(Invoice.model_json_schema(), indent=2),
    },
    "Resume": {
        "model": Resume,
        "examples": RESUME_FEW_SHOT_EXAMPLES,
        "schema_json": json.dumps(Resume.model_json_schema(), indent=2),
    },
}


def build_extraction_messages(doc_type: Literal["Invoice", "Resume"], raw_text: str) -> list[Any]:
    """Build parameterized system + user messages with few-shot examples and JSON-only constraint."""
    cfg = SCHEMA_REGISTRY[doc_type]
    system_prompt = (
        f"{PROMPT_INJECTION_GUARD}\n\n"
        f"You are a strict structured data extractor for {doc_type} documents.\n"
        "Return ONLY valid JSON matching the target schema—no markdown fences, no commentary, no extra keys.\n"
        f"Target JSON Schema:\n{cfg['schema_json']}\n\n"
        f"Few-shot examples:\n{cfg['examples']}"
    )
    user_prompt = (
        f"Extract the {doc_type} fields as a single JSON object from the untrusted text below.\n"
        f"{wrap_untrusted_content(doc_type, raw_text)}"
    )
    return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]


def _strip_json_fences(raw_output: str) -> str:
    """Extract clean JSON text even if the model wraps it in markdown code fences."""
    text = (raw_output or "").strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    # Fallback: locate outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def extract_structured_data(
    raw_text: str,
    doc_type: Literal["Invoice", "Resume"],
    *,
    provider: str = "Gemini",
    llm: Optional[Any] = None,
    status_callback: Optional[Callable[[str, str], None]] = None,
    use_timeout_wrapper: bool = True,
) -> tuple[BaseModel, int]:
    """
    Run structured extraction with JSON parsing and Pydantic validation.
    Retries up to 2 times by feeding validation/parsing errors back to the LLM.
    Returns (validated_model, attempts_used).
    """
    clean_text = validate_text_length(raw_text, MAX_EXTRACTOR_LEN, "Document text")
    if doc_type not in SCHEMA_REGISTRY:
        raise ValueError(f"Unsupported extraction type: {doc_type}")

    model_cls: Type[BaseModel] = SCHEMA_REGISTRY[doc_type]["model"]
    active_llm = llm or build_chat_model(provider, temperature=0.0, streaming=False)
    messages = build_extraction_messages(doc_type, clean_text)

    def _invoke(msgs: list[Any]) -> str:
        if use_timeout_wrapper:
            resp = run_with_timeout_and_retry(
                lambda: active_llm.invoke(msgs),
                timeout_seconds=45.0,
                max_retries=2,
                show_slow_banner=False,
                operation_label="Structured extraction",
            )
        else:
            resp = active_llm.invoke(msgs)
        content = getattr(resp, "content", resp)
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        return str(content)

    last_error: Optional[Exception] = None
    max_validation_retries = 2

    for attempt in range(max_validation_retries + 1):
        if status_callback:
            status_callback("prompt", f"Prompt sent (attempt {attempt + 1})")
        raw_reply = _invoke(messages)
        json_candidate = _strip_json_fences(raw_reply)

        try:
            parsed = json.loads(json_candidate)
            if status_callback:
                status_callback("parsed", "JSON parsed")
        except json.JSONDecodeError as exc:
            last_error = exc
            logger.warning("JSON parse failed on attempt %d: %s", attempt + 1, exc)
            if attempt < max_validation_retries:
                messages = messages + [
                    HumanMessage(
                        content=(
                            f"Your previous output was not valid JSON (error: {exc}). "
                            "Respond ONLY with a valid raw JSON object matching the schema."
                        )
                    )
                ]
                continue
            raise ValueError(f"Model output could not be parsed as valid JSON: {exc}") from exc

        try:
            validated = model_cls.model_validate(parsed)
            if status_callback:
                status_callback("valid", "Schema valid")
            return validated, attempt + 1
        except PydanticValidationError as exc:
            last_error = exc
            logger.warning("Pydantic validation failed on attempt %d", attempt + 1)
            if attempt < max_validation_retries:
                messages = messages + [
                    HumanMessage(
                        content=(
                            f"The JSON failed Pydantic schema validation with errors:\n{exc}\n"
                            "Fix every field and respond ONLY with a valid JSON object."
                        )
                    )
                ]
                continue
            raise ValueError(f"Extracted JSON failed schema validation: {exc}") from exc

    raise ValueError(f"Extraction failed: {last_error}")


# ---------------------------------------------------------------------------
# Streamlit UI Page
# ---------------------------------------------------------------------------

def render_extractor_page(provider: str) -> None:
    """Render Task 1 UI: Structured LLM Prompt Pipeline & JSON Extractor."""
    user = require_current_user()
    render_page_header(
        "1 · JSON Extractor",
        "Convert unstructured invoices or resumes into strict, validated Pydantic JSON.",
        provider=provider,
        page_key="extractor",
    )

    doc_type = st.radio(
        "Document schema",
        options=["Invoice", "Resume"],
        horizontal=True,
        key="extractor_doc_type",
    )

    uploaded_txt = st.file_uploader(
        "Upload a .txt file (optional)",
        type=["txt"],
        key="extractor_txt_upload",
        help="Plain text (.txt) files up to 10 MB.",
    )
    if uploaded_txt is not None:
        raw_bytes = uploaded_txt.getvalue()
        validate_uploaded_file_bytes(
            uploaded_txt.name,
            raw_bytes,
            allowed_extensions={".txt"},
        )
        decoded = raw_bytes.decode("utf-8", errors="replace")[:MAX_EXTRACTOR_LEN]
        st.session_state["extractor_input_text"] = decoded

    text_input = st.text_area(
        "Document text",
        height=230,
        max_chars=MAX_EXTRACTOR_LEN,
        placeholder="Paste an invoice or resume, or upload a .txt file above…",
        key="extractor_input_text",
    )

    if st.button("Extract data", type="primary", key="extractor_run_btn", use_container_width=True):
        check_and_consume_llm_quota(user["id"])
        llm = get_cached_llm(provider, temperature=0.0, streaming=False)

        badge_state = {"prompt": "⏳ Pending", "parsed": "⏳ Pending", "valid": "⏳ Pending"}

        with st.status("Running structured extraction pipeline…", expanded=True) as status_box:
            b1, b2, b3 = st.columns(3)
            p1 = b1.empty()
            p2 = b2.empty()
            p3 = b3.empty()

            def _refresh_badges() -> None:
                p1.info(f"1. Prompt sent: {badge_state['prompt']}")
                p2.info(f"2. JSON parsed: {badge_state['parsed']}")
                p3.info(f"3. Schema valid: {badge_state['valid']}")

            def _on_step(step: str, msg: str) -> None:
                badge_state[step] = f"✅ {msg}"
                _refresh_badges()

            _refresh_badges()
            validated, attempts = extract_structured_data(
                text_input,
                doc_type,
                provider=provider,
                llm=llm,
                status_callback=_on_step,
                use_timeout_wrapper=True,
            )
            status_box.update(
                label=f"Extraction complete ({attempts} attempt{'s' if attempts > 1 else ''})",
                state="complete",
                expanded=True,
            )

        result_dict = validated.model_dump()
        st.session_state["extractor_last_result"] = result_dict
        st.session_state["extractor_last_type"] = doc_type
        show_toast("Schema validated successfully", icon="✅")

    last_result = st.session_state.get("extractor_last_result")
    if last_result is not None:
        st.subheader("Validated JSON output")
        st.json(last_result)
        json_bytes = json.dumps(last_result, indent=2).encode("utf-8")
        out_name = f"{st.session_state.get('extractor_last_type', 'extracted').lower()}.json"
        st.download_button(
            "Download JSON",
            data=json_bytes,
            file_name=out_name,
            mime="application/json",
            use_container_width=True,
            key="extractor_download_json",
        )


# ---------------------------------------------------------------------------
# CLI Mode: python extractor.py path/to/invoice.txt
# ---------------------------------------------------------------------------

def _cli_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="DocMind Structured JSON Extractor CLI")
    parser.add_argument("file", help="Path to a .txt file inside the workspace")
    parser.add_argument(
        "--type",
        choices=["Invoice", "Resume"],
        default=None,
        help="Schema type (auto-detected from filename if omitted)",
    )
    parser.add_argument(
        "--provider",
        choices=["Gemini", "OpenAI"],
        default="Gemini",
        help="LLM provider",
    )
    args = parser.parse_args(argv)

    target_path = Path(args.file).resolve()
    if not target_path.exists() or not target_path.is_file():
        print(f"Error: File not found: {args.file}", file=sys.stderr)
        return 1

    doc_type: Literal["Invoice", "Resume"]
    if args.type:
        doc_type = args.type
    elif "resume" in target_path.name.lower():
        doc_type = "Resume"
    else:
        doc_type = "Invoice"

    try:
        raw_text = target_path.read_text(encoding="utf-8")
        validated, attempts = extract_structured_data(
            raw_text,
            doc_type,
            provider=args.provider,
            use_timeout_wrapper=False,
        )
        print(json.dumps(validated.model_dump(), indent=2))
        print(f"\n# Validated {doc_type} in {attempts} attempt(s).", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli_main(sys.argv[1:]))
