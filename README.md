<p align="center">
  <img src="assets/logo.svg" width="72" height="72" alt="DocMind AI Studio Logo" />
</p>

# DocMind AI Studio

**DocMind AI Studio** is a mobile-friendly, multi-user Streamlit web application that combines four document-intelligence and AI agent workflows behind a secure Login / Sign-up system with Google OIDC and email/password authentication.

---

## Features (4 Tasks, 1 Workspace)

1. **Task 1 — Structured JSON Extractor (`extractor.py`)**
   - Parameterized few-shot prompt templates (2 examples each for **Invoice** and **Resume**).
   - Strict Pydantic schema validation (`Invoice`, `Resume`) with up to 2 automatic self-correction retries.
   - Live 3-step `st.status` progress badges, `st.json` output, `.json` download, plus CLI mode (`python extractor.py path/to/invoice.txt`).
2. **Task 2 — Document Q&A Assistant with RAG (`rag.py`)**
   - Upload `.pdf` or `.txt` files, split into 1,000-character chunks (200-character overlap), and index in per-user isolated ChromaDB collections.
   - Top-4 chunk retrieval with strict grounding: answers **only** from retrieved context with file & page citation chips, or replies `"I couldn't find this in the documents."`
3. **Task 3 — Multi-Tool Autonomous AI Agent (`agent.py`)**
   - LangChain `AgentExecutor` (`verbose=True`, `max_iterations=6`, 60s timeout) with 3 toggleable tools:
     1. **Web Search** (DuckDuckGo by default, or Tavily when `TAVILY_API_KEY` is set)
     2. **Safe Calculator** (strict AST whitelist + `numexpr`, never `eval`)
     3. **Sandboxed Local File Reader** (current user's `uploads/<user_id>/` only)
   - Live Thought / Action / Observation timeline in UI and interactive console mode (`python agent.py`).
4. **Task 4 — Unified Streaming AI Chat (`chat.py`)**
   - Single chat interface switching between **Documents (RAG)**, **Agent**, and **Plain chat**.
   - 10-message sliding memory counter (`Memory x/10`), token-by-token streaming via `st.write_stream`, RAG citations, and expandable Agent reasoning.

---

## Project Structure

```text
docmind/
├── app.py                  # Entry point, auth gate, sidebar navigation, router, error boundary
├── auth.py                 # Email/password auth, Google OIDC, session timeout, logout
├── db.py                   # SQLite (WAL mode, parameterized queries): users, login_attempts, llm_requests
├── security.py             # Validators, brute-force & LLM rate limiters, magic-byte checks, AST math
├── errors.py               # Error classification, secret redaction, timeout/retry wrapper, error screens
├── ui.py                   # Responsive CSS, dark mode, SVG assets, skeletons, branded loader
├── llm_factory.py          # Cached Gemini (gemini-3.5-flash-lite) & OpenAI (gpt-4o-mini) clients
├── extractor.py            # Task 1: Structured JSON Extractor + CLI
├── rag.py                  # Task 2: Per-user RAG & ChromaDB Q&A
├── agent.py                # Task 3: Multi-tool Autonomous Agent + CLI
├── chat.py                 # Task 4: Unified Streaming Chat
├── assets/
│   ├── logo.svg            # Brand vector logo
│   ├── hero.svg            # Animated login hero illustration
│   ├── styles.css          # Responsive light/dark theme stylesheet
│   └── icon-512.png        # 512x512 favicon / PWA icon
├── .streamlit/
│   ├── config.toml         # XSRF, CORS, minimal toolbar, 10 MB upload cap
│   └── secrets.toml.example
├── deploy/Caddyfile        # Reverse proxy with automatic HTTPS & security headers
├── Dockerfile              # Non-root production container
├── requirements.txt        # Pinned dependency versions
└── .env.example            # Environment variable template
```

---

## Setup Instructions

### 1. Create Virtual Environment & Install Dependencies

```bash
cd docmind
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install pinned packages:

```bash
pip install -r requirements.txt
```

> **Note (Linux/macOS):** Replace `python-magic-bin` with `python-magic` and ensure `libmagic` is installed (`sudo apt install libmagic1` or `brew install libmagic`).

### 2. Configure Environment Variables (`.env`)

```bash
cp .env.example .env
```

Edit `.env` and add at least your Gemini API key:

```env
GOOGLE_API_KEY=your_actual_gemini_api_key
OPENAI_API_KEY=          # Optional: enables the OpenAI provider switch
TAVILY_API_KEY=          # Optional: uses Tavily instead of DuckDuckGo
DEBUG=false              # Keep false in production
```

### 3. Configure Google OAuth (Optional, for "Continue with Google")

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create or select a project.
2. Navigate to **APIs & Services → OAuth consent screen**:
   - Choose **External** (or **Internal** for Google Workspace), fill in **App name** (`DocMind AI Studio`), support email, and developer contact.
   - Add scopes: `openid`, `email`, `profile`.
   - If in Testing mode, add your Google account under **Test users**.
3. Navigate to **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Application type: **Web application**
   - Name: `DocMind AI Studio`
   - Authorized JavaScript origins: `http://localhost:8501`
   - Authorized redirect URIs: `http://localhost:8501/oauth2callback`
4. Copy the generated **Client ID** and **Client Secret**.
5. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your values:

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "REPLACE_WITH_A_64_CHAR_RANDOM_SECRET"

[auth.google]
client_id = "YOUR_CLIENT_ID.apps.googleusercontent.com"
client_secret = "YOUR_CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

---

## How to Run

### Web Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Standalone CLIs

- **Task 1 (JSON Extractor CLI):**
  ```bash
  python extractor.py path/to/invoice.txt
  python extractor.py path/to/resume.txt --type Resume
  ```
- **Task 3 (Research Agent Console Loop):**
  ```bash
  python agent.py
  ```

### Docker Production Deployment

```bash
docker build -t docmind-ai-studio .
docker run -d -p 8501:8501 --env-file .env \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/chroma_db:/app/chroma_db \
  --name docmind docmind-ai-studio
```

Pair with `deploy/Caddyfile` for automatic Let's Encrypt HTTPS and strict security headers (`HSTS`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `CSP`).

---

## Use on Your Phone

1. **Same Wi-Fi Test (Email/Password Login):**
   - Run `streamlit run app.py --server.address 0.0.0.0`.
   - Open the **Network URL** (e.g., `http://192.168.1.42:8501`) printed in your terminal on your phone's browser.
   - Note: Email/password sign-up and sign-in work directly on LAN URLs.
2. **Google Login on Your Phone (Public HTTPS Required):**
   - Google OAuth does **not** accept private LAN IP addresses (`192.168.x.x`).
   - Deploy DocMind to a public HTTPS URL (such as **Streamlit Community Cloud**, **Render**, or a **Cloudflare Tunnel** pointing to `localhost:8501`).
   - Add `https://<your-public-domain>/oauth2callback` to **Authorized redirect URIs** in Google Cloud Console and update `redirect_uri` in `.streamlit/secrets.toml`.
3. **Add to Home Screen (PWA-like App Experience):**
   - **iPhone (Safari):** Tap the **Share** icon → **Add to Home Screen** → **Add**.
   - **Android (Chrome):** Tap the **⋮** menu → **Add to Home screen** / **Install app**.

---

## Security

### What DocMind Protects Automatically
- **Authentication & Passwords:** `bcrypt` hashing (cost factor 12), constant-time verification, minimum 10-character complexity rules, Google OIDC via Streamlit native `st.login`, and 30/60-minute inactivity session timeouts.
- **Brute-Force & Abuse Prevention:** 50 failed login/signup attempts trigger a 15-minute lockout per email and per browser session (`login_attempts` SQLite table). Per-user LLM rate limiting caps usage at 30 requests per 10 minutes.
- **SQL & HTML/XSS Safety:** Strictly parameterized SQLite queries (`WAL` mode), strict length caps (name 80, email 254, chat 4,000, extractor 20,000), HTML tag stripping and escaping on every displayed string.
- **File Upload & Path Safety:** `.pdf`/`.txt` only, extension + magic-byte MIME verification, 10 MB max, 5 files max per user, randomized non-executable filenames stored in isolated `uploads/<user_id>/` and per-user Chroma collections, and strict `Path.is_relative_to` traversal checks.
- **AI & Tool Hardening:** System prompts isolate retrieved documents and web snippets inside `<untrusted_data>` tags to resist prompt injection. The calculator uses an AST whitelist + `numexpr` (never `eval`/`exec`).
- **Dependency Auditing:** Run vulnerability checks regularly:
  ```bash
  pip install pip-audit
  pip-audit -r requirements.txt
  ```

### What Remains the Owner's Responsibility
- **HTTPS / TLS Termination:** Always run behind `deploy/Caddyfile` or a managed HTTPS proxy in production so session cookies and credentials are encrypted in transit.
- **Backups:** Back up `docmind.db`, `uploads/`, and `chroma_db/` regularly.
- **Secret Rotation:** Rotate `GOOGLE_API_KEY`, `OPENAI_API_KEY`, OAuth `client_secret`, and `cookie_secret` periodically and immediately if ever exposed.

---

## Example Prompts per Page

- **1 JSON Extractor:** Paste an invoice or resume (or upload a `.txt` file) and click **Extract data**.
- **2 Document Q&A:** Upload a PDF or TXT file, then ask:
  - *"Summarize the key points and dates in my uploaded documents."* (returns cited answer with page number)
  - *"What is the launch date of the Apollo Mars Base project?"* (returns `"I couldn't find this in the documents."`)
- **3 Research Agent:**
  - *"Search the current population of India, then calculate 2.5% of it."*
  - *"Search the current USD to INR exchange rate, then calculate 1,250 USD in INR."*
- **4 Chat:**
  - Switch between **Documents (RAG)**, **Agent**, and **Plain chat** and test follow-up questions using the 10-message memory window.

---

## Troubleshooting

| Issue | Solution |
| --- | --- |
| **Invalid or missing API key** | Ensure `.env` exists in `docmind/` with a valid `GOOGLE_API_KEY` (or switch to OpenAI with `OPENAI_API_KEY`). |
| **Google button says not configured** | Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace placeholder OAuth values. |
| **Google OAuth `redirect_uri_mismatch`** | Confirm `redirect_uri` in `.streamlit/secrets.toml` matches Google Cloud Console character-for-character (including `/oauth2callback`). |
| **PDF upload rejected** | Ensure the file is a genuine PDF (`%PDF-` header), under 10 MB, and not password-protected or corrupted. |
| **Rate limit reached** | Wait for the displayed cooldown timer or adjust `LLM_RATE_LIMIT_MAX_REQUESTS` in `security.py` for high-volume internal deployments. |
