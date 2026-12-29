# RepoLens

Ask questions about any public GitHub repository and get answers backed by **line-numbered, verified citations**.

## Problem & Goal

LLMs often guess file paths, hallucinate quotes, or summarize code they never read. **RepoLens** fixes that with a tiny, no-database, no-framework pipeline: it fetches real files from the GitHub API, runs a bounded Gemini tool loop, and deterministically verifies every single citation in pure Python before showing it to the user.

## Architecture

```text
Browser (static/index.html + style.css + app.js)
   │  POST /api/ask  { repo_url, question (≤ 500 chars) }
   ▼
FastAPI (app.py)
   │  • Strict CSP & security headers (no unsafe-inline, no open CORS)
   │  • Thread-safe per-IP (10/min) + daily (100/UTC day) rate limiter
   │  • Safe proxy IP lookup (TRUSTED_PROXY_HOPS)
   ▼
GitHub REST API (github_client.py)
   │  1. Reject private repos (even if GITHUB_TOKEN can read them)
   │  2. Pin latest commit_sha on default branch
   │  3. Load filtered file tree ONCE (skip .env*, keys/certs, binaries, >60 KB; cap 300 paths)
   ▼
Gemini Manual Tool Loop (agent.py, sync google-genai, AFC disabled, mode=ANY)
   │  • read_files(paths, reason)   ──► max 2 read rounds, max 5 unique files total
   │  • ask_clarification(question) ──► returns needs_clarification immediately
   │  • give_answer(...)            ──► forced via allowed_function_names once budget is hit
   │  • Preserves full candidate content (thought signatures) on tool turns
   ▼
Verification Gate (evidence.py)
   │  • Pure Python check: file read? valid 1-based lines? quote in lines?
   │  • Builds pinned GitHub permalink (.../blob/{sha}/{path}#Lstart-Lend)
   │  • Drops unverified citations & counts them
   │  • Never shows "answered" if 0 verified citations survive -> "incomplete_evidence"
   ▼
JSON response -> Safe DOM UI (textContent only, no raw innerHTML)
```

## Local Setup (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your local .env file from the template and add GEMINI_API_KEY
Copy-Item .env.example .env

# 4. Run the server
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`. Health check: `GET /health` returns `{"status": "ok"}`.

### Environment Variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key (or `GOOGLE_API_KEY`) |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model ID used by `agent.py` |
| `GITHUB_TOKEN` | No | — | Raises GitHub API rate limit (60 → 5000 req/hr); private repos stay blocked |
| `RATE_LIMIT_PER_IP_PER_MINUTE` | No | `10` | Per-IP sliding 60-second limit on `POST /api/ask` |
| `DAILY_REQUEST_LIMIT` | No | `100` | Global UTC daily request limit on `POST /api/ask` |
| `TRUSTED_PROXY_HOPS` | No | `0` | Number of trusted reverse proxies (`1` on Render) |

## Running Tests

All 65 tests run completely offline (mocked GitHub HTTP transport and fake Gemini client—zero API quota used):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

*(Using `python -m pytest` ensures the project folder is on `sys.path`.)*

## Deploying to Render

1. Connect the GitHub repository to a new Render **Web Service** (Python runtime).
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. **Environment Variables:**
   - `GEMINI_API_KEY` (required)
   - `GEMINI_MODEL` (optional, defaults to `gemini-3.5-flash-lite`)
   - `GITHUB_TOKEN` (optional, recommended to avoid GitHub's 60 req/hr unauthenticated limit)
   - `TRUSTED_PROXY_HOPS=1` (so rate limiting uses the real client IP appended by Render's proxy instead of a spoofable header)

## Honest Limitations

- **Tree cap:** Only the first **300 sorted paths** matching safety/size filters are sent to the model. Very large repositories may have important files past path 300.
- **Read budget:** At most **2 `read_files` rounds** and **5 unique files total** per question (each file ≤ **60 KB**). Cross-cutting questions over large repos may return `incomplete_evidence`.
- **In-memory rate limits:** Counters reset whenever the server restarts (no database by design).
- **Free tier cold start:** On Render's free plan, an idle instance may take around a minute to wake up.
- **Public repos only:** Private repositories are always rejected, even if `GITHUB_TOKEN` has access to them.

## Tested Failure Case

- **Failure:** On Turn 2 of live tool calling, the Gemini Developer API returned `400 INVALID_ARGUMENT` (`Role 'tool' is not supported. Please use a valid role: user, model.`) even though all 65 offline mocked tests passed and doc snippets showed `role="tool"`.
- **Fix:** Changed the function-response turn in `agent.py` from `role="tool"` to `role="user"` and updated `tests/test_agent.py` to assert `role == "user"`.
- **Live verification (`pallets/itsdangerous @ 672971d`):** `POST /api/ask` returned `HTTP 200` with status `answered`; `evidence.py` kept **1 verified citation** (`src/itsdangerous/signer.py` L15–L29) and **dropped 2 unverified citations**.

## Interview Cheat Sheet

- **`github_client.py`** — Sync `httpx.Client` wrapper around the GitHub REST API. Parses/validates URLs, rejects private repos, pins reads to `commit_sha`, skips `.env*`/keys/certs/binaries/>60 KB files, and caps the tree at 300 paths.
- **`evidence.py`** — Pure-Python citation verifier with zero network or AI calls. Checks that every cited file was actually read, line bounds are valid integers, and the whitespace-normalized quote appears inside those exact lines, then builds a pinned `#Lstart-Lend` GitHub permalink.
- **`agent.py`** — ~260-line manual Gemini tool loop (`google-genai`, no framework). Disables AFC, forces tool calls (`mode=ANY`), preserves thought signatures (`response.candidates[0].content`), enforces the 2-round / 5-file cap by restricting the final turn to `give_answer`, and downgrades `"answered"` to `"incomplete_evidence"` if zero citations survive verification.
- **`app.py`** — Sync FastAPI server with a lifespan-managed shared `httpx.Client`, strict CSP/security headers, no open CORS, thread-safe per-IP + daily rate limiting, safe `X-Forwarded-For` handling via `TRUSTED_PROXY_HOPS`, and clean error responses with no tracebacks or secrets.
- **`static/index.html`, `static/style.css`, `static/app.js`** — Single-page vanilla frontend with no build step. Separate CSS/JS files allow a strict `script-src 'self'; style-src 'self'` CSP, and all dynamic output is rendered with `textContent` to prevent XSS.
- **`tests/`** — 65 fast offline unit and API tests using `httpx.MockTransport`, a fake Gemini client, and FastAPI `TestClient` with `dependency_overrides`.
