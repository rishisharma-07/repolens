<h1 align="left">RepoLens <img src="./static/repolens-icon.png" alt="RepoLens Logo" width="48" align="right" /></h1>

Ask questions about any public GitHub repository and get answers backed by **line-numbered, verified citations**.

## Problem & Goal

LLMs often guess file paths, invent quotes, or summarize code they never read. **RepoLens** prevents that with a small, no-database, no-framework pipeline: it fetches real files from the GitHub REST API, runs a bounded Gemini tool loop, and deterministically verifies every citation in pure Python before returning it.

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

## Project Structure

- `app.py` — FastAPI server, lifespan-managed `httpx.Client`, rate limiter, proxy IP helper, and strict security headers.
- `github_client.py` — Sync GitHub API client with URL validation, private-repo rejection, sensitive/60 KB filtering, and a 300-path tree cap.
- `agent.py` — Bounded manual Gemini tool loop (`read_files`, `ask_clarification`, `give_answer`) with thought-signature preservation and citation downgrade logic.
- `evidence.py` — Pure-Python citation verifier that validates quotes against fetched lines and builds pinned `#Lstart-Lend` GitHub URLs.
- `static/index.html` — Single-page HTML UI with zero inline scripts or styles.
- `static/style.css` — Responsive styles loaded from `'self'`.
- `static/app.js` — Client logic rendering all dynamic data safely via `textContent`.
- `static/repolens-icon.png` — RepoLens logo and favicon.
- `tests/` — Offline pytest suite (`test_github_client.py`, `test_evidence.py`, `test_agent.py`, `test_app.py`).
- `requirements.txt` — Python dependencies.
- `.env.example` — Template environment variables.

## Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app:app --reload
```

Add your `GEMINI_API_KEY` to `.env`, then open `http://127.0.0.1:8000`. Health check: `GET /health` returns `{"status": "ok"}`.

### Environment Variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key (or `GOOGLE_API_KEY`) |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model ID used by `agent.py` |
| `GITHUB_TOKEN` | No | — | Raises GitHub API rate limit (60 → 5000 req/hr); private repos remain blocked |
| `RATE_LIMIT_PER_IP_PER_MINUTE` | No | `10` | Per-IP sliding 60-second limit on `POST /api/ask` |
| `DAILY_REQUEST_LIMIT` | No | `100` | Global UTC daily request limit on `POST /api/ask` |
| `TRUSTED_PROXY_HOPS` | No | `0` | Number of trusted reverse proxies (`1` on Render) |

## Running Tests

All 65 tests run offline using mocked GitHub HTTP transport and a fake Gemini client (zero API quota used):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Deploying to Render

1. Connect the repository to a new Render **Web Service** (Python runtime).
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. **Environment Variables:**
   - `GEMINI_API_KEY` (required)
   - `GEMINI_MODEL` (optional, defaults to `gemini-3.5-flash-lite`)
   - `GITHUB_TOKEN` (optional, recommended to raise GitHub's 60 req/hr unauthenticated limit)
   - `TRUSTED_PROXY_HOPS=1` (reads the real client IP appended by Render's proxy instead of spoofable leftmost headers)

## Limitations

- **Tree cap:** Only the first **300 sorted paths** matching safety and size filters are sent to the model.
- **Read budget:** At most **2 `read_files` rounds** and **5 unique files total** per question (each file ≤ **60 KB**).
- **In-memory rate limits:** Counters reset on server restart (no database by design).
- **Free tier cold start:** On Render's free plan, an idle instance may take around a minute to wake up.
- **Public repos only:** Private repositories are always rejected, even if `GITHUB_TOKEN` has access to them.

## Tested Failure Case

- **Failure:** On Turn 2 of live tool calling, the Gemini Developer API returned `400 INVALID_ARGUMENT` (`Role 'tool' is not supported. Please use a valid role: user, model.`) even though all 65 offline mocked tests passed.
- **Fix:** Changed the function-response turn in `agent.py` from `role="tool"` to `role="user"` and updated `tests/test_agent.py`.
- **Live check:** On `pallets/itsdangerous @ 672971d`, `evidence.py` kept **1 verified citation** (`src/itsdangerous/signer.py` L15–L29) and **dropped 2 unverified citations**.
