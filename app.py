"""FastAPI web server for RepoLens (sync routes, no database, strict headers)."""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field, field_validator

from agent import AgentError, AgentResult, build_genai_client, run_agent
from github_client import GitHubClient, GitHubError, parse_repo_url

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DEFAULT_PER_IP_PER_MINUTE = 10
DEFAULT_DAILY_LIMIT = 100
DEFAULT_TRUSTED_PROXY_HOPS = 0
HTTP_TIMEOUT_SECONDS = 15.0

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    """Read an integer environment variable safely, falling back on invalid values."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


class RateLimiter:
    """Thread-safe in-memory per-IP (1 min window) and global daily rate limiter."""

    def __init__(
        self,
        per_ip_per_minute: int = DEFAULT_PER_IP_PER_MINUTE,
        daily_limit: int = DEFAULT_DAILY_LIMIT,
        clock: Any = None,
        utc_date_fn: Any = None,
    ) -> None:
        self.per_ip_per_minute = per_ip_per_minute
        self.daily_limit = daily_limit
        self._clock = clock or time.monotonic
        self._utc_date = utc_date_fn or (lambda: datetime.now(timezone.utc).date())
        self._lock = threading.Lock()
        self._ip_hits: dict[str, deque[float]] = {}
        self._current_day = self._utc_date()
        self._daily_count = 0

    def check_and_record(self, client_ip: str) -> None:
        """Raise HTTP 429 if the caller exceeds per-IP or global daily limits."""
        now = self._clock()
        today = self._utc_date()
        window_start = now - 60.0

        with self._lock:
            # Reset daily counter when the UTC day rolls over.
            if today != self._current_day:
                self._current_day = today
                self._daily_count = 0
                self._ip_hits.clear()

            if self._daily_count >= self.daily_limit:
                raise HTTPException(
                    status_code=429,
                    detail="Daily request limit reached. Please try again tomorrow.",
                )

            hits = self._ip_hits.setdefault(client_ip, deque())
            while hits and hits[0] <= window_start:
                hits.popleft()

            if len(hits) >= self.per_ip_per_minute:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests from your IP. Please wait a minute and retry.",
                    headers={"Retry-After": "60"},
                )

            hits.append(now)
            self._daily_count += 1


def get_client_ip(request: Request, trusted_proxy_hops: int) -> str:
    """Safely extract the client IP when behind a known number of reverse proxies.

    Clients can forge leftmost entries in X-Forwarded-For, so we count backwards
    from the right edge by `trusted_proxy_hops` (set TRUSTED_PROXY_HOPS=1 on Render).
    When TRUSTED_PROXY_HOPS is 0, X-Forwarded-For is ignored completely.
    """
    fallback = request.client.host if request.client and request.client.host else "unknown"
    if trusted_proxy_hops <= 0:
        return fallback

    forwarded = request.headers.get("x-forwarded-for", "")
    parts = [part.strip() for part in forwarded.split(",") if part.strip()]
    if len(parts) < trusted_proxy_hops:
        return fallback
    return parts[-trusted_proxy_hops]


# --- Request / response schemas ---


class AskRequest(BaseModel):
    repo_url: str = Field(..., min_length=1, max_length=300)
    question: str = Field(..., min_length=1, max_length=500)

    @field_validator("repo_url", "question")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be empty.")
        return stripped


class CitationOut(BaseModel):
    path: str
    start_line: int
    end_line: int
    quote: str
    reason: str
    url: str


class FileReadOut(BaseModel):
    path: str
    reason: str
    size_bytes: int
    line_count: int


class DecisionOut(BaseModel):
    step: int
    action: str
    reason: str
    files: list[str]
    note: str


class AskResponse(BaseModel):
    status: str
    answer: str
    clarification_question: str
    citations: list[CitationOut]
    dropped_citations_count: int
    missing_context: str
    files_read: list[FileReadOut]
    decisions: list[DecisionOut]
    repo: str
    commit_sha: str
    tree_total_matching: int
    tree_truncated: bool


def _to_response(result: AgentResult) -> AskResponse:
    return AskResponse(
        status=result.status,
        answer=result.answer,
        clarification_question=result.clarification_question,
        citations=[
            CitationOut(
                path=c.path,
                start_line=c.start_line,
                end_line=c.end_line,
                quote=c.quote,
                reason=c.reason,
                url=c.url,
            )
            for c in result.citations
        ],
        dropped_citations_count=result.dropped_citations_count,
        missing_context=result.missing_context,
        files_read=[
            FileReadOut(
                path=f.path,
                reason=f.reason,
                size_bytes=f.size_bytes,
                line_count=f.line_count,
            )
            for f in result.files_read
        ],
        decisions=[
            DecisionOut(
                step=d.step,
                action=d.action,
                reason=d.reason,
                files=d.files,
                note=d.note,
            )
            for d in result.decisions
        ],
        repo=result.repo,
        commit_sha=result.commit_sha,
        tree_total_matching=result.tree_total_matching,
        tree_truncated=result.tree_truncated,
    )


# --- App lifespan & dependencies ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rate_limiter = RateLimiter(
        per_ip_per_minute=_env_int("RATE_LIMIT_PER_IP_PER_MINUTE", DEFAULT_PER_IP_PER_MINUTE, 1),
        daily_limit=_env_int("DAILY_REQUEST_LIMIT", DEFAULT_DAILY_LIMIT, 1),
    )
    app.state.trusted_proxy_hops = _env_int("TRUSTED_PROXY_HOPS", DEFAULT_TRUSTED_PROXY_HOPS, 0)
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        app.state.http_client = client
        yield


app = FastAPI(title="RepoLens", lifespan=lifespan)


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    """Attach strict security headers to every HTTP response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = CSP_POLICY
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_github_client(request: Request) -> GitHubClient:
    token = os.getenv("GITHUB_TOKEN")
    return GitHubClient(http_client=request.app.state.http_client, token=token)


def get_genai_client() -> Any:
    return build_genai_client()


def get_rate_limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter


def get_trusted_proxy_hops(request: Request) -> int:
    return int(request.app.state.trusted_proxy_hops)


# --- Routes ---


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse)
def ask_repo(
    payload: AskRequest,
    request: Request,
    github_client: Annotated[GitHubClient, Depends(get_github_client)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    trusted_proxy_hops: Annotated[int, Depends(get_trusted_proxy_hops)],
) -> AskResponse:
    client_ip = get_client_ip(request, trusted_proxy_hops)
    limiter.check_and_record(client_ip)

    try:
        ref = parse_repo_url(payload.repo_url)
        genai_client = get_genai_client()
        meta = github_client.get_repo_meta(ref)
        tree = github_client.get_repo_tree(ref, meta.commit_sha)
        result = run_agent(
            genai_client=genai_client,
            github_client=github_client,
            ref=ref,
            meta=meta,
            tree=tree,
            question=payload.question,
        )
        return _to_response(result)
    except GitHubError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except AgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except HTTPException:
        raise
    except Exception:
        # Never expose tracebacks or environment secrets to the caller.
        raise HTTPException(status_code=500, detail="An unexpected server error occurred.")
