"""Deterministic citation verification against files fetched from GitHub.

This module is intentionally left as a stub for you to implement using
`tests/test_evidence.py` as your TDD spec.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote  # Hint: use quote(path, safe="/") for GitHub URLs

from github_client import RepoFile


@dataclass(frozen=True)
class RawCitation:
    """A citation proposed by the Gemini model inside `give_answer`."""

    path: str
    start_line: int
    end_line: int
    quote: str
    reason: str = ""


@dataclass(frozen=True)
class VerifiedCitation:
    """A citation that has been proven to match fetched GitHub file lines."""

    path: str
    start_line: int
    end_line: int
    quote: str
    reason: str
    url: str


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying all proposed citations for one request."""

    verified: list[VerifiedCitation]
    dropped_count: int


def _normalize(text: str) -> str:
    """Collapse repeated spaces, tabs, and newlines into single spaces."""
    return " ".join(text.split())


def _is_valid_line_num(value: object) -> bool:
    """Return True only for real integers (rejects bools since bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def verify_citations(
    raw_citations: list[RawCitation],
    files_read: dict[str, RepoFile],
    owner: str,
    repo: str,
    commit_sha: str,
) -> VerificationResult:
    """Verify proposed citations strictly against the lines in `files_read`.

    Rules enforced (drop a citation and increment `dropped_count` if any fail):
    1. `citation.path` must exist in `files_read` (never trust unread files).
    2. Line range must be valid: `1 <= start_line <= end_line <= len(file.lines)`.
    3. `citation.quote` must be non-empty after normalizing whitespace.
    4. Normalized quote must appear inside the joined text of lines `[start_line, end_line]`.
    5. Surviving citations get a pinned GitHub permalink (`#Lstart` or `#Lstart-Lend`).
    """
    verified: list[VerifiedCitation] = []
    dropped = 0

    for citation in raw_citations:
        # 1. Only accept citations pointing to files we actually fetched from GitHub.
        repo_file = files_read.get(citation.path)
        if repo_file is None:
            dropped += 1
            continue

        # 2. Check line numbers are real integers and stay within the file bounds.
        start = citation.start_line
        end = citation.end_line
        if (
            not _is_valid_line_num(start)
            or not _is_valid_line_num(end)
            or start < 1
            or end < start
            or end > len(repo_file.lines)
        ):
            dropped += 1
            continue

        # 3. Reject empty or whitespace-only quotes so the model can't cite nothing.
        norm_quote = _normalize(citation.quote)
        if not norm_quote:
            dropped += 1
            continue

        # 4. Slice the exact 1-based line range (0-based start, exclusive end)
        #    and confirm the quoted text really appears in those lines.
        snippet = " ".join(repo_file.lines[start - 1 : end])
        if norm_quote not in _normalize(snippet):
            dropped += 1
            continue

        # 5. Build a permanent GitHub link pinned to the commit SHA we inspected.
        encoded_path = quote(citation.path, safe="/")
        line_anchor = f"L{start}" if start == end else f"L{start}-L{end}"
        url = f"https://github.com/{owner}/{repo}/blob/{commit_sha}/{encoded_path}#{line_anchor}"

        verified.append(
            VerifiedCitation(
                path=citation.path,
                start_line=start,
                end_line=end,
                quote=citation.quote,
                reason=citation.reason,
                url=url,
            )
        )

    return VerificationResult(verified=verified, dropped_count=dropped)
