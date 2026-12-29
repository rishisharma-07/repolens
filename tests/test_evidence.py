"""TDD tests for evidence.py (expected to fail until you implement verify_citations)."""

from __future__ import annotations

from evidence import RawCitation, VerifiedCitation, verify_citations
from github_client import RepoFile

OWNER = "acme"
REPO = "demo"
SHA = "abc123def"


def _sample_files() -> dict[str, RepoFile]:
    return {
        "src/app.py": RepoFile(
            path="src/app.py",
            lines=[
                "def greet(name: str) -> str:",
                "    return f'Hello, {name}!'",
                "",
                "def main():",
                "    print(greet('world'))",
            ],
            size_bytes=95,
        ),
        "docs/getting started.md": RepoFile(
            path="docs/getting started.md",
            lines=[
                "# Demo",
                "Install dependencies with pip install -r requirements.txt",
            ],
            size_bytes=64,
        ),
    }


def test_valid_single_line_citation() -> None:
    raw = [
        RawCitation(
            path="src/app.py",
            start_line=2,
            end_line=2,
            quote="return f'Hello, {name}!'",
            reason="Shows greeting format.",
        )
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.dropped_count == 0
    assert result.verified == [
        VerifiedCitation(
            path="src/app.py",
            start_line=2,
            end_line=2,
            quote="return f'Hello, {name}!'",
            reason="Shows greeting format.",
            url="https://github.com/acme/demo/blob/abc123def/src/app.py#L2",
        )
    ]


def test_valid_multi_line_citation_normalizes_whitespace() -> None:
    raw = [
        RawCitation(
            path="src/app.py",
            start_line=1,
            end_line=2,
            quote="def greet(name: str) -> str: return f'Hello, {name}!'",
            reason="Greeting function definition.",
        )
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.dropped_count == 0
    assert len(result.verified) == 1
    assert result.verified[0].url == "https://github.com/acme/demo/blob/abc123def/src/app.py#L1-L2"


def test_drops_unread_or_hallucinated_file() -> None:
    raw = [
        RawCitation(
            path="src/does_not_exist.py",
            start_line=1,
            end_line=1,
            quote="def fake():",
            reason="Model invented this file.",
        )
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.verified == []
    assert result.dropped_count == 1


def test_drops_out_of_range_and_reversed_lines() -> None:
    raw = [
        RawCitation(path="src/app.py", start_line=0, end_line=1, quote="def greet"),
        RawCitation(path="src/app.py", start_line=3, end_line=2, quote="def greet"),
        RawCitation(path="src/app.py", start_line=1, end_line=99, quote="def greet"),
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.verified == []
    assert result.dropped_count == 3


def test_drops_quote_mismatch_even_if_in_same_file_outside_range() -> None:
    raw = [
        RawCitation(
            path="src/app.py",
            start_line=1,
            end_line=2,
            quote="print(greet('world'))",  # This text is on line 5, not lines 1-2
            reason="Wrong line range.",
        )
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.verified == []
    assert result.dropped_count == 1


def test_drops_empty_or_whitespace_quote() -> None:
    raw = [
        RawCitation(path="src/app.py", start_line=1, end_line=2, quote="   \n  "),
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.verified == []
    assert result.dropped_count == 1


def test_encodes_spaces_in_github_url() -> None:
    raw = [
        RawCitation(
            path="docs/getting started.md",
            start_line=2,
            end_line=2,
            quote="pip install -r requirements.txt",
        )
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert result.dropped_count == 0
    assert (
        result.verified[0].url
        == "https://github.com/acme/demo/blob/abc123def/docs/getting%20started.md#L2"
    )


def test_mixed_valid_and_invalid_citations() -> None:
    raw = [
        RawCitation(
            path="src/app.py",
            start_line=4,
            end_line=5,
            quote="def main(): print(greet('world'))",
            reason="Entrypoint.",
        ),
        RawCitation(
            path="src/app.py",
            start_line=4,
            end_line=5,
            quote="totally made up code",
            reason="Hallucinated quote.",
        ),
    ]
    result = verify_citations(raw, _sample_files(), OWNER, REPO, SHA)
    assert len(result.verified) == 1
    assert result.dropped_count == 1
    assert result.verified[0].start_line == 4


def test_empty_input_returns_empty_result() -> None:
    result = verify_citations([], _sample_files(), OWNER, REPO, SHA)
    assert result.verified == []
    assert result.dropped_count == 0
