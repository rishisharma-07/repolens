"""Offline unit tests for github_client.py using httpx.MockTransport."""

from __future__ import annotations

import base64
import httpx
import pytest

from github_client import (
    MAX_FILE_BYTES,
    MAX_TREE_PATHS,
    FileBlockedError,
    GitHubClient,
    GitHubError,
    InvalidRepoError,
    PrivateRepoError,
    RateLimitError,
    RepoNotFoundError,
    RepoRef,
    is_sensitive_file,
    parse_repo_url,
)


def _make_client(handler, token: str | None = None) -> GitHubClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return GitHubClient(http_client=http, token=token)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


# --- URL parsing ---


@pytest.mark.parametrize(
    "raw,owner,repo",
    [
        ("owner/repo", "owner", "repo"),
        ("https://github.com/fastapi/fastapi", "fastapi", "fastapi"),
        ("https://github.com/fastapi/fastapi/", "fastapi", "fastapi"),
        ("https://github.com/fastapi/fastapi.git", "fastapi", "fastapi"),
        ("  github.com/psf/requests  ", "psf", "requests"),
    ],
)
def test_parse_repo_url_valid(raw: str, owner: str, repo: str) -> None:
    ref = parse_repo_url(raw)
    assert ref == RepoRef(owner=owner, repo=repo)
    assert ref.full_name == f"{owner}/{repo}"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not-a-repo",
        "https://gitlab.com/owner/repo",
        "ftp://github.com/owner/repo",
        "https://github.com/owner/repo/extra/path",
        "../repo",
        "owner/..",
    ],
)
def test_parse_repo_url_invalid(raw: str) -> None:
    with pytest.raises(InvalidRepoError):
        parse_repo_url(raw)


# --- Sensitive file checks ---


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".env.example",
        "config/.env.production",
        "certs/server.pem",
        "secrets/private.key",
        "ssl/bundle.crt",
        "ssl/app.pfx",
        "ssh/id_rsa",
        "ssh/id_ed25519",
    ],
)
def test_is_sensitive_file_blocks_secrets(path: str) -> None:
    assert is_sensitive_file(path) is True


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "src/app.py",
        "src/env_utils.py",
        "docs/keys.md",
    ],
)
def test_is_sensitive_file_allows_normal_files(path: str) -> None:
    assert is_sensitive_file(path) is False


# --- Repo metadata ---


def test_get_repo_meta_public_pins_commit_sha() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/acme/demo":
            return httpx.Response(
                200,
                json={
                    "name": "demo",
                    "owner": {"login": "acme"},
                    "private": False,
                    "default_branch": "main",
                    "description": "Demo repo",
                },
            )
        if request.url.path == "/repos/acme/demo/branches/main":
            return httpx.Response(200, json={"commit": {"sha": "abc123"}})
        return httpx.Response(404)

    client = _make_client(handler, token="ghp_testtoken")
    meta = client.get_repo_meta(RepoRef("acme", "demo"))
    assert meta.commit_sha == "abc123"
    assert meta.default_branch == "main"
    assert meta.private is False
    assert meta.description == "Demo repo"


def test_get_repo_meta_rejects_private_repo_even_with_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer ghp_secret"
        return httpx.Response(
            200,
            json={"name": "secret", "owner": {"login": "acme"}, "private": True},
        )

    client = _make_client(handler, token="ghp_secret")
    with pytest.raises(PrivateRepoError):
        client.get_repo_meta(RepoRef("acme", "secret"))


# --- Error mapping ---


def test_get_repo_meta_not_found() -> None:
    client = _make_client(lambda req: httpx.Response(404))
    with pytest.raises(RepoNotFoundError):
        client.get_repo_meta(RepoRef("acme", "missing"))


def test_get_repo_meta_rate_limited_403() -> None:
    client = _make_client(
        lambda req: httpx.Response(403, headers={"X-RateLimit-Remaining": "0"})
    )
    with pytest.raises(RateLimitError):
        client.get_repo_meta(RepoRef("acme", "demo"))


def test_get_repo_meta_server_error() -> None:
    client = _make_client(lambda req: httpx.Response(500))
    with pytest.raises(GitHubError) as exc_info:
        client.get_repo_meta(RepoRef("acme", "demo"))
    assert exc_info.value.status_code == 502


# --- Tree filtering & 300-path cap ---


def test_get_repo_tree_filters_sensitive_ignored_binary_and_large() -> None:
    entries = [
        {"path": "README.md", "type": "blob", "size": 100},
        {"path": "src/main.py", "type": "blob", "size": 500},
        {"path": "src", "type": "tree"},
        {"path": ".env", "type": "blob", "size": 20},
        {"path": ".env.example", "type": "blob", "size": 20},
        {"path": "keys/server.pem", "type": "blob", "size": 100},
        {"path": "keys/id_rsa", "type": "blob", "size": 100},
        {"path": "node_modules/pkg/index.js", "type": "blob", "size": 100},
        {"path": "images/logo.png", "type": "blob", "size": 100},
        {"path": "data/big.json", "type": "blob", "size": MAX_FILE_BYTES + 1},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/acme/demo/git/trees/abc123"
        assert request.url.params["recursive"] == "1"
        return httpx.Response(200, json={"tree": entries, "truncated": False})

    client = _make_client(handler)
    tree = client.get_repo_tree(RepoRef("acme", "demo"), "abc123")
    assert tree.paths == ["README.md", "src/main.py"]
    assert tree.total_matching == 2
    assert tree.truncated is False


def test_get_repo_tree_caps_at_300_paths() -> None:
    entries = [
        {"path": f"src/file_{i:03d}.py", "type": "blob", "size": 10}
        for i in range(350)
    ]
    client = _make_client(
        lambda req: httpx.Response(200, json={"tree": entries, "truncated": False})
    )
    tree = client.get_repo_tree(RepoRef("acme", "demo"), "abc123")
    assert len(tree.paths) == MAX_TREE_PATHS == 300
    assert tree.total_matching == 350
    assert tree.truncated is True


# --- Reading files ---


def test_read_file_decodes_and_numbers_lines() -> None:
    content = "def hello():\n    return 'hi'\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/acme/demo/contents/src/app.py"
        assert request.url.params["ref"] == "abc123"
        return httpx.Response(
            200,
            json={
                "type": "file",
                "encoding": "base64",
                "size": len(content),
                "content": _b64(content),
            },
        )

    client = _make_client(handler)
    repo_file = client.read_file(RepoRef("acme", "demo"), "src/app.py", "abc123")
    assert repo_file.lines == ["def hello():", "    return 'hi'"]
    assert repo_file.numbered_text() == "1: def hello():\n2:     return 'hi'"


def test_read_file_blocks_sensitive_and_traversal_without_network() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    client = _make_client(handler)
    with pytest.raises(FileBlockedError):
        client.read_file(RepoRef("acme", "demo"), ".env", "abc123")
    with pytest.raises(FileBlockedError):
        client.read_file(RepoRef("acme", "demo"), "../etc/passwd", "abc123")
    with pytest.raises(FileBlockedError):
        client.read_file(RepoRef("acme", "demo"), "certs/priv.key", "abc123")
    assert called is False


def test_read_file_blocks_over_60kb_and_binary() -> None:
    big = "a" * (MAX_FILE_BYTES + 1)
    client = _make_client(
        lambda req: httpx.Response(
            200,
            json={"type": "file", "encoding": "base64", "size": len(big), "content": _b64(big)},
        )
    )
    with pytest.raises(FileBlockedError):
        client.read_file(RepoRef("acme", "demo"), "big.txt", "abc123")

    binary_b64 = base64.b64encode(b"hello\x00world").decode("ascii")
    client_bin = _make_client(
        lambda req: httpx.Response(
            200,
            json={"type": "file", "encoding": "base64", "size": 11, "content": binary_b64},
        )
    )
    with pytest.raises(FileBlockedError):
        client_bin.read_file(RepoRef("acme", "demo"), "blob.dat", "abc123")
