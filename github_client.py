"""Small synchronous GitHub REST API client for public repositories."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from pathlib import PurePosixPath
import re
from urllib.parse import quote, urlparse

import httpx

GITHUB_API_BASE = "https://api.github.com"
MAX_FILE_BYTES = 60 * 1024  # 60 KB
MAX_TREE_PATHS = 300

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "coverage",
    }
)

_SENSITIVE_SUFFIXES = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".crt",
    ".cer",
    ".der",
    ".jks",
    ".keystore",
)

_SENSITIVE_PREFIXES = (
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
)

_BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bin",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".avi",
        ".pyc",
        ".pyo",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".class",
        ".jar",
    }
)


class GitHubError(Exception):
    """Base error raised for GitHub API or validation failures."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class InvalidRepoError(GitHubError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class PrivateRepoError(GitHubError):
    def __init__(self, message: str = "Only public repositories are supported.") -> None:
        super().__init__(message, status_code=403)


class RepoNotFoundError(GitHubError):
    def __init__(self, message: str = "Repository or file not found.") -> None:
        super().__init__(message, status_code=404)


class RateLimitError(GitHubError):
    def __init__(
        self,
        message: str = "GitHub API rate limit reached. Try again later or add GITHUB_TOKEN.",
    ) -> None:
        super().__init__(message, status_code=429)


class FileBlockedError(GitHubError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


@dataclass(frozen=True)
class RepoRef:
    owner: str
    repo: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


@dataclass(frozen=True)
class RepoMeta:
    owner: str
    repo: str
    default_branch: str
    commit_sha: str
    private: bool
    description: str


@dataclass(frozen=True)
class RepoTree:
    paths: list[str]
    total_matching: int
    truncated: bool


@dataclass(frozen=True)
class RepoFile:
    path: str
    lines: list[str]
    size_bytes: int

    def numbered_text(self) -> str:
        """Format lines with 1-based line numbers for the model."""
        return "\n".join(f"{i}: {line}" for i, line in enumerate(self.lines, start=1))


def parse_repo_url(repo_url: str) -> RepoRef:
    """Parse a GitHub URL or 'owner/repo' string into a validated RepoRef."""
    raw = (repo_url or "").strip()
    if not raw:
        raise InvalidRepoError("Repository URL cannot be empty.")

    if "://" in raw:
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"}:
            raise InvalidRepoError("Only http/https GitHub URLs are allowed.")
        if parsed.hostname not in {"github.com", "www.github.com"}:
            raise InvalidRepoError("Only github.com repositories are supported.")
        path = parsed.path.strip("/")
    elif raw.lower().startswith("github.com/") or raw.lower().startswith("www.github.com/"):
        path = raw.split("/", 1)[1].strip("/")
    else:
        path = raw.strip("/")

    parts = [part for part in path.split("/") if part]
    if len(parts) != 2:
        raise InvalidRepoError("Expected a public repo like 'owner/repo' or 'https://github.com/owner/repo'.")

    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _valid_segment(owner) or not _valid_segment(repo):
        raise InvalidRepoError("Repository owner or name contains invalid characters.")

    return RepoRef(owner=owner, repo=repo)


def _valid_segment(segment: str) -> bool:
    return bool(segment) and segment not in {".", ".."} and bool(_NAME_PATTERN.match(segment))


def is_safe_path(path: str) -> bool:
    """Reject empty paths, absolute paths, backslashes, and traversal segments."""
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        return False
    parts = path.split("/")
    return all(part not in {"", ".", ".."} for part in parts)


def is_ignored_dir(path: str) -> bool:
    parts = path.split("/")[:-1]  # directory segments only
    return any(part in _IGNORED_DIRS for part in parts)


def is_sensitive_file(path: str) -> bool:
    """Block .env* files as well as private key and certificate files."""
    name = PurePosixPath(path).name.lower()
    if any(name.startswith(prefix) for prefix in _SENSITIVE_PREFIXES):
        return True
    if any(name.endswith(suffix) for suffix in _SENSITIVE_SUFFIXES):
        return True
    return False


def is_binary_extension(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in _BINARY_EXTENSIONS


class GitHubClient:
    """Synchronous GitHub API client using an injected httpx.Client."""

    def __init__(
        self,
        http_client: httpx.Client,
        token: str | None = None,
        base_url: str = GITHUB_API_BASE,
    ) -> None:
        self._http = http_client
        self._token = (token or "").strip() or None
        self._base_url = base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "RepoLens/1.0",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _get_json(self, path: str, params: dict[str, str] | None = None) -> dict | list:
        url = f"{self._base_url}{path}"
        try:
            response = self._http.get(url, headers=self._headers(), params=params)
        except httpx.HTTPError as exc:
            raise GitHubError(f"Could not reach GitHub API: {exc}") from exc

        if response.status_code == 404:
            raise RepoNotFoundError("Repository or requested file was not found on GitHub.")
        if response.status_code == 429 or (
            response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0"
        ):
            raise RateLimitError()
        if response.status_code >= 400:
            raise GitHubError(f"GitHub API returned HTTP {response.status_code}.")

        try:
            return response.json()
        except ValueError as exc:
            raise GitHubError("GitHub API returned invalid JSON.") from exc

    def get_repo_meta(self, ref: RepoRef) -> RepoMeta:
        """Fetch repo metadata, reject private repos, and pin the default branch SHA."""
        data = self._get_json(f"/repos/{ref.owner}/{ref.repo}")
        if not isinstance(data, dict):
            raise GitHubError("Unexpected repository metadata format from GitHub.")

        if data.get("private") is True:
            raise PrivateRepoError("Only public repositories are supported.")

        default_branch = data.get("default_branch") or "main"
        branch_data = self._get_json(
            f"/repos/{ref.owner}/{ref.repo}/branches/{quote(default_branch, safe='')}"
        )
        if not isinstance(branch_data, dict):
            raise GitHubError("Unexpected branch metadata format from GitHub.")

        commit_sha = (branch_data.get("commit") or {}).get("sha")
        if not commit_sha:
            raise GitHubError("Could not determine the latest commit SHA for the default branch.")

        return RepoMeta(
            owner=data.get("owner", {}).get("login") or ref.owner,
            repo=data.get("name") or ref.repo,
            default_branch=default_branch,
            commit_sha=commit_sha,
            private=False,
            description=data.get("description") or "",
        )

    def get_repo_tree(self, ref: RepoRef, commit_sha: str) -> RepoTree:
        """Load the repo file tree once, filter out unsafe/large files, and cap at 300 paths."""
        data = self._get_json(
            f"/repos/{ref.owner}/{ref.repo}/git/trees/{quote(commit_sha, safe='')}",
            params={"recursive": "1"},
        )
        if not isinstance(data, dict):
            raise GitHubError("Unexpected tree response format from GitHub.")

        matching: list[str] = []
        for entry in data.get("tree", []):
            if not isinstance(entry, dict) or entry.get("type") != "blob":
                continue
            path = entry.get("path") or ""
            size = entry.get("size")
            if not is_safe_path(path):
                continue
            if is_ignored_dir(path) or is_sensitive_file(path) or is_binary_extension(path):
                continue
            if isinstance(size, int) and size > MAX_FILE_BYTES:
                continue
            matching.append(path)

        matching.sort()
        total_matching = len(matching)
        capped = matching[:MAX_TREE_PATHS]
        truncated = total_matching > MAX_TREE_PATHS or bool(data.get("truncated"))
        return RepoTree(paths=capped, total_matching=total_matching, truncated=truncated)

    def read_file(self, ref: RepoRef, path: str, commit_sha: str) -> RepoFile:
        """Read one UTF-8 text file pinned to commit_sha, enforcing safety and 60 KB limits."""
        if not is_safe_path(path):
            raise FileBlockedError(f"Invalid file path: '{path}'.")
        if is_sensitive_file(path):
            raise FileBlockedError(f"Refusing to read sensitive file: '{path}'.")

        encoded_path = quote(path, safe="/")
        data = self._get_json(
            f"/repos/{ref.owner}/{ref.repo}/contents/{encoded_path}",
            params={"ref": commit_sha},
        )
        if not isinstance(data, dict) or data.get("type") != "file":
            raise FileBlockedError(f"Path '{path}' is not a readable file.")

        reported_size = data.get("size")
        if isinstance(reported_size, int) and reported_size > MAX_FILE_BYTES:
            raise FileBlockedError(f"File '{path}' exceeds the 60 KB size limit.")

        if data.get("encoding") != "base64":
            raise FileBlockedError(f"Unsupported encoding for '{path}'.")

        try:
            raw_bytes = base64.b64decode(data.get("content") or "", validate=False)
        except (binascii.Error, ValueError) as exc:
            raise FileBlockedError(f"Could not decode file '{path}'.") from exc

        if len(raw_bytes) > MAX_FILE_BYTES:
            raise FileBlockedError(f"File '{path}' exceeds the 60 KB size limit.")

        if b"\x00" in raw_bytes:
            raise FileBlockedError(f"File '{path}' appears to be binary.")

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FileBlockedError(f"File '{path}' is not valid UTF-8 text.") from exc

        return RepoFile(path=path, lines=text.splitlines(), size_bytes=len(raw_bytes))
