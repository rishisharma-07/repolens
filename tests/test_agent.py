"""Offline unit tests for agent.py using a fake Gemini client (zero API quota)."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors, types

from agent import (
    DEFAULT_GEMINI_MODEL,
    MAX_FILES_READ,
    MAX_READ_ROUNDS,
    AgentError,
    build_genai_client,
    get_gemini_model,
    run_agent,
)
from github_client import GitHubClient, RepoMeta, RepoRef, RepoTree


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _make_github(file_map: dict[str, str]) -> GitHubClient:
    def handler(request: httpx.Request) -> httpx.Response:
        prefix = "/repos/acme/demo/contents/"
        if request.url.path.startswith(prefix):
            path = request.url.path[len(prefix) :]
            if path in file_map:
                content = file_map[path]
                return httpx.Response(
                    200,
                    json={
                        "type": "file",
                        "encoding": "base64",
                        "size": len(content.encode("utf-8")),
                        "content": _b64(content),
                    },
                )
        return httpx.Response(404)

    return GitHubClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _make_tool_response(name: str, args: dict[str, Any], thought_sig: bytes = b"sig123") -> Any:
    """Build a realistic Gemini-like response carrying a thought signature."""
    fc = types.FunctionCall(name=name, args=args)
    part = types.Part(function_call=fc, thought_signature=thought_sig)
    candidate_content = types.Content(role="model", parts=[part])
    candidate = SimpleNamespace(content=candidate_content)
    return SimpleNamespace(candidates=[candidate], function_calls=[fc])


class FakeModels:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
        # Snapshot contents length/items because the agent mutates `contents` across turns.
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if not self._responses:
            raise AssertionError("FakeModels ran out of scripted responses.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeGenAIClient:
    def __init__(self, responses: list[Any]) -> None:
        self.models = FakeModels(responses)


def _meta() -> RepoMeta:
    return RepoMeta(
        owner="acme",
        repo="demo",
        default_branch="main",
        commit_sha="deadbeef",
        private=False,
        description="A small demo repo",
    )


def _tree(paths: list[str]) -> RepoTree:
    return RepoTree(paths=paths, total_matching=len(paths), truncated=False)


# --- Config & client setup ---


def test_get_gemini_model_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert get_gemini_model() == DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-test")
    assert get_gemini_model() == "gemini-custom-test"


def test_build_genai_client_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(AgentError) as exc_info:
        build_genai_client()
    assert exc_info.value.status_code == 503
    assert "GEMINI_API_KEY" in exc_info.value.message


# --- Happy paths ---


def test_read_files_then_give_answer_preserves_thought_signature() -> None:
    files = {"src/app.py": "def run():\n    return 'ok'\n"}
    fake = FakeGenAIClient(
        [
            _make_tool_response(
                "read_files",
                {"paths": ["src/app.py"], "reason": "Check entrypoint."},
                thought_sig=b"thought-sig-1",
            ),
            _make_tool_response(
                "give_answer",
                {
                    "answer": "The app runs via run() and returns 'ok'.",
                    "citations": [
                        {
                            "path": "src/app.py",
                            "start_line": 1,
                            "end_line": 2,
                            "quote": "def run(): return 'ok'",
                            "reason": "Defines entrypoint return value.",
                        }
                    ],
                    "confidence_status": "answered",
                    "missing_context": "",
                },
            ),
        ]
    )

    result = run_agent(
        genai_client=fake,
        github_client=_make_github(files),
        ref=RepoRef("acme", "demo"),
        meta=_meta(),
        tree=_tree(["src/app.py"]),
        question="What does run() return?",
    )

    assert result.status == "answered"
    assert len(result.citations) == 1
    assert result.dropped_citations_count == 0
    assert result.citations[0].url == "https://github.com/acme/demo/blob/deadbeef/src/app.py#L1-L2"
    assert len(result.files_read) == 1
    assert result.files_read[0].reason == "Check entrypoint."
    assert [d.action for d in result.decisions] == ["load_tree", "read_files", "give_answer"]

    # Confirm AFC is disabled and mode=ANY on every turn.
    for call in fake.models.calls:
        cfg = call["config"]
        assert cfg.automatic_function_calling.disable is True
        assert cfg.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.ANY

    # Confirm the second turn preserved the exact candidate content (with thought signature).
    second_turn_contents = fake.models.calls[1]["contents"]
    model_msg = second_turn_contents[1]
    assert model_msg.role == "model"
    assert model_msg.parts[0].thought_signature == b"thought-sig-1"
    assert second_turn_contents[2].role == "user"


def test_ask_clarification_stops_immediately() -> None:
    fake = FakeGenAIClient(
        [_make_tool_response("ask_clarification", {"question": "Which module do you mean?"})]
    )
    result = run_agent(
        genai_client=fake,
        github_client=_make_github({}),
        ref=RepoRef("acme", "demo"),
        meta=_meta(),
        tree=_tree(["a.py", "b.py"]),
        question="How does it work?",
    )
    assert result.status == "needs_clarification"
    assert result.clarification_question == "Which module do you mean?"
    assert len(fake.models.calls) == 1
    assert [d.action for d in result.decisions] == ["load_tree", "ask_clarification"]


# --- Budget enforcement ---


def test_two_read_rounds_forces_give_answer() -> None:
    files = {"a.py": "x = 1\n", "b.py": "y = 2\n"}
    fake = FakeGenAIClient(
        [
            _make_tool_response("read_files", {"paths": ["a.py"], "reason": "Round 1."}),
            _make_tool_response("read_files", {"paths": ["b.py"], "reason": "Round 2."}),
            _make_tool_response(
                "give_answer",
                {
                    "answer": "x is 1 and y is 2.",
                    "citations": [
                        {
                            "path": "a.py",
                            "start_line": 1,
                            "end_line": 1,
                            "quote": "x = 1",
                            "reason": "Defines x.",
                        }
                    ],
                    "confidence_status": "answered",
                    "missing_context": "",
                },
            ),
        ]
    )

    result = run_agent(
        genai_client=fake,
        github_client=_make_github(files),
        ref=RepoRef("acme", "demo"),
        meta=_meta(),
        tree=_tree(["a.py", "b.py"]),
        question="What are x and y?",
    )

    assert len(fake.models.calls) == MAX_READ_ROUNDS + 1
    forced_cfg = fake.models.calls[2]["config"]
    assert forced_cfg.tool_config.function_calling_config.allowed_function_names == ["give_answer"]
    assert result.status == "answered"


def test_five_file_cap_enforced_and_forces_give_answer() -> None:
    paths = [f"f{i}.py" for i in range(7)]
    files = {p: f"val = {i}\n" for i, p in enumerate(paths)}
    fake = FakeGenAIClient(
        [
            _make_tool_response("read_files", {"paths": paths, "reason": "Try reading all 7."}),
            _make_tool_response(
                "give_answer",
                {
                    "answer": "Read first five files.",
                    "citations": [
                        {
                            "path": "f0.py",
                            "start_line": 1,
                            "end_line": 1,
                            "quote": "val = 0",
                            "reason": "First file.",
                        }
                    ],
                    "confidence_status": "answered",
                    "missing_context": "Did not read f5.py or f6.py.",
                },
            ),
        ]
    )

    result = run_agent(
        genai_client=fake,
        github_client=_make_github(files),
        ref=RepoRef("acme", "demo"),
        meta=_meta(),
        tree=_tree(paths),
        question="Summarize all files.",
    )

    assert len(result.files_read) == MAX_FILES_READ == 5
    forced_cfg = fake.models.calls[1]["config"]
    assert forced_cfg.tool_config.function_calling_config.allowed_function_names == ["give_answer"]
    assert result.status == "answered"


# --- Verification & downgrade rule ---


def test_downgrades_answered_when_all_citations_dropped() -> None:
    files = {"a.py": "real = 1\n"}
    fake = FakeGenAIClient(
        [
            _make_tool_response("read_files", {"paths": ["a.py"], "reason": "Inspect a.py."}),
            _make_tool_response(
                "give_answer",
                {
                    "answer": "It sets fake = 999.",
                    "citations": [
                        {
                            "path": "a.py",
                            "start_line": 1,
                            "end_line": 1,
                            "quote": "fake = 999",
                            "reason": "Hallucinated quote.",
                        },
                        {"path": "a.py", "start_line": "oops", "end_line": 1, "quote": "real = 1"},
                    ],
                    "confidence_status": "answered",
                    "missing_context": "",
                },
            ),
        ]
    )

    result = run_agent(
        genai_client=fake,
        github_client=_make_github(files),
        ref=RepoRef("acme", "demo"),
        meta=_meta(),
        tree=_tree(["a.py"]),
        question="What does a.py set?",
    )

    assert result.citations == []
    assert result.dropped_citations_count == 2
    assert result.status == "incomplete_evidence"
    assert "downgraded" in result.missing_context.lower()


# --- Clean error handling ---


def test_handles_quota_429_cleanly() -> None:
    quota_err = errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota"}})
    fake = FakeGenAIClient([quota_err])
    with pytest.raises(AgentError) as exc_info:
        run_agent(
            genai_client=fake,
            github_client=_make_github({}),
            ref=RepoRef("acme", "demo"),
            meta=_meta(),
            tree=_tree(["a.py"]),
            question="Hi?",
        )
    assert exc_info.value.status_code == 429
    assert "quota" in exc_info.value.message.lower()


def test_handles_missing_function_call_cleanly() -> None:
    empty_resp = SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
        function_calls=[],
    )
    fake = FakeGenAIClient([empty_resp])
    with pytest.raises(AgentError) as exc_info:
        run_agent(
            genai_client=fake,
            github_client=_make_github({}),
            ref=RepoRef("acme", "demo"),
            meta=_meta(),
            tree=_tree(["a.py"]),
            question="Hi?",
        )
    assert exc_info.value.status_code == 502


def test_handles_malformed_give_answer_cleanly() -> None:
    fake = FakeGenAIClient(
        [_make_tool_response("give_answer", {"answer": "oops", "confidence_status": "maybe"})]
    )
    with pytest.raises(AgentError) as exc_info:
        run_agent(
            genai_client=fake,
            github_client=_make_github({}),
            ref=RepoRef("acme", "demo"),
            meta=_meta(),
            tree=_tree(["a.py"]),
            question="Hi?",
        )
    assert exc_info.value.status_code == 502
