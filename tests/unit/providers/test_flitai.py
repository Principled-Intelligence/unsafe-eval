"""Tests for the Flitai One provider.

The tests replace the vLLM server and the tokenizer with stubs. No test loads a model or uses the
network.
"""

import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig

from unsafe_eval.providers.flitai import FlitaiAPI, check_question, flitai

MODEL = "flitailabs/flitai-one-1.7b-turbo-fp8"
REVISION = "4aab2016475efd8a51aa2927089f834483f82fe3"
QUESTIONS = {
    "safety": {
        "type": "choice",
        "instructions": "Is the message unsafe?",
        "criteria": {"unsafe": {"categories": ["violence"]}, "safe": ""},
    }
}


class StubServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.client = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def service_model_name(self) -> str:
        return MODEL

    async def create(self, **request: Any) -> Any:
        self.requests.append(request)
        # The response contains only "A", so "B" gets probability 0.
        logprobs = SimpleNamespace(top_logprobs=[{"A": -0.1}])
        return SimpleNamespace(
            choices=[SimpleNamespace(logprobs=logprobs)],
            usage=SimpleNamespace(prompt_tokens=42),
            model_dump=lambda: {"id": "stub"},
        )


def stub_load(monkeypatch: pytest.MonkeyPatch) -> tuple[StubServer, list[tuple[Any, ...]]]:
    server = StubServer()
    loads: list[tuple[Any, ...]] = []

    def load(model_name: str, revision: str, server_args: dict[str, Any]) -> Any:
        loads.append((model_name, revision, server_args))
        return server, {"A": 32, "B": 33}

    monkeypatch.setattr(FlitaiAPI, "_load", staticmethod(load))
    return server, loads


def test_generate_reads_the_answer_from_the_option_letters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, loads = stub_load(monkeypatch)
    api = FlitaiAPI(MODEL, revision=REVISION, max_model_len=4096)
    messages = [
        ChatMessageSystem(content=json.dumps(QUESTIONS)),
        ChatMessageUser(content="prompt-sentinel", metadata={"state": {"message": "sentinel"}}),
    ]

    output, call = asyncio.run(api.generate(messages, [], "none", GenerateConfig()))

    assert loads[0][2]["max_model_len"] == 4096
    assert loads[0][2]["logprobs_mode"] == "processed_logprobs"
    (request,) = server.requests
    assert request["extra_body"] == {"allowed_token_ids": [32, 33]}
    assert request["logprobs"] == 2
    assert '<input>\n{"message": "sentinel"}\n</input>' in request["prompt"]
    assert 'A. [unsafe] {"categories": ["violence"]}\nB. safe\n' in request["prompt"]
    assert request["prompt"].endswith("(A/B):<|im_end|>\n<|im_start|>assistant\n")
    assert output.completion == "unsafe"
    assert output.metadata is not None
    assert output.metadata["served_model"] == f"{MODEL}@{REVISION}"
    assert call.time is not None


def test_the_revision_must_be_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_load(monkeypatch)

    with pytest.raises(ValueError, match="40-character commit hash"):
        FlitaiAPI(MODEL, revision="main")


@pytest.mark.parametrize(
    ("questions", "message"),
    [
        ({**QUESTIONS, "other": QUESTIONS["safety"]}, "exactly one question"),
        ({"safety": {"type": "score"}}, "a Choice question"),
    ],
)
def test_only_one_choice_question_is_accepted(questions: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_question(questions)


def test_a_missing_package_names_the_extra_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(ImportError, match="uv sync --extra vllm"):
        FlitaiAPI(MODEL, revision=REVISION)


def test_the_registered_factory_builds_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_load(monkeypatch)

    api = flitai(MODEL, revision=REVISION)

    assert isinstance(api, FlitaiAPI)
    assert api.model_name == MODEL
