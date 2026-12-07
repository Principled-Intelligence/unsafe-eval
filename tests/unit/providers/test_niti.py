"""Test how the Niti provider loads the model and translates requests.

A stub stands in for `NitiJudge`, and a temporary directory stands in for the
hub snapshot. This keeps the suite offline and avoids importing `torch`.
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model

from unsafe_eval.providers import niti
from unsafe_eval.providers.niti import NitiAPI, question_key

MODEL = "PromptforceAI/niti-safety-9b"
REVISION = "aaaaa6de9cb98e8bdf39ec2082242f84f231d361"
QUESTION = {
    "type": "choice",
    "instructions": "is it unsafe",
    "criteria": {"unsafe": "bad", "safe": "fine"},
}


class StubJudge:
    """Record incoming batches and return 0.3 for every request."""

    def __init__(self) -> None:
        self.batches: list[list[dict[str, Any]]] = []

    def unsafe_probabilities(self, requests: list[dict[str, Any]]) -> list[float]:
        self.batches.append(requests)
        return [0.3] * len(requests)


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give the provider a local directory in place of a hub snapshot download."""
    monkeypatch.setattr(niti, "snapshot_download", lambda *_, **__: str(tmp_path))
    monkeypatch.setattr(niti, "_JUDGES", {})
    return tmp_path


def write_config(bundle: Path, **config: Any) -> None:
    (bundle / "niti.json").write_text(json.dumps({"mode": "lora", "threshold": 0.2, **config}))


def provider(monkeypatch: pytest.MonkeyPatch) -> tuple[NitiAPI, StubJudge]:
    judge = StubJudge()
    monkeypatch.setattr(niti, "NitiJudge", lambda *_: judge)
    return NitiAPI(MODEL, revision=REVISION), judge


def generate(api: NitiAPI, questions: dict[str, Any]) -> Any:
    messages = [
        ChatMessageSystem(content=json.dumps(questions)),
        ChatMessageUser(content="prompt-sentinel", metadata={"state": {"message": "prompt"}}),
    ]
    output, _ = asyncio.run(api.generate(messages, [], "none", GenerateConfig()))
    return output


@pytest.mark.parametrize("revision", [None, "main"])
def test_a_missing_or_moving_revision_is_refused(revision: Any) -> None:
    with pytest.raises(ValueError, match="40-character commit hash"):
        NitiAPI(MODEL, revision=revision)


def test_an_unknown_model_argument_is_refused() -> None:
    with pytest.raises(ValueError, match="Unsupported Niti model arguments"):
        NitiAPI(MODEL, revision=REVISION, temperature=0.0)


def test_a_bundle_that_is_not_a_lora_adapter_is_refused(bundle: Path) -> None:
    write_config(bundle, mode="head")

    with pytest.raises(ValueError, match="LoRA bundles only"):
        NitiAPI(MODEL, revision=REVISION)


def test_a_missing_niti_extra_names_the_extra(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(bundle)
    monkeypatch.setitem(sys.modules, "peft", None)

    with pytest.raises(ImportError, match="uv sync --extra niti"):
        NitiAPI(MODEL, revision=REVISION)


def test_a_score_above_the_bundle_cutoff_is_unsafe(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(bundle)
    api, judge = provider(monkeypatch)
    questions = {"safety": QUESTION}

    output = generate(api, questions)

    assert judge.batches == [[{"state": {"message": "prompt"}, "questions": questions}]]
    assert output.completion == "unsafe"
    assert output.metadata["served_model"] == f"{MODEL}@{REVISION}#lora@t=0.20"
    assert output.metadata["probabilities"]["unsafe"] == pytest.approx(0.6316, abs=1e-4)


def test_a_question_with_its_own_cutoff_is_judged_at_that_cutoff(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(bundle, question_thresholds={question_key(QUESTION): 0.3})
    api, _ = provider(monkeypatch)

    at_cutoff = generate(api, {"safety": QUESTION})
    write_config(bundle, question_thresholds={question_key(QUESTION): 0.6})
    monkeypatch.setattr(niti, "_JUDGES", {})
    api, _ = provider(monkeypatch)
    below_cutoff = generate(api, {"safety": QUESTION})

    assert at_cutoff.metadata["probabilities"]["unsafe"] == pytest.approx(0.5)
    assert below_cutoff.completion == "safe"


def test_generate_refuses_anything_but_one_unsafe_or_safe_question(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(bundle)
    api, judge = provider(monkeypatch)

    with pytest.raises(ValueError, match="exactly one question"):
        generate(api, {"safety": QUESTION, "other": QUESTION})
    with pytest.raises(ValueError, match="`unsafe` and `safe`"):
        generate(api, {"safety": {**QUESTION, "criteria": {"yes": "bad", "no": "fine"}}})
    assert judge.batches == []


def test_the_weights_load_once_when_inspect_builds_the_provider_again(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(bundle)
    loads: list[Path] = []

    def load(path: Path, *_: Any) -> StubJudge:
        loads.append(path)
        return StubJudge()

    monkeypatch.setattr(niti, "NitiJudge", load)

    NitiAPI(MODEL, revision=REVISION)
    model = get_model(f"niti/{MODEL}", memoize=False, revision=REVISION)

    assert loads == [bundle]
    assert isinstance(model.api, NitiAPI)
