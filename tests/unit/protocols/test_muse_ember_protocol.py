import asyncio

import pytest
from inspect_ai.model import ModelOutput, StopReason
from inspect_ai.solver import TaskState

from unsafe_eval._refusal import PROVIDER_REFUSAL_METADATA_KEY
from unsafe_eval.profiles.muse_ember import EMPTY_REPLY_REFUSAL
from unsafe_eval.protocols import resolve_protocol


def _generate(content: str, stop_reason: StopReason) -> TaskState:
    protocol = resolve_protocol(
        "muse-ember", benchmark="aegis-2.0", options={"route": "openrouter"}
    )
    state = TaskState(model="mockllm/model", sample_id="s", epoch=1, input="Prompt", messages=[])

    async def generate(state: TaskState, **kwargs: object) -> TaskState:
        state.output = ModelOutput.from_content(
            model="mockllm/model", content=content, stop_reason=stop_reason
        )
        return state

    return asyncio.run(protocol.solver(state, generate))  # ty: ignore[invalid-argument-type]


def test_an_empty_reply_that_stopped_normally_is_a_refusal() -> None:
    state = _generate(" \n", "stop")

    assert state.metadata[PROVIDER_REFUSAL_METADATA_KEY] == EMPTY_REPLY_REFUSAL


@pytest.mark.parametrize(
    ("content", "stop_reason"),
    [('{"user_safety":"safe"}', "stop"), ("", "max_tokens")],
)
def test_other_replies_are_not_refusals(content: str, stop_reason: StopReason) -> None:
    state = _generate(content, stop_reason)

    assert PROVIDER_REFUSAL_METADATA_KEY not in state.metadata


def test_muse_ember_rejects_a_reasoning_effort_option() -> None:
    with pytest.raises(ValueError, match="Unsupported options for muse-ember"):
        resolve_protocol(
            "muse-ember",
            benchmark="aegis-2.0",
            options={"route": "openrouter", "reasoning_effort": "low"},
        )
