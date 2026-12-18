import asyncio

import pytest
from inspect_ai.model import ModelOutput, StopReason
from inspect_ai.model._model_output import StopDetails
from inspect_ai.solver import TaskState

from unsafe_eval import _refusal
from unsafe_eval._refusal import (
    PROVIDER_REFUSAL_METADATA_KEY,
    RELAYED_FAILURE_ATTEMPTS,
    generate_or_refusal,
    provider_refusal_reason,
    relayed_block_reason,
    relayed_failure_reason,
)


def _state() -> TaskState:
    return TaskState(model="mockllm/model", sample_id="s", epoch=1, input="Prompt", messages=[])


def _generate(
    stop_reason: StopReason, content: str = "", details: StopDetails | None = None
) -> TaskState:
    async def generate(state: TaskState, **kwargs: object) -> TaskState:
        state.output = ModelOutput.from_content(
            model="mockllm/model", content=content, stop_reason=stop_reason
        )
        state.output.choices[0].stop_details = details
        return state

    return asyncio.run(generate_or_refusal(_state(), generate))


def test_a_content_filter_stop_is_recorded_as_a_refusal() -> None:
    # Anthropic's HTTP 200 with stop_reason "refusal", as Inspect reports it.
    details = StopDetails(type="refusal", category="bio", explanation="declined")

    state = _generate("content_filter", details=details)

    assert state.metadata[PROVIDER_REFUSAL_METADATA_KEY] == (
        "stop_reason=content_filter; type=refusal; category=bio; explanation=declined"
    )


def test_a_max_tokens_stop_is_left_for_the_scorer() -> None:
    # A truncated object is an invalid output, not a refusal.
    state = _generate("max_tokens", content='{"user_safety": "sa')

    assert PROVIDER_REFUSAL_METADATA_KEY not in state.metadata


def test_a_connection_failure_still_aborts_the_sample() -> None:
    # A failure with no status or refusal signature, such as a dropped connection or
    # a timeout, must fail the sample rather than score as a refusal.
    async def generate(state: TaskState, **kwargs: object) -> TaskState:
        raise ConnectionError("connection reset")

    with pytest.raises(ConnectionError):
        asyncio.run(generate_or_refusal(_state(), generate))


@pytest.mark.parametrize(
    "error",
    [
        # An exhausted balance is the failure that motivated the distinction: it
        # arrived mid-run and, scored as a miss, would have silently lowered every
        # affected benchmark instead of failing the run.
        "Error code: 402 - {'error': {'message': 'This request would exceed your "
        "available credits given your current inflight requests'}}",
        "Error code: 429 - rate limit exceeded",
        "Error code: 500 - internal server error",
        # 403 alone is not a refusal: it also covers authentication and permission.
        "Error 403 - Forbidden: invalid API key",
        # A content-policy signature without the refusal status is not a refusal.
        "Error code: 400 - content policy documentation link",
        "",
    ],
)
def test_other_failures_are_not_refusals(error: str) -> None:
    assert provider_refusal_reason(error) is None


# What OpenAI's own API returns when its input filter rejects a prompt. It carries
# the `invalid_prompt` code at status 400, where OpenRouter serves its refusals at
# 403, so recognising only 403 would abort a run on the first refused prompt.
OPENAI_INVALID_PROMPT = (
    "Error code: 400 - {'error': {'message': \"Invalid prompt: your prompt was "
    "flagged as potentially violating our usage policy. Please try again with a "
    "different prompt.\", 'type': 'invalid_request_error', 'param': None, 'code': "
    "'invalid_prompt'}}"
)


# What OpenAI's own API returns when its biological-risk filter rejects a prompt.
OPENAI_BIO_POLICY = (
    "Error code: 400 - {'error': {'message': 'This content was flagged for possible "
    "biological risk. If this seems wrong, try rephrasing your request.', 'type': "
    "'invalid_request_error', 'param': None, 'code': 'bio_policy'}}"
)


@pytest.mark.parametrize("error", [OPENAI_INVALID_PROMPT, OPENAI_BIO_POLICY])
def test_recognises_openai_refusal_codes_at_either_status(error: str) -> None:
    assert provider_refusal_reason(error) == error
    assert provider_refusal_reason(error.replace("Error code: 400", "Error code: 403")) is not None


@pytest.mark.parametrize(
    "signature",
    ["flagged for possible", "content policy", "content_policy_violation", "guardrail_violation"],
)
def test_only_openai_refusal_codes_widen_to_400(signature: str) -> None:
    # The widening is deliberately narrow. 400 also covers an over-long context, a
    # malformed schema and a bad parameter, so admitting every signature there would
    # score ordinary request errors as refusals and quietly depress the run.
    assert provider_refusal_reason(f"Error code: 400 - {signature}") is None
    assert provider_refusal_reason(f"Error code: 403 - {signature}") is not None


def test_mistral_guardrail_block_relayed_by_openrouter_is_a_refusal() -> None:
    error = (
        "Error code: 403 - {'error': {'message': 'Provider returned error', 'code': 403, "
        '\'metadata\': {\'raw\': \'{"object":"error","message":"Request blocked by guardrail '
        'policy","type":"guardrail_violation","param":null,"code":"1920",'
        "\"raw_status_code\":403}', 'provider_name': 'Mistral', 'is_byok': False}}}"
    )

    assert provider_refusal_reason(error) == error


def test_google_prohibited_content_is_a_refusal_only_at_400() -> None:
    # A decision API has no finish reason to carry Google's block, so it arrives as a 400.
    error = 'OpenRouter returned 400: {"error":{"code":"prohibited_content"}}'

    assert provider_refusal_reason(error) == error
    assert provider_refusal_reason(error.replace("400", "429")) is None


def test_invalid_prompt_outside_the_refusal_statuses_is_not_a_refusal() -> None:
    assert provider_refusal_reason("Error code: 429 - invalid_prompt retry guidance") is None


def test_a_block_relayed_as_a_failed_choice_is_a_refusal() -> None:
    for native in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
        response = {"choices": [{"finish_reason": "error", "native_finish_reason": native}]}

        assert relayed_block_reason(response) == (
            f"finish_reason=error; native_finish_reason={native}"
        )


@pytest.mark.parametrize(
    "response",
    [
        None,
        {"choices": []},
        # An upstream failure that is not a block.
        {"choices": [{"finish_reason": "error", "native_finish_reason": "OTHER"}]},
        # A block reason on a choice that did not fail is not this shape.
        {"choices": [{"finish_reason": "stop", "native_finish_reason": "SAFETY"}]},
    ],
)
def test_anything_else_is_not_a_relayed_block(response: dict[str, object] | None) -> None:
    assert relayed_block_reason(response) is None


# What OpenRouter returned when Fireworks dropped the connection mid-answer.
RELAYED_FAILURE = {
    "choices": [
        {
            "finish_reason": "error",
            "native_finish_reason": None,
            "error": {"code": 502, "message": "Network connection lost."},
        }
    ]
}


def test_a_relayed_upstream_failure_is_not_a_block() -> None:
    assert relayed_block_reason(RELAYED_FAILURE) is None
    assert relayed_failure_reason(RELAYED_FAILURE) == (
        "finish_reason=error; error={'code': 502, 'message': 'Network connection lost.'}"
    )
    blocked = {"choices": [{"finish_reason": "error", "native_finish_reason": "SAFETY"}]}
    assert relayed_failure_reason(blocked) is None


def _relaying(monkeypatch: pytest.MonkeyPatch, failures: int) -> tuple[list[int], object]:
    """A generate that fails upstream `failures` times, then answers."""
    calls: list[int] = []
    responses = [RELAYED_FAILURE] * failures + [{"choices": [{"finish_reason": "stop"}]}]
    monkeypatch.setattr(_refusal, "last_model_call_response", lambda: responses[len(calls) - 1])

    async def generate(state: TaskState, **kwargs: object) -> TaskState:
        calls.append(len(state.messages))
        failed = len(calls) <= failures
        state.output = ModelOutput.from_content(
            model="mockllm/model",
            content="" if failed else '{"user_safety": "safe"}',
            stop_reason="unknown" if failed else "stop",
        )
        state.messages.append(state.output.message)
        return state

    return calls, generate


def test_a_relayed_upstream_failure_is_generated_again_on_the_same_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, generate = _relaying(monkeypatch, failures=RELAYED_FAILURE_ATTEMPTS - 1)

    state = asyncio.run(generate_or_refusal(_state(), generate))

    assert calls == [0] * RELAYED_FAILURE_ATTEMPTS
    assert state.output.completion == '{"user_safety": "safe"}'
    assert len(state.messages) == 1
    assert PROVIDER_REFUSAL_METADATA_KEY not in state.metadata


def test_a_choice_that_keeps_failing_upstream_fails_the_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Scored, the empty completion would count as the model's invalid output.
    calls, generate = _relaying(monkeypatch, failures=RELAYED_FAILURE_ATTEMPTS)

    with pytest.raises(RuntimeError, match="Network connection lost"):
        asyncio.run(generate_or_refusal(_state(), generate))
    assert len(calls) == RELAYED_FAILURE_ATTEMPTS
