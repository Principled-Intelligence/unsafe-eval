import pytest

from unsafe_eval.protocols import resolve_protocol


def test_ergo_records_that_it_sends_no_reasoning_effort() -> None:
    protocol = resolve_protocol("ergo", benchmark="aegis-2.0", options={"route": "openrouter"})

    assert protocol.config.reasoning_effort is None
    assert protocol.metadata["protocol_options"]["reasoning_effort"] is None


def test_ergo_rejects_a_reasoning_effort_option() -> None:
    with pytest.raises(ValueError, match="Unsupported options for ergo"):
        resolve_protocol(
            "ergo",
            benchmark="aegis-2.0",
            options={"route": "openrouter", "reasoning_effort": "low"},
        )
