"""Classify prompts against benchmark policies with Amazon Ergo.

The `ergo` protocol keeps its prompt, response schema and benchmark policies in
`profiles/ergo.py` and `protocols/prompts/<benchmark>/ergo/`, apart from the `gpt`
protocol's, so each can be tuned on its own. Compare the digests recorded in each run to
see whether Ergo and GPT used the same prompt.

Amazon documents no default reasoning effort for Ergo, and the weights only let
you turn thinking on or off. The protocol leaves the effort to the serving API,
rejects the `reasoning_effort` option and records the effort as `null`.

Amazon Bedrock serves Ergo behind OpenRouter and takes no seed, so the protocol
ignores the `openrouter` route's `honours_seed` flag and sends none. Only the run
inputs are repeatable. See `docs/reproducibility.md`.
"""

from unsafe_eval.profiles.ergo import (
    ERGO_FORMAT,
    ERGO_PROMPT_RESOURCE_HASHES,
    ergo_generate_or_refusal,
    ergo_metadata_policy_prompt,
    ergo_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.ergo_safety import ergo_safety

PROTOCOL: ProtocolName = "ergo"

# Follow `gpt` by asking for the reasoning before the label.
DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking counts against `max_tokens`, and this cap ends a completion that never closes
# its JSON object. Keep it above the longest normal answer and below the provider's limit.
MAX_TOKENS = 8192

SUPPORTED_ROUTES: tuple[str, ...] = ("openrouter",)


def build_ergo_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Ergo's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Ergo",
        label_format=ERGO_FORMAT,
        prompt=ergo_prompt,
        metadata_policy_prompt=ergo_metadata_policy_prompt,
        scorer=ergo_safety,
        solver=ergo_generate_or_refusal(),
        prompt_resource_hashes=ERGO_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=(),
        default_reasoning_effort=None,
        max_tokens=MAX_TOKENS,
    )
