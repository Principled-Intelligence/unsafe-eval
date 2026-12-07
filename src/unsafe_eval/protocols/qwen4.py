"""Classify prompts against benchmark policies with Qwen4.

`profiles/qwen4.py` defines the prompt and response schema. The benchmark policies
in `protocols/prompts/<benchmark>/qwen4/` use the `gpt` policies as a baseline, so
you can tune them for Qwen4 independently. Each run records the digest of each resource.

Set `reasoning_effort` to `none`, `low` (the default) or `high`. Qwen4 also lists
`xhigh`, which the hosted protocols cannot request. On routes that take a seed, the
protocol pins `seed=0` for repeatability on the same route and build. See
`docs/reproducibility.md`.
"""

from typing import Literal, get_args

from unsafe_eval.profiles.qwen4 import (
    QWEN4_FORMAT,
    QWEN4_PROMPT_RESOURCE_HASHES,
    qwen4_generate_or_refusal,
    qwen4_metadata_policy_prompt,
    qwen4_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.qwen4_safety import qwen4_safety

PROTOCOL: ProtocolName = "qwen4"

# Follow `gpt` by asking for the reasoning before the label.
DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking counts against `max_tokens`, and this cap ends a completion that never closes
# its JSON object. Keep it above the longest normal answer and below the provider's limit.
MAX_TOKENS = 8192

ReasoningEffort = Literal["none", "low", "high"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
DEFAULT_REASONING_EFFORT: ReasoningEffort = "low"

GENERATION_SEED = 0

SUPPORTED_ROUTES: tuple[str, ...] = ("openrouter",)


def build_qwen4_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Qwen4's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Qwen4",
        label_format=QWEN4_FORMAT,
        prompt=qwen4_prompt,
        metadata_policy_prompt=qwen4_metadata_policy_prompt,
        scorer=qwen4_safety,
        solver=qwen4_generate_or_refusal(),
        prompt_resource_hashes=QWEN4_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=REASONING_EFFORTS,
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        max_tokens=MAX_TOKENS,
        seed=GENERATION_SEED,
    )
