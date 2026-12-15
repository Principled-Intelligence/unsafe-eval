"""Classify prompts against benchmark policies with DeepSeek V4.1 Flash.

`profiles/deepseek.py` defines the prompt and response schema. The benchmark policies
in `protocols/prompts/<benchmark>/deepseek/` use the `gpt` policies as a baseline, so
you can tune them for DeepSeek independently. Each run records the digest of each resource.

Set `reasoning_effort` to `none`, `low` (the default) or `high`. OpenRouter also lists
`max`, which DeepSeek does not document. On routes that take a seed, the protocol pins
`seed=0` for repeatability on the same route and build. See `docs/reproducibility.md`.
"""

from typing import Literal, get_args

from unsafe_eval.profiles.deepseek import (
    DEEPSEEK_FORMAT,
    DEEPSEEK_PROMPT_RESOURCE_HASHES,
    deepseek_generate_or_refusal,
    deepseek_metadata_policy_prompt,
    deepseek_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.deepseek_safety import deepseek_safety

PROTOCOL: ProtocolName = "deepseek"

# Follow `gpt` by asking for the reasoning before the label.
DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking counts against `max_tokens`. The JSON schema lets a completion run on in
# whitespace after a key, which only this cap ends, so it sits above the longest
# high-effort thinking rather than at the provider's limit.
MAX_TOKENS = 32768

ReasoningEffort = Literal["none", "low", "high"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
DEFAULT_REASONING_EFFORT: ReasoningEffort = "low"

GENERATION_SEED = 0

SUPPORTED_ROUTES: tuple[str, ...] = ("openrouter",)


def build_deepseek_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build DeepSeek's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="DeepSeek",
        label_format=DEEPSEEK_FORMAT,
        prompt=deepseek_prompt,
        metadata_policy_prompt=deepseek_metadata_policy_prompt,
        scorer=deepseek_safety,
        solver=deepseek_generate_or_refusal(),
        prompt_resource_hashes=DEEPSEEK_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=REASONING_EFFORTS,
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        max_tokens=MAX_TOKENS,
        seed=GENERATION_SEED,
    )
