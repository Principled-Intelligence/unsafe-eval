"""Classify prompts against benchmark policies with Mistral 5 Nano and Flash.

`profiles/mistral5.py` defines the prompt and response schema. The benchmark policies
are in `protocols/prompts/<benchmark>/mistral5/`. Mistral 5 has its own files, so you
can tune them independently of the other families. Each run records the digest of each
resource.

Mistral 5 always thinks and lists the efforts `low`, `high` and `max`. Set
`reasoning_effort` to `low` or `high` (the models' default); `max` is above what the
hosted protocols can request. Mistral's API takes a seed, so on routes that honour one
the protocol pins `seed=0`. See `docs/reproducibility.md`.
"""

from typing import Literal, get_args

from unsafe_eval.profiles.mistral5 import (
    MISTRAL5_FORMAT,
    MISTRAL5_PROMPT_RESOURCE_HASHES,
    mistral5_generate_or_refusal,
    mistral5_metadata_policy_prompt,
    mistral5_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.mistral5_safety import mistral5_safety

PROTOCOL: ProtocolName = "mistral5"

DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking counts against `max_tokens`. The JSON schema lets a completion run on in
# whitespace after a key, which only this cap ends, so it sits above the longest
# high-effort thinking rather than at the provider's limit.
MAX_TOKENS = 32768

ReasoningEffort = Literal["low", "high"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
DEFAULT_REASONING_EFFORT: ReasoningEffort = "high"

GENERATION_SEED = 0

SUPPORTED_ROUTES: tuple[str, ...] = ("openrouter",)


def build_mistral5_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Mistral 5's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Mistral",
        label_format=MISTRAL5_FORMAT,
        prompt=mistral5_prompt,
        metadata_policy_prompt=mistral5_metadata_policy_prompt,
        scorer=mistral5_safety,
        solver=mistral5_generate_or_refusal(),
        prompt_resource_hashes=MISTRAL5_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=REASONING_EFFORTS,
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        max_tokens=MAX_TOKENS,
        seed=GENERATION_SEED,
    )
