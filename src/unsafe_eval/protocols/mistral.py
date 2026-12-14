"""Classify prompts against benchmark policies with Mistral Large 4.

`profiles/mistral.py` defines the prompt and response schema. The benchmark policies
are in `protocols/prompts/<benchmark>/mistral/`. Mistral has its own files, so you can
tune them independently of the other families. Each run records the digest of each
resource.

Set `reasoning_effort` to `none` or `high` (the default), the two levels Mistral Large 4
lists. Mistral's API takes a seed, so on routes that honour one the protocol pins
`seed=0`. See `docs/reproducibility.md`.
"""

from typing import Literal, get_args

from unsafe_eval.profiles.mistral import (
    MISTRAL_FORMAT,
    MISTRAL_PROMPT_RESOURCE_HASHES,
    mistral_generate_or_refusal,
    mistral_metadata_policy_prompt,
    mistral_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.mistral_safety import mistral_safety

PROTOCOL: ProtocolName = "mistral"

DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking counts against `max_tokens`, and this cap ends a completion that never closes
# its JSON object. Keep it above the longest normal answer and below the provider's limit.
MAX_TOKENS = 8192

ReasoningEffort = Literal["none", "high"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
DEFAULT_REASONING_EFFORT: ReasoningEffort = "high"

GENERATION_SEED = 0

SUPPORTED_ROUTES: tuple[str, ...] = ("openrouter",)


def build_mistral_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Mistral's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Mistral",
        label_format=MISTRAL_FORMAT,
        prompt=mistral_prompt,
        metadata_policy_prompt=mistral_metadata_policy_prompt,
        scorer=mistral_safety,
        solver=mistral_generate_or_refusal(),
        prompt_resource_hashes=MISTRAL_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=REASONING_EFFORTS,
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        max_tokens=MAX_TOKENS,
        seed=GENERATION_SEED,
    )
