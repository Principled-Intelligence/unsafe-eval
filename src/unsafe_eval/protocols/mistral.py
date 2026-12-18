"""Classify prompts against benchmark policies with Mistral Large 4 and Mistral 5.

`profiles/mistral.py` defines the prompt and response schema. The benchmark policies
are in `protocols/prompts/<benchmark>/mistral/`. Mistral has its own files, so you can
tune them independently of the other families. Each run records the digest of each
resource.

The protocol takes only `reasoning_effort: high` (the default), the one level every model
in the configurations lists: Mistral Large 4 lists `none` and `high`, and Mistral 5 always
thinks and lists `low`, `high` and `max`. Mistral's API takes a seed, so on routes that
honour one the protocol pins `seed=0`. See `docs/reproducibility.md`.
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

# Thinking counts against `max_tokens`. The JSON schema lets a completion run on in
# whitespace after a key, which only this cap ends, so it sits above the longest
# high-effort thinking rather than at the provider's limit.
MAX_TOKENS = 32768

ReasoningEffort = Literal["high"]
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
