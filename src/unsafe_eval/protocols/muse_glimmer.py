"""Classify prompts against benchmark policies with Meta's Muse Glimmer.

`profiles/muse_glimmer.py` defines the prompt and response schema. The benchmark policies
are in `protocols/prompts/<benchmark>/muse-glimmer/`. Muse Glimmer has its own files, so
you can tune them independently of the other families. Each run records the digest of each
resource.

`reasoning_effort` takes only `xhigh`, Muse Glimmer 1.5's documented default. The model
also lists `low`, `medium` and `high`.
"""

from typing import Literal, get_args

from unsafe_eval.profiles.muse_glimmer import (
    MUSE_GLIMMER_FORMAT,
    MUSE_GLIMMER_PROMPT_RESOURCE_HASHES,
    muse_glimmer_generate_or_refusal,
    muse_glimmer_metadata_policy_prompt,
    muse_glimmer_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.muse_glimmer_safety import muse_glimmer_safety

PROTOCOL: ProtocolName = "muse-glimmer"

DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking at `xhigh` runs past 8,192 tokens on some prompts, and thinking counts against
# `max_tokens`. The server's context must hold this many tokens on top of the prompt.
MAX_TOKENS = 32768

ReasoningEffort = Literal["xhigh"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
DEFAULT_REASONING_EFFORT: ReasoningEffort = "xhigh"

SUPPORTED_ROUTES: tuple[str, ...] = ("basalt",)


def build_muse_glimmer_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Muse Glimmer's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Muse",
        label_format=MUSE_GLIMMER_FORMAT,
        prompt=muse_glimmer_prompt,
        metadata_policy_prompt=muse_glimmer_metadata_policy_prompt,
        scorer=muse_glimmer_safety,
        solver=muse_glimmer_generate_or_refusal(),
        prompt_resource_hashes=MUSE_GLIMMER_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=REASONING_EFFORTS,
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        max_tokens=MAX_TOKENS,
    )
