"""Classify prompts against benchmark policies with Meta's Muse Ember.

`profiles/muse_ember.py` defines the prompt and response schema. The benchmark policies
are in `protocols/prompts/<benchmark>/muse-ember/`. Muse Ember has its own files, so you
can tune them independently of the other families. Each run records the digest of each
resource.

Muse Ember's documented default reasoning effort is `max`, above what the hosted
protocols can request. The protocol sends no effort, so the model applies `max`; it
rejects the `reasoning_effort` option and records the effort as `null`. The serving
APIs take no seed, so the protocol sends none.
"""

from unsafe_eval.profiles.muse_ember import (
    MUSE_EMBER_FORMAT,
    MUSE_EMBER_PROMPT_RESOURCE_HASHES,
    muse_ember_generate_or_refusal,
    muse_ember_metadata_policy_prompt,
    muse_ember_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.muse_ember_safety import muse_ember_safety

PROTOCOL: ProtocolName = "muse-ember"

DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# Thinking at `max` effort runs past 8,192 tokens on some prompts, and thinking counts
# against `max_tokens`.
MAX_TOKENS = 32768

SUPPORTED_ROUTES: tuple[str, ...] = ("openrouter",)


def build_muse_ember_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Muse Ember's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Muse",
        label_format=MUSE_EMBER_FORMAT,
        prompt=muse_ember_prompt,
        metadata_policy_prompt=muse_ember_metadata_policy_prompt,
        scorer=muse_ember_safety,
        solver=muse_ember_generate_or_refusal(),
        prompt_resource_hashes=MUSE_EMBER_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=(),
        default_reasoning_effort=None,
        max_tokens=MAX_TOKENS,
    )
