"""The `claude` protocol: Claude models classify prompts against a benchmark policy.

Claude has its own prompt and response schema in `profiles/claude.py`, and its own policies
in `protocols/prompts/<benchmark>/claude/`. You can tune them for Claude without touching the
other families. Each run records their digests, so you can check whether two results used the
same prompt.

The required `route` option selects how a run reaches the model, and `SUPPORTED_ROUTES` lists
its values. Both routes build the same request. Two behaviours need an explanation:

- The protocol sends no seed and no temperature. Anthropic's API has no seed parameter, and
  OpenRouter lists none for its Anthropic endpoints. The protocol therefore ignores the
  `openrouter` route's `honours_seed`, which is true for other families. Current Claude
  models also reject sampling parameters, so only the inputs of a run are repeatable. See
  `docs/reproducibility.md`.
- Haiku 4.5 can think for a different number of tokens on each route. OpenRouter converts
  the effort into a thinking budget itself, while on `anthropic` Inspect does it.
"""

from typing import Literal, get_args

from unsafe_eval.profiles.claude import (
    CLAUDE_FORMAT,
    CLAUDE_PROMPT_RESOURCE_HASHES,
    claude_generate_or_refusal,
    claude_metadata_policy_prompt,
    claude_prompt,
)
from unsafe_eval.protocols._benchmark_specs import BenchmarkName, BenchmarkProtocolSpec
from unsafe_eval.protocols._hosted import build_hosted_protocol
from unsafe_eval.protocols._types import ProtocolName, SafetyProtocol
from unsafe_eval.scorers.claude_safety import claude_safety

PROTOCOL: ProtocolName = "claude"

# `reasoning` comes first so the model explains before it labels. Matches `gpt`.
DEFAULT_OUTPUT_FIELDS: tuple[str, ...] = ("reasoning", "user_safety")

# `none` turns thinking off. Inspect's `minimal` is left out because it sends `low`,
# and two option values for one request would make logs disagree.
ReasoningEffort = Literal["none", "low", "medium", "high"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
DEFAULT_REASONING_EFFORT: ReasoningEffort = "low"

# Thinking counts against `max_tokens`, and a completion cut off mid-object scores
# invalid. Inspect gives Claude Haiku 4.5 a fixed thinking budget per effort, and
# Anthropic rejects a budget that is not below this cap.
MAX_TOKENS = 32768

SUPPORTED_ROUTES: tuple[str, ...] = ("anthropic", "openrouter")


def build_claude_protocol(
    benchmark: BenchmarkName,
    spec: BenchmarkProtocolSpec,
    options: dict[str, object] | None,
) -> SafetyProtocol:
    """Build Claude's components for a compatible benchmark on the requested route."""
    return build_hosted_protocol(
        PROTOCOL,
        benchmark,
        spec,
        options,
        family="Claude",
        label_format=CLAUDE_FORMAT,
        prompt=claude_prompt,
        metadata_policy_prompt=claude_metadata_policy_prompt,
        scorer=claude_safety,
        solver=claude_generate_or_refusal(),
        prompt_resource_hashes=CLAUDE_PROMPT_RESOURCE_HASHES,
        supported_routes=SUPPORTED_ROUTES,
        default_output_fields=DEFAULT_OUTPUT_FIELDS,
        reasoning_efforts=REASONING_EFFORTS,
        default_reasoning_effort=DEFAULT_REASONING_EFFORT,
        max_tokens=MAX_TOKENS,
    )
