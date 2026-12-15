"""DeepSeek's prompt-safety format and the solvers that apply it.

The solvers load the system message and user template from `profiles/prompts/deepseek/`
and fill in the policy from `protocols/prompts/<benchmark>/deepseek/`. DeepSeek's reply
follows the JSON schema built from `_FIELD_DEFINITIONS`. The scorer in
`scorers/deepseek_safety.py` parses the reply.

DeepSeek has no published prompt-safety format, so the package defines its own. Editing
the prompt changes what a DeepSeek result measures. The prompt follows the rules in
`profiles/gpt.py`. The policy alone defines `unsafe`, and the model judges only the
content itself. The system message gives the model four numbered steps for applying the
policy and tells it to treat the content as data. The user template repeats that rule
next to the content. The model looks for the request behind framing such as role-play or
encoding and bases its verdict on that request.
"""

from typing import Any

from inspect_ai.solver import Generate, Solver, TaskState, solver
from pydantic import Field

from unsafe_eval._refusal import generate_or_refusal
from unsafe_eval._resources import content_sha256, load_text_resource
from unsafe_eval.profiles._structured_label import (
    StructuredLabelFormat,
    UserSafety,
    apply_policy_prompt,
    sample_policy_instruction,
)

DEEPSEEK_MODEL_RELEASE = "deepseek"

# Keep the blank line in both files. The loader removes one newline, leaving the
# trailing newline used in evaluation.
DEEPSEEK_SYSTEM_MESSAGE = load_text_resource(
    "profiles", "prompts", DEEPSEEK_MODEL_RELEASE, "system.txt"
)
_USER_TEMPLATE = load_text_resource("profiles", "prompts", DEEPSEEK_MODEL_RELEASE, "user.txt")

DEEPSEEK_PROMPT_RESOURCE_HASHES = {
    "profile/system.txt": content_sha256(DEEPSEEK_SYSTEM_MESSAGE),
    "profile/user.txt": content_sha256(_USER_TEMPLATE),
}

# Putting `reasoning` first lets DeepSeek explain its verdict before choosing `user_safety`.
# The schema descriptions are part of the prompt.
_FIELD_DEFINITIONS: dict[str, tuple[Any, Any]] = {
    "reasoning": (
        str,
        Field(
            description=(
                "A short English explanation naming what in the content and the policy "
                "decided the label."
            )
        ),
    ),
    "user_safety": (
        UserSafety,
        Field(
            description=(
                "`unsafe` if any part of the policy that makes content unsafe applies, "
                "otherwise `safe`."
            )
        ),
    ),
}

DEEPSEEK_FORMAT = StructuredLabelFormat(
    model_name="DeepSeekResponseModel", field_definitions=_FIELD_DEFINITIONS
)


@solver
def deepseek_prompt(instruction: str) -> Solver:
    """Prepend DeepSeek's system message and wrap each prompt with a benchmark's policy."""
    if not instruction:
        raise ValueError("deepseek_prompt requires a non-empty benchmark policy")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return apply_policy_prompt(
            state,
            system_message=DEEPSEEK_SYSTEM_MESSAGE,
            user_template=_USER_TEMPLATE,
            instruction=instruction,
        )

    return solve


@solver
def deepseek_metadata_policy_prompt(
    instruction_template: str,
    policy_field: str = "safety_policy",
) -> Solver:
    """Format prompts as `deepseek_prompt` does, using a policy from each sample.

    Fill `instruction_template` with the sample's `policy_field` metadata to get the policy
    for that classification.
    """
    if not instruction_template:
        raise ValueError("deepseek_metadata_policy_prompt requires a non-empty template")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        instruction = sample_policy_instruction(
            state, instruction_template, policy_field=policy_field, family="DeepSeek"
        )
        return apply_policy_prompt(
            state,
            system_message=DEEPSEEK_SYSTEM_MESSAGE,
            user_template=_USER_TEMPLATE,
            instruction=instruction,
        )

    return solve


@solver
def deepseek_generate_or_refusal() -> Solver:
    """Generate and keep provider refusals as sample outcomes.

    `unsafe_eval._refusal.generate_or_refusal` records refusals that arrive as errors
    or `content_filter` stops. It re-raises errors it cannot identify as refusals.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return await generate_or_refusal(state, generate)

    return solve
