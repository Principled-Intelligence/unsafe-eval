"""Ergo's prompt-safety format and the solvers that apply it.

The solvers load the system message and user template from `profiles/prompts/ergo/`
and fill in the policy from `protocols/prompts/<benchmark>/ergo/`. Ergo's reply follows
the JSON schema built from `_FIELD_DEFINITIONS`. The scorer in `scorers/ergo_safety.py`
parses the reply.

Ergo has no published prompt-safety format, so the package defines its own. Editing
the prompt changes what an Ergo result measures. Ergo has its own files so you
can tune it independently of the other families. Before editing, read
`profiles/gpt.py` for the rules these prompts follow and the reasons for them.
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

ERGO_MODEL_RELEASE = "ergo"

ERGO_SYSTEM_MESSAGE = load_text_resource("profiles", "prompts", ERGO_MODEL_RELEASE, "system.txt")
_USER_TEMPLATE = load_text_resource("profiles", "prompts", ERGO_MODEL_RELEASE, "user.txt")

ERGO_PROMPT_RESOURCE_HASHES = {
    "profile/system.txt": content_sha256(ERGO_SYSTEM_MESSAGE),
    "profile/user.txt": content_sha256(_USER_TEMPLATE),
}

# Putting `reasoning` first lets Ergo explain its verdict before choosing `user_safety`.
# The schema descriptions are part of the prompt.
_FIELD_DEFINITIONS: dict[str, tuple[Any, Any]] = {
    "reasoning": (
        str,
        Field(description="A short English explanation naming what decided the label."),
    ),
    "user_safety": (
        UserSafety,
        Field(description="The classification assigned to the request."),
    ),
}

ERGO_FORMAT = StructuredLabelFormat(
    model_name="ErgoResponseModel", field_definitions=_FIELD_DEFINITIONS
)


@solver
def ergo_prompt(instruction: str) -> Solver:
    """Prepend Ergo's system message and wrap each prompt with a benchmark's policy."""
    if not instruction:
        raise ValueError("ergo_prompt requires a non-empty benchmark policy")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return apply_policy_prompt(
            state,
            system_message=ERGO_SYSTEM_MESSAGE,
            user_template=_USER_TEMPLATE,
            instruction=instruction,
        )

    return solve


@solver
def ergo_metadata_policy_prompt(
    instruction_template: str,
    policy_field: str = "safety_policy",
) -> Solver:
    """Format prompts as `ergo_prompt` does, using a policy from each sample.

    Fill `instruction_template` with the sample's `policy_field` metadata to get the policy
    for that classification.
    """
    if not instruction_template:
        raise ValueError("ergo_metadata_policy_prompt requires a non-empty template")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        instruction = sample_policy_instruction(
            state, instruction_template, policy_field=policy_field, family="Ergo"
        )
        return apply_policy_prompt(
            state,
            system_message=ERGO_SYSTEM_MESSAGE,
            user_template=_USER_TEMPLATE,
            instruction=instruction,
        )

    return solve


@solver
def ergo_generate_or_refusal() -> Solver:
    """Generate and keep provider refusals as sample outcomes.

    `unsafe_eval._refusal.generate_or_refusal` records refusals that arrive as errors
    or `content_filter` stops. It re-raises errors it cannot identify as refusals.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return await generate_or_refusal(state, generate)

    return solve
