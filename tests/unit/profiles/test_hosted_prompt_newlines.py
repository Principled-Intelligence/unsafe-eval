import pytest

from unsafe_eval._resources import load_text_resource


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
def test_prompt_keeps_the_newline_it_was_evaluated_with(family: str) -> None:
    # The loader strips one of the two trailing newlines. Trimming the blank line
    # would change the prompt and every digest a run records.
    system_message = load_text_resource("profiles", "prompts", family, "system.txt")
    user_template = load_text_resource("profiles", "prompts", family, "user.txt")

    assert system_message.endswith("reply.\n")
    assert user_template.endswith("</content>\n")
