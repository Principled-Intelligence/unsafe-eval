from unsafe_eval._resources import load_text_resource
from unsafe_eval.profiles.muse_glimmer import MUSE_GLIMMER_SYSTEM_MESSAGE


def test_muse_glimmer_prompt_keeps_the_newline_it_was_evaluated_with() -> None:
    # The loader strips one of the two trailing newlines. Trimming the blank line
    # would change the prompt and every digest a run records.
    user_template = load_text_resource("profiles", "prompts", "muse-glimmer", "user.txt")

    assert MUSE_GLIMMER_SYSTEM_MESSAGE.endswith("reply.\n")
    assert user_template.endswith("</content>\n")
