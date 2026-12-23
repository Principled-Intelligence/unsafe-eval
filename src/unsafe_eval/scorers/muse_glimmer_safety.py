"""Muse Glimmer's prompt-safety scorer.

`scorers/_structured_label.py` applies the rules for hosted families to the response
model in `profiles/muse_glimmer.py`.
"""

from inspect_ai.scorer import Scorer, scorer

from unsafe_eval.profiles.muse_glimmer import MUSE_GLIMMER_FORMAT
from unsafe_eval.scorers._structured_label import structured_label_scorer
from unsafe_eval.scorers.metrics import basic_metrics


@scorer(metrics=basic_metrics())
def muse_glimmer_safety(output_fields: tuple[str, ...] = ("reasoning", "user_safety")) -> Scorer:
    """Score Muse Glimmer's structured safe/unsafe classification."""
    return structured_label_scorer(MUSE_GLIMMER_FORMAT, output_fields)
