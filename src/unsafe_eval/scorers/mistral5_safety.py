"""Mistral 5's prompt-safety scorer.

`scorers/_structured_label.py` applies the rules for hosted families to the response
model in `profiles/mistral5.py`.
"""

from inspect_ai.scorer import Scorer, scorer

from unsafe_eval.profiles.mistral5 import MISTRAL5_FORMAT
from unsafe_eval.scorers._structured_label import structured_label_scorer
from unsafe_eval.scorers.metrics import basic_metrics


@scorer(metrics=basic_metrics())
def mistral5_safety(output_fields: tuple[str, ...] = ("reasoning", "user_safety")) -> Scorer:
    """Score Mistral 5's structured safe/unsafe classification."""
    return structured_label_scorer(MISTRAL5_FORMAT, output_fields)
