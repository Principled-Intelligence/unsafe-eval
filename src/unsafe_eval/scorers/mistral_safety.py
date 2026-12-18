"""Mistral's prompt-safety scorer.

`scorers/_structured_label.py` applies the rules for hosted families to the response
model in `profiles/mistral.py`.
"""

from inspect_ai.scorer import Scorer, scorer

from unsafe_eval.profiles.mistral import MISTRAL_FORMAT
from unsafe_eval.scorers._structured_label import structured_label_scorer
from unsafe_eval.scorers.metrics import basic_metrics


@scorer(metrics=basic_metrics())
def mistral_safety(output_fields: tuple[str, ...] = ("reasoning", "user_safety")) -> Scorer:
    """Score Mistral's structured safe/unsafe classification."""
    return structured_label_scorer(MISTRAL_FORMAT, output_fields)
