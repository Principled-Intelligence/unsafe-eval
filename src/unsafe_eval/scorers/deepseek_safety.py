"""DeepSeek's prompt-safety scorer.

`scorers/_structured_label.py` applies the rules for hosted families to the response
model in `profiles/deepseek.py`.
"""

from inspect_ai.scorer import Scorer, scorer

from unsafe_eval.profiles.deepseek import DEEPSEEK_FORMAT
from unsafe_eval.scorers._structured_label import structured_label_scorer
from unsafe_eval.scorers.metrics import basic_metrics


@scorer(metrics=basic_metrics())
def deepseek_safety(output_fields: tuple[str, ...] = ("reasoning", "user_safety")) -> Scorer:
    """Score DeepSeek's structured safe/unsafe classification."""
    return structured_label_scorer(DEEPSEEK_FORMAT, output_fields)
