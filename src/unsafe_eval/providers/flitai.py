"""Inspect model provider for Flitai One, the open System One models by flitailabs.

Flitai One answers one Choice question with one letter. The provider uses the prompt format of the
model's `quickstart_vllm.py`. The prompt contains these parts, in this order:

* the system prompt of the model
* the state, as JSON text
* the instructions of the question and one line for each option, with a letter

The provider writes each field that is not plain text as JSON text. The model generates one token,
and the provider allows only the option letters as that token. The answer is the option with the
highest softmax probability over the log-probabilities of the letters. `quickstart_vllm.py` gets
the probabilities of a two-option question in the same way, at temperature 1.

* The provider starts the model on a vLLM server with the `vllm` provider of Inspect, at the
  pinned `revision`. All other model arguments, for example `max_model_len`, go to that server.
* vLLM returns the log-probabilities of the letters after it applies the restriction
  (`logprobs_mode: processed_logprobs`). For this reason, each option is in the result.
* The provider imports `transformers` and `vllm` only when it builds the model, because
  `protocols/_builtins` imports this module on every install.
"""

import atexit
import json
import math
import string
import time
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
    get_model,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from unsafe_eval.providers._pins import commit
from unsafe_eval.providers.d1 import model_output_from_response
from unsafe_eval.providers.typesafe import questions_from_messages, state_from_messages

# `quickstart_vllm.py` names this system prompt as the training prompt of the models.
SYSTEM_PROMPT = (
    "You are a precise single-token classifier. Given the user text and a question, "
    "output ONLY the single token representing the best answer (a letter A-Z, a digit 0-9, or "
    "是/否). Never output explanations or extra characters."
)
SERVER_ARGS = {
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "logprobs_mode": "processed_logprobs",
    "max_logprobs": len(string.ascii_uppercase),
}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def check_question(questions: dict[str, Any]) -> None:
    """Raise `ValueError` if `questions` does not declare exactly one Choice question."""
    if len(questions) != 1:
        raise ValueError(
            f"Flitai One questions must declare exactly one question; got {sorted(questions)!r}"
        )
    (question,) = questions.values()
    if not isinstance(question, dict) or question.get("type") != "choice":
        raise ValueError("Flitai One questions must declare a Choice question")


def flitai_prompt(state: dict[str, Any], question: dict[str, Any]) -> tuple[str, list[str]]:
    """Return the ChatML prompt for one Choice question and the letter of each option, in order."""
    options = list(question["criteria"])
    letters = list(string.ascii_uppercase[: len(options)])
    lines = [f"Question: {_text(question.get('instructions', ''))}", "Options:"]
    for letter, option in zip(letters, options, strict=True):
        description = _text(question["criteria"][option])
        lines.append(
            f"{letter}. [{option}] {description}" if description else f"{letter}. {option}"
        )
    lines.append(f"Select the single best option ({'/'.join(letters)}):")
    user = f"<input>\n{_text(state)}\n</input>\n\n" + "\n".join(lines)
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )
    return prompt, letters


def option_probabilities(
    top_logprobs: dict[str, float], letters: list[str], options: list[str]
) -> dict[str, float]:
    """Return the softmax probability of each option over the log-probabilities of the letters.

    A letter that is not in `top_logprobs` gets probability 0.
    """
    logprobs = [top_logprobs.get(letter, -math.inf) for letter in letters]
    peak = max(logprobs)
    weights = [math.exp(value - peak) for value in logprobs]
    return {option: w / sum(weights) for option, w in zip(options, weights, strict=True)}


class FlitaiAPI(ModelAPI):
    """Answer the one Choice question of each conversation with a pinned Flitai One checkpoint."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_vars: list[str] | None = None,
        config: GenerateConfig | None = None,
        *,
        revision: str | None = None,
        **server_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            api_key_vars=api_key_vars or [],
            config=config or GenerateConfig(),
        )
        revision = commit("Flitai One", "revision", revision)
        self._metadata = {"served_model": f"{model_name}@{revision}"}
        self._server, self._letter_ids = self._load(model_name, revision, SERVER_ARGS | server_args)

    @staticmethod
    def _load(
        model_name: str, revision: str, server_args: dict[str, Any]
    ) -> tuple[Any, dict[str, int]]:
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "The flitai provider requires the `vllm` extra: "
                "uv sync --extra vllm (or pip install 'unsafe-eval[vllm]')"
            ) from error

        server = get_model(
            f"vllm/{model_name}", revision=revision, lazy_init=False, **server_args
        ).api
        # Inspect closes only the models that it runs, so the provider closes the server at exit.
        atexit.register(server.close)
        tokenizer: Any = AutoTokenizer.from_pretrained(model_name, revision=revision)
        letter_ids = {c: tokenizer.convert_tokens_to_ids(c) for c in string.ascii_uppercase}
        return server, letter_ids

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> tuple[ModelOutput, ModelCall]:
        """Answer the one question of the conversation with the most probable option."""
        questions = questions_from_messages(input)
        check_question(questions)
        ((name, question),) = questions.items()
        prompt, letters = flitai_prompt(state_from_messages(input), question)
        ids = [self._letter_ids[letter] for letter in letters]
        request = {
            "model": self._server.service_model_name(),
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": len(ids),
            "extra_body": {"allowed_token_ids": ids},
        }
        start = time.perf_counter()
        response = await self._server.client.completions.create(**request)
        seconds = time.perf_counter() - start
        top_logprobs = response.choices[0].logprobs.top_logprobs[0]
        probabilities = option_probabilities(top_logprobs, letters, list(question["criteria"]))
        choice = max(probabilities, key=lambda option: probabilities[option])
        answer = {
            "type": "choice",
            "choice": choice,
            "probabilities": probabilities,
            "confidence": probabilities[choice],
        }
        output = model_output_from_response(
            {"answers": {name: answer}, "usage": {"input_tokens": response.usage.prompt_tokens}},
            model_name=self.model_name,
            metadata=self._metadata,
        )
        return output, ModelCall.create(request, response.model_dump(), time=seconds)


@modelapi(name="flitai")
def flitai() -> type[ModelAPI]:
    """Register the Flitai One provider with Inspect."""
    return FlitaiAPI
