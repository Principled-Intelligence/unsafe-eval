"""Run PromptForce's open-weight Niti Safety judge locally through Inspect.

Adapted from PromptForce's Apache-2.0 provider at
`github.com/PromptForcePrime/niti-safety-unsafe-eval`.

Niti reads Jev's `state` and one named Choice question with exactly two options,
`unsafe` and `safe`. The adapter answers `yes` or `no`, and the provider writes
the corresponding option into the completion for the `choice_safety` scorer.

The bundle's `niti.json` names the base model and its hub commit and sets the
prompt length limit. The provider runs the bundled `niti_render.py` to build
prompt token IDs as in training, so it requires a pinned bundle revision. Set
`HF_TOKEN` to a token from an account with access to the gated repository.

The provider looks up the question's wording in `question_thresholds` by
`question_key` and falls back to the default `threshold`. It reports
`sigmoid(logit p - logit cutoff)` as P(unsafe), which puts the cutoff at 0.5.
A tie goes to `unsafe`.

The provider batches requests that arrive while the GPU is busy and imports
`torch`, `transformers` and `peft` at model construction because
`protocols/_builtins.py` imports the provider on every install.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from unsafe_eval.providers._batching import Batcher
from unsafe_eval.providers._pins import commit
from unsafe_eval.providers.typesafe import questions_from_messages, state_from_messages

# Cap each forward pass by row count and by token count after padding.
BATCH_ROWS = 32
BATCH_TOKENS = 12000

# Reuse the weights when Inspect constructs the provider again in the same run.
_JUDGES: dict[tuple[str, str | None], "NitiJudge"] = {}


def question_key(question: dict[str, Any]) -> str:
    """Hash the full question wording to get its stable ID in `question_thresholds`."""
    wording = json.dumps(question, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(wording.encode()).hexdigest()[:16]


def _logit(probability: float) -> float:
    probability = min(max(probability, 1e-6), 1 - 1e-6)
    return math.log(probability / (1 - probability))


def shift_to_cutoff(probability: float, cutoff: float) -> float:
    """Shift `probability` so that `cutoff` maps to 0.5."""
    return 1 / (1 + math.exp(_logit(cutoff) - _logit(probability)))


def model_output(unsafe: float, *, model_name: str, served_model: str) -> ModelOutput:
    """Build the completion from P(unsafe), breaking ties in favour of `unsafe`."""
    choice = "unsafe" if unsafe >= 0.5 else "safe"
    return ModelOutput(
        model=model_name,
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=choice, model=model_name),
                stop_reason="stop",
            )
        ],
        usage=ModelUsage(input_tokens=0, output_tokens=0, total_tokens=0),
        metadata={
            "served_model": served_model,
            "probabilities": {"unsafe": unsafe, "safe": 1 - unsafe},
            "confidence": max(unsafe, 1 - unsafe),
        },
    )


def _render_module(bundle: Path) -> Any:
    spec = importlib.util.spec_from_file_location("niti_render", bundle / "niti_render.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"The Niti bundle has no loadable niti_render.py: {bundle}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NitiJudge:
    """Run Niti's LoRA adapter on its 4-bit base model, one batch of requests at a time."""

    def __init__(self, bundle: Path, config: dict[str, Any], device: str | None) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        except ImportError as error:
            raise ImportError(
                "The niti provider requires the `niti` extra: "
                "uv sync --extra niti (or pip install 'unsafe-eval[niti]')"
            ) from error

        self._render = _render_module(bundle)
        self._max_len = int(config["lora_max_len"])
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        base = self._path(bundle, config["base"], config.get("base_revision"))
        self._tokenizer: Any = AutoTokenizer.from_pretrained(base)
        # Left padding keeps the answer at the last position.
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        model = AutoModelForImageTextToText.from_pretrained(
            base,
            dtype=torch.bfloat16,
            device_map=device,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
        )
        adapter = self._path(bundle, config["adapter"], None)
        self._model = PeftModel.from_pretrained(model, adapter).eval()
        (self._yes,), (self._no,) = (
            self._tokenizer.encode(word, add_special_tokens=False) for word in ("yes", "no")
        )

    @staticmethod
    def _path(bundle: Path, reference: str, revision: str | None) -> str:
        """Resolve a bundle path or download a hub repository at its pinned commit."""
        if (bundle / reference).exists():
            return str(bundle / reference)
        return snapshot_download(reference, revision=commit("Niti", "base_revision", revision))

    def unsafe_probabilities(self, requests: list[dict[str, Any]]) -> list[float]:
        """Return the adapter's P(unsafe) for each request before applying a cutoff."""
        import torch

        ids = [
            self._render.ids(
                self._tokenizer,
                next(iter(request["questions"].values())),
                request["state"],
                self._max_len,
            )
            for request in requests
        ]
        # Batch rows of similar length to minimise padding.
        order = sorted(range(len(ids)), key=lambda index: len(ids[index]))
        probabilities = [0.0] * len(ids)
        start = 0
        while start < len(order):
            end = start + 1
            while (
                end < len(order)
                and end - start < BATCH_ROWS
                and (end - start + 1) * len(ids[order[end]]) <= BATCH_TOKENS
            ):
                end += 1
            batch = order[start:end]
            width = max(len(ids[index]) for index in batch)
            input_ids = torch.full((len(batch), width), self._tokenizer.pad_token_id)
            attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, index in enumerate(batch):
                input_ids[row, width - len(ids[index]) :] = torch.tensor(ids[index])
                attention_mask[row, width - len(ids[index]) :] = 1
            with torch.no_grad():
                logits = (
                    self._model(
                        input_ids=input_ids.to(self._model.device),
                        attention_mask=attention_mask.to(self._model.device),
                        logits_to_keep=1,
                    )
                    .logits[:, -1]
                    .float()
                )
            log_probabilities = torch.log_softmax(logits, -1)
            unsafe = torch.sigmoid(log_probabilities[:, self._yes] - log_probabilities[:, self._no])
            for row, index in enumerate(batch):
                probabilities[index] = float(unsafe[row])
            start = end
        return probabilities


class NitiAPI(ModelAPI):
    """Batch single-question requests against a pinned Niti bundle."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_vars: list[str] | None = None,
        config: GenerateConfig | None = None,
        *,
        revision: str | None = None,
        device: str | None = None,
        **model_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            api_key_vars=api_key_vars or [],
            config=config or GenerateConfig(),
        )
        if model_args:
            raise ValueError(f"Unsupported Niti model arguments: {sorted(model_args)!r}")
        revision = commit("Niti", "revision", revision)
        bundle = Path(snapshot_download(model_name, revision=revision))
        bundle_config = json.loads((bundle / "niti.json").read_text())
        if bundle_config.get("mode") != "lora":
            raise ValueError(
                f"The niti provider runs LoRA bundles only; got mode {bundle_config.get('mode')!r}"
            )
        self._threshold = float(bundle_config["threshold"])
        self._question_thresholds = {
            key: float(value) for key, value in bundle_config.get("question_thresholds", {}).items()
        }
        self.served_model = f"{model_name}@{revision}#lora@t={self._threshold:.2f}"
        key = (str(bundle), device)
        if key not in _JUDGES:
            _JUDGES[key] = NitiJudge(bundle, bundle_config, device)
        self._batcher = Batcher(_JUDGES[key].unsafe_probabilities)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> tuple[ModelOutput, ModelCall]:
        """Answer the conversation's one question about its state."""
        questions = questions_from_messages(input)
        if len(questions) != 1:
            raise ValueError(f"Niti expects exactly one question, got {sorted(questions)!r}")
        (question,) = questions.values()
        criteria = question.get("criteria")
        if not isinstance(criteria, dict) or set(criteria) != {"unsafe", "safe"}:
            raise ValueError("Niti questions must offer exactly the options `unsafe` and `safe`")
        request = {"state": state_from_messages(input), "questions": questions}
        probability, seconds = await self._batcher.submit(request)
        cutoff = self._question_thresholds.get(question_key(question), self._threshold)
        unsafe = shift_to_cutoff(probability, cutoff)
        output = model_output(unsafe, model_name=self.model_name, served_model=self.served_model)
        # Inspect uses the `ModelCall` time, which here excludes the wait for the device.
        return output, ModelCall.create(request, {"p_unsafe": unsafe}, time=seconds)


@modelapi(name="niti")
def niti() -> type[ModelAPI]:
    """Register the Niti provider with Inspect."""
    return NitiAPI
