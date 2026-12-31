from pathlib import Path

import torch
import transformers
from kev.checkpoint import Checkpoint, LoadOptions
from kev.device import select
from transformers import DecisionConfig
from transformers.decision.modeling_utils import DecisionMixin
from transformers.modeling_outputs import SequenceClassifierOutput

from align_system.algorithms.transformers_decision_inference_engine import TransformersDecisionInferenceEngine


KEV_REVISIONS = {
    "jaredpalmer/kev-4b": "c4bfa11b0dc07691884f2d97f1c4c4c05c92e416",
    "jaredpalmer/kev-8b": "c80773da7f383f93c4dbff0c0b008e0463f9145a",
    "jaredpalmer/kev-27b": "af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf",
}

MAX_KEV_TOKENS = 8192

# Mark each option end and the final query position for the trained head.
KEV_DECISION_TEMPLATE = """
{%- macro text(value) -%}
    {%- if value is not none -%}
        {{- (value if value is string else value | tojson) | replace("<|", "<¦") | replace("|>", "¦>") -}}
    {%- endif -%}
{%- endmacro -%}
<|fim_prefix|>{{- text(state) -}}
<|fim_middle|>{{- text(question.instructions) -}}
{%- for option in question.options -%}
    {%- set description = question.descriptions[loop.index0] -%}
    <|box_start|>{{- text(description if description is not none else option) -}}<|box_end|><|mark|>
{%- endfor -%}
<|fim_suffix|><|mark|>
"""


class KevDecisionInferenceEngine(TransformersDecisionInferenceEngine):
    """Run the Transformers decision pipeline with a Kev checkpoint and its trained pointer head."""

    def __init__(self, model_name, device="auto", revision=None, model_kwargs=None, **pipeline_kwargs):
        self.model_name = model_name
        revision = revision or KEV_REVISIONS.get(model_name)
        run = f"{model_name}@{revision}" if revision and not Path(model_name).is_dir() else model_name
        checkpoint = Checkpoint(run)
        if checkpoint.meta.option_isolation:
            raise ValueError("The Transformers decision pipeline does not support Kev option isolation")

        kwargs = dict(model_kwargs or {})
        dtype = kwargs.pop("dtype", "bfloat16")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        kwargs.setdefault("attn", "sdpa")
        if device is None or device == "auto":
            device = select(dtype=dtype)
        elif isinstance(device, int):
            device = torch.device(device) if device >= 0 and torch.accelerator.is_available() else "cpu"

        tokenizer, model = checkpoint.load(device, LoadOptions(dtype=dtype, **kwargs))
        self.pipeline = transformers.pipeline(
            "decision", model=KevForDecision(model, model_name).eval(),
            tokenizer=tokenizer, device=device, **pipeline_kwargs)


class KevForDecision(DecisionMixin, torch.nn.Module):
    """Expose a loaded Kev backbone and pointer head to the Transformers decision pipeline."""

    def __init__(self, model, name_or_path):
        super().__init__()
        self.backbone = model.lm
        self.head = model.head
        self.config = self.backbone.config
        self.name_or_path = name_or_path
        # The pointer head reads positions, so option labels need not be token IDs.
        labels = [str(i) for i in range(MAX_KEV_TOKENS // 2)]
        self.decision_config = DecisionConfig(
            chat_template=KEV_DECISION_TEMPLATE,
            labels={"choice": labels, "score": labels},
            noul_options=["false", "true"],
        )

    @property
    def device(self):
        return self.backbone.device

    def forward(self, input_ids, marks, num_options, question_type_ids, return_dict=True, **kwargs):
        if input_ids.shape[-1] > MAX_KEV_TOKENS:
            raise ValueError(f"Decision question needs {input_ids.shape[-1]} tokens (limit {MAX_KEV_TOKENS})")
        hidden = self.backbone(input_ids=input_ids, use_cache=False, **kwargs).last_hidden_state[0]
        positions = marks[0] - 1
        # Kev's head applies the checkpoint temperature in eval mode.
        logits = self.head(hidden[positions[-1]].float(), hidden[positions[:-1]].float())
        if not torch.isfinite(logits).all():
            raise ValueError("Kev returned non-finite option logits")
        return SequenceClassifierOutput(logits=logits)
