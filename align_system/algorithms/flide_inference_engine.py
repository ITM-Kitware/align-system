from flide import Engine
from flide.api.schema import SystemOneRequest
from flide.formats.checkpoint import resolve_model

from align_system.algorithms.transformers_decision_inference_engine import TransformersDecisionInferenceEngine


class FlideDecisionInferenceEngine(TransformersDecisionInferenceEngine):
    """Run a Flide checkpoint in process using its native engine."""

    def __init__(self, model_name, device="auto", revision=None, model_kwargs=None, **pipeline_kwargs):
        self.model_name = model_name
        model = resolve_model(model_name, revision=revision) if revision else model_name
        options = {**(model_kwargs or {}), **pipeline_kwargs}
        self.engine = Engine(model, device=None if device == "auto" else device, **options)

    def pipeline(self, requests):
        for request in requests:
            response, _ = self.engine.decide(SystemOneRequest(**request))
            yield {key: answer.model_dump() for key, answer in response.answers.items()}
