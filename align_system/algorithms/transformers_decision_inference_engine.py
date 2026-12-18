import transformers

from align_system.algorithms.abstracts import DecisionInferenceEngine


class TransformersDecisionInferenceEngine(DecisionInferenceEngine):
    def __init__(self, model_name, device="auto", revision=None,
                 model_kwargs=None, **pipeline_kwargs):
        self.model_name = model_name
        if model_kwargs is not None:
            pipeline_kwargs["model_kwargs"] = dict(model_kwargs)

        self.pipeline = transformers.pipeline(
            "decision", model=model_name, revision=revision,
            device=None if device == "auto" else device, **pipeline_kwargs)

    def decide(self, prompts):
        single = isinstance(prompts, tuple)
        if single:
            prompts = [prompts]

        # The pipeline keys answers by question name. Positional keys preserve
        # order even when questions have identical text.
        requests = [
            {"state": state, "questions": {str(i): q for i, q in enumerate(questions)}}
            for state, questions in prompts
        ]
        answers = [
            [response[key] for key in request["questions"]]
            for request, response in zip(requests, self.pipeline(requests), strict=True)
        ]
        return answers[0] if single else answers
