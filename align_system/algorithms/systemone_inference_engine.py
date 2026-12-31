from typesafe_sdk import TypeSafeClient

from align_system.algorithms.abstracts import DecisionInferenceEngine


class SystemOneDecisionInferenceEngine(DecisionInferenceEngine):
    """Answer decision questions through a server's /v1/systemone endpoint."""

    def __init__(self, model_name, base_url, api_key="local", timeout=None):
        self.model_name = model_name
        # Local servers expect plain JSON even when the SDK has zstd installed.
        self.client = TypeSafeClient(model=model_name, base_url=base_url, api_key=api_key,
                                     timeout=timeout, compression=False)

    def decide(self, prompts):
        if isinstance(prompts, tuple):
            return self._decide(*prompts)
        return [self._decide(state, questions) for state, questions in prompts]

    def _decide(self, state, questions):
        named = {str(i): question for i, question in enumerate(questions)}
        response = self.client.system_one(state=state, questions=named)
        # JSON mode preserves the string keys the score components use for levels.
        return [response.answers[key].model_dump(mode="json") for key in named]
