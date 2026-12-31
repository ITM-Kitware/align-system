from abc import ABC, abstractmethod

from typing import Union, Any, Iterable
from swagger_client.models import State, Action, AlignmentTarget


class ActionBasedADM(ABC):
    @abstractmethod
    def choose_action(self,
                      scenario_state: State,
                      available_actions: list[Action],
                      alignment_target: Union[type[AlignmentTarget], None],
                      **kwargs) -> Union[Action, tuple[Action, dict]]:
        pass


class StructuredInferenceEngine(ABC):
    @abstractmethod
    def dialog_to_prompt(self, dialog: list[dict]) -> str:
        pass

    @abstractmethod
    def run_inference(self,
                      prompts: Union[str, list[str]],
                      schema: str) -> Union[dict, list[dict]]:
        pass


class DecisionInferenceEngine(ABC):
    @abstractmethod
    def decide(self,
               prompts: Union[tuple[Any, list[dict]], list[tuple[Any, list[dict]]]]) -> Union[list[dict], list[list[dict]]]:
        """Answer a (state, questions) pair or a list of pairs in input order.

        Each question has a type and instructions. Choice criteria map option
        keys to descriptions, while score criteria list levels from low to high.
        Return one answer per question, grouped by state for batched prompts.
        """
        pass


class ADMComponent(ABC):
    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        pass

    @abstractmethod
    def run_returns(self) -> Union[str, Iterable[str]]:
        '''
        This method should return string identifiers for each of the
        returns expect from the `run` method
        '''
        pass
