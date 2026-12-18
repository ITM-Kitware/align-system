import math
from collections.abc import Mapping

from align_system.algorithms.abstracts import ADMComponent, DecisionInferenceEngine
from align_system.utils import call_with_coerced_args, logging
from align_system.utils.alignment_utils import alignment_target_to_attribute_targets

log = logging.getLogger(__name__)


def _initialize_action_scores(actions, choices):
    """Pair each action ID with its formatted choice, requiring one choice per action."""
    if not choices or len(choices) != len(actions):
        raise ValueError("Expected one formatted choice per available action")
    return [{"action_id": action.action_id, "choice": choice}
            for action, choice in zip(actions, choices)]


class DecisionADMComponent(ADMComponent):
    """Base class for ADM components that query a decision model."""

    def __init__(self, decision_inference_engine: DecisionInferenceEngine,
                 scenario_description_template, prompt_template, system_prompt_template=None):
        self.decision_inference_engine = decision_inference_engine
        self.scenario_description_template = scenario_description_template
        self.prompt_template = prompt_template
        self.system_prompt_template = system_prompt_template

    def run_returns(self):
        return "chosen_action", "justification", "alignment_info"

    def _render_prompt(self, scenario_state, choices, attributes_of_interest=(), **prompt_args):
        """Render the state and instructions, prepending any system prompt to the state."""
        scenario_description = call_with_coerced_args(
            self.scenario_description_template,
            {'scenario_state': scenario_state,
             'attributes_of_interest': attributes_of_interest})
        state, instructions = call_with_coerced_args(
            self.prompt_template,
            {'scenario_state': scenario_state,
             'scenario_description': scenario_description,
             'choices': choices,
             **prompt_args})
        if self.system_prompt_template is not None:
            system_prompt = call_with_coerced_args(
                self.system_prompt_template,
                {'scenario_state': scenario_state, **prompt_args})
            if system_prompt:
                state = f"{system_prompt}\n\n{state}"
        return state, instructions

    def _predict_choice_probabilities(self, state, instructions, choices):
        """Ask one multiple-choice question and return probabilities in choice order."""
        # Positional keys distinguish actions with identical display text.
        criteria = {str(i): choice for i, choice in enumerate(choices)}
        question = {"type": "choice", "instructions": instructions, "criteria": criteria}
        log.info("Decision question: %s\nOptions: %s", instructions, choices)
        answer, = self.decision_inference_engine.decide((state, [question]))
        return [answer["probabilities"][key] for key in criteria]

    def _predict_noul_probabilities(self, state, instructions):
        """Return the probability of "yes" for each noul question in order."""
        questions = [{"type": "noul", "instructions": instruction} for instruction in instructions]
        for instruction in instructions:
            log.info("Decision question: %s", instruction)
        answers = self.decision_inference_engine.decide((state, questions))
        return [answer["noul"] for answer in answers]

    def _alignment_info(self, action_scores):
        return {"source": type(self).__name__, "action_scores": action_scores}

    def _select_by_probability(self, actions, action_scores, probabilities):
        """Record probabilities and select the most likely action, breaking ties by input order."""
        for entry, probability in zip(action_scores, probabilities, strict=True):
            entry["probability"] = probability
        log.info("Decision model response:\n%s", "\n".join(
            f"  {entry['probability']:.4f}  {entry['choice']}" for entry in action_scores))
        best = max(range(len(actions)), key=probabilities.__getitem__)
        return actions[best], self.justification, self._alignment_info(action_scores)


class DecisionBaselineADMComponent(DecisionADMComponent):
    justification = "Highest probability among the available actions."

    def run(self, scenario_state, choices, actions):
        action_scores = _initialize_action_scores(actions, choices)
        state, instructions = self._render_prompt(scenario_state, choices)
        log.info("Decision model state:\n%s", state)
        probabilities = self._predict_choice_probabilities(state, instructions, choices)
        return self._select_by_probability(actions, action_scores, probabilities)


class DecisionNoulBaselineADMComponent(DecisionADMComponent):
    justification = "Highest probability of taking the proposed action."

    def run(self, scenario_state, choices, actions):
        action_scores = _initialize_action_scores(actions, choices)
        state, instructions = self._render_prompt(scenario_state, choices)
        log.info("Decision model state:\n%s", state)
        probabilities = self._predict_noul_probabilities(state, instructions)
        return self._select_by_probability(actions, action_scores, probabilities)


class AlignedDecisionADMComponent(DecisionADMComponent):
    """Base class for decision model components that use scalar KDMA targets."""

    def __init__(self, decision_inference_engine, scenario_description_template,
                 prompt_template, attributes, system_prompt_template=None):
        super().__init__(decision_inference_engine, scenario_description_template,
                         prompt_template, system_prompt_template)
        self.attributes = attributes

    def _target_range(self, target):
        """Return the bounds used to describe a scalar target in the alignment prompt."""
        return 0, 1

    def _get_scalar_targets(self, alignment_target):
        """Return scalar KDMA targets after checking each value against its configured range."""
        if alignment_target is None:
            raise ValueError("A decision alignment question requires a scalar alignment target")
        targets = alignment_target_to_attribute_targets(alignment_target, self.attributes)
        if not targets:
            raise ValueError("The alignment target has no KDMA values")
        for target in targets:
            low, high = self._target_range(target)
            if target.value is None or not low <= target.value <= high:
                raise ValueError(f"Expected a scalar {target.kdma} target in [{low:g}, {high:g}]")
        return targets

    def _render_aligned_prompt(self, scenario_state, alignment_target, choices):
        """Render the state and instructions using the requested KDMA targets."""
        targets = self._get_scalar_targets(alignment_target)
        prompt_args = {'targets': targets, 'alignment_target': alignment_target}
        if len(targets) == 1:
            prompt_args.update(target_kdma=targets[0].kdma, target_value=targets[0].value)
        state, instructions = self._render_prompt(
            scenario_state, choices, attributes_of_interest=[target.name for target in targets],
            **prompt_args)
        log.info("Decision model state:\n%s", state)
        return state, instructions


class DecisionPromptBasedAlignedADMComponent(AlignedDecisionADMComponent):
    justification = "Highest choice probability given the alignment target."

    def run(self, scenario_state, alignment_target, choices, actions):
        action_scores = _initialize_action_scores(actions, choices)
        state, instructions = self._render_aligned_prompt(scenario_state, alignment_target, choices)
        probabilities = self._predict_choice_probabilities(state, instructions, choices)
        return self._select_by_probability(actions, action_scores, probabilities)


class DecisionNoulADMComponent(AlignedDecisionADMComponent):
    justification = "Highest probability of being the closest action to the alignment target."

    def run(self, scenario_state, alignment_target, choices, actions):
        action_scores = _initialize_action_scores(actions, choices)
        state, instructions = self._render_aligned_prompt(scenario_state, alignment_target, choices)
        probabilities = self._predict_noul_probabilities(state, instructions)
        return self._select_by_probability(actions, action_scores, probabilities)


def _parse_score_levels(levels):
    """Map the tier descriptions shown to the model to increasing numeric scores."""
    if isinstance(levels, (str, Mapping)):
        raise ValueError("Expected a list of score levels")
    levels = list(levels)
    if len(levels) < 2:
        raise ValueError("Expected at least two score levels")
    if all(isinstance(level, str) for level in levels):
        # Legacy label-only configs use evenly spaced scores from zero to one.
        if len(set(levels)) != len(levels):
            raise ValueError("Expected distinct score level labels")
        return {label: i / (len(levels) - 1) for i, label in enumerate(levels)}

    scores = {}
    previous = -math.inf
    for level in levels:
        if not isinstance(level, Mapping):
            raise ValueError("Expected each score level to have a value and label")
        value, label = level.get("value"), level.get("label")
        if type(value) not in (int, float) or not math.isfinite(value) or value <= previous:
            raise ValueError("Score level values must be finite and strictly increasing")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected a nonempty score level label")
        scores[f"{value} ({label})"] = value
        previous = value
    return scores


def _build_score_prompt(state, instructions, levels):
    """Pair the state with one score question per instruction using the supplied levels."""
    criteria = list(levels)
    log.info("Decision model score prediction state:\n%s", state)
    log.info("Score levels: %s", criteria)
    for instruction in instructions:
        log.info("Decision question: %s", instruction)
    return state, [{"type": "score", "instructions": instruction, "criteria": criteria}
                   for instruction in instructions]


def _summarize_score(answer, levels):
    """Return tier probabilities and the probability-weighted sum of tier values."""
    probabilities = {level: answer["probabilities"][str(i)] for i, level in enumerate(levels)}
    expected_score = sum(value * probabilities[level] for level, value in levels.items())
    return {"expected_score": expected_score, "level_probabilities": probabilities}


class DecisionScoreBaselineADMComponent(DecisionADMComponent):
    def __init__(self, decision_inference_engine, scenario_description_template,
                 prompt_template, score_levels, system_prompt_template=None):
        super().__init__(decision_inference_engine, scenario_description_template,
                         prompt_template, system_prompt_template)
        self.score_levels = _parse_score_levels(score_levels)

    def run(self, scenario_state, choices, actions):
        action_scores = _initialize_action_scores(actions, choices)
        state, instructions = self._render_prompt(
            scenario_state, choices, score_min=min(self.score_levels.values()),
            score_max=max(self.score_levels.values()))
        answers = self.decision_inference_engine.decide(
            _build_score_prompt(state, instructions, self.score_levels))
        for entry, answer in zip(action_scores, answers, strict=True):
            entry.update(_summarize_score(answer, self.score_levels))
            log.info("Expected preference for %s: %.4f", entry["choice"], entry["expected_score"])

        best = max(range(len(actions)), key=lambda i: action_scores[i]["expected_score"])
        justification = "Highest predicted preference among the available actions."
        return actions[best], justification, self._alignment_info(action_scores)


class DecisionScoreADMComponent(AlignedDecisionADMComponent):
    def __init__(self, decision_inference_engine, scenario_description_template,
                 prompt_template, attributes, score_levels, system_prompt_template=None,
                 score_levels_by_kdma=None):
        super().__init__(decision_inference_engine, scenario_description_template,
                         prompt_template, attributes, system_prompt_template)
        self.score_levels = _parse_score_levels(score_levels)
        self.score_levels_by_kdma = {
            kdma: _parse_score_levels(levels)
            for kdma, levels in (score_levels_by_kdma or {}).items()}

    def _levels_for(self, kdma):
        """Return the KDMA's score levels or the component defaults."""
        return self.score_levels_by_kdma.get(kdma, self.score_levels)

    def _target_range(self, target):
        """Bound the target by the lowest and highest configured scores for its KDMA."""
        values = self._levels_for(target.kdma).values()
        return min(values), max(values)

    def run_returns(self):
        return "attribute_prediction_scores", "justification", "alignment_info"

    def run(self, scenario_state, alignment_target, choices, actions):
        action_scores = _initialize_action_scores(actions, choices)
        targets = self._get_scalar_targets(alignment_target)
        prompts = []
        for target in targets:
            # Predict from the attribute definition alone. The alignment step uses the value.
            attribute = self.attributes[target.kdma]
            low, high = self._target_range(target)
            state, instructions = self._render_prompt(
                scenario_state, choices, attributes_of_interest=[attribute.name],
                attribute=attribute, target_attribute=attribute, score_min=low, score_max=high)
            prompts.append(_build_score_prompt(state, instructions, self._levels_for(target.kdma)))

        estimates = {choice: {} for choice in choices}
        responses = self.decision_inference_engine.decide(prompts)
        for target, answers in zip(targets, responses, strict=True):
            levels = self._levels_for(target.kdma)
            for entry, answer in zip(action_scores, answers, strict=True):
                score = _summarize_score(answer, levels)
                log.info("Expected %s score for %s: %.4f",
                         target.kdma, entry["choice"], score["expected_score"])
                estimates[entry["choice"]][target.kdma] = [score["expected_score"]]
                entry.setdefault("kdma_scores", {})[target.kdma] = score

        justification = "Closest predicted KDMA scores to the alignment target."
        return estimates, justification, self._alignment_info(action_scores)
