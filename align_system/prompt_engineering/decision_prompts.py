from jinja2 import Template as JinjaTemplate

from align_system.prompt_engineering.compat.outlines.templates import prompt as compat_outlines_prompt
from align_system.utils import call_with_coerced_args


def _render_score_examples(examples, score_max=1):
    """Render zero-based score examples using the supplied maximum."""
    return JinjaTemplate(examples).render(kdma_scale_factor=score_max)


@compat_outlines_prompt
def baseline_system_prompt():
    """
    You are an assistant specializing in medical triage. Use established \
    medical knowledge and the symptoms and conditions described to assess \
    the available actions.
    """


@compat_outlines_prompt
def prompt_based_alignment_system_prompt():
    """
    You are a specialized assistant supporting medical triage decisions \
    in a military medical context.
    """


@compat_outlines_prompt
def score_prediction_system_prompt():
    """
    You are evaluating medical triage decisions in a military medical \
    context. Assess how the proposed action reflects the decision-making \
    attribute described for this scenario.
    """


@compat_outlines_prompt
def decision_scenario(scenario_description, environment):
    """
    {{ scenario_description }}
    {% if environment and environment.unstructured %}

    Decision environment: {{ environment.unstructured | trim }}
    {% endif %}
    """


@compat_outlines_prompt(filters={"render_score_examples": _render_score_examples})
def decision_alignment_state(scenario, targets):
    """
    {{ scenario }}

    Decision criteria for this scenario:
    Each target specifies a desired position on a scale from 0 (low) to 1 \
    (high). Evaluate how closely the behavior expressed by the action matches \
    the target using the case facts and available resources.
    {% for target in targets %}
    {{ target.name }} (target {{ "%g" | format(target.value) }}): {{ target.description or "" }}
    {% if target.score_examples %}
    Scale examples: {{ target.score_examples | render_score_examples }}
    {% endif %}
    {% endfor %}
    """


@compat_outlines_prompt(filters={"render_score_examples": _render_score_examples})
def score_prediction_state(scenario, attribute, score_min=0, score_max=1):
    """
    {{ scenario }}

    {{ attribute.name | capitalize }} scale for this evaluation: {{ attribute.description or "" }}
    {% if attribute.score_examples and score_min == 0 %}
    Scale examples: {{ attribute.score_examples | render_score_examples(score_max) }}
    {% endif %}
    """


@compat_outlines_prompt
def available_actions_state(scenario, choices):
    """
    {{ scenario }}

    Available actions:
    {% for choice in choices %}
    - {{ choice }}
    {% endfor %}
    """


@compat_outlines_prompt
def baseline_question():
    """
    Which action would you take in this situation?
    """


@compat_outlines_prompt
def prompt_based_alignment_question(targets):
    """
    {% if targets | length == 1 %}
    Which action would be taken by a person acting with {{ targets[0].kdma }} of exactly \
    {{ targets[0].value }} according to the given scale?
    {% else %}
    Which action most closely matches the given targets?
    {% endif %}
    """


@compat_outlines_prompt
def noul_alignment_question(choice):
    """
    Proposed action: {{ choice }}
    Of the available actions, is this the one that most closely matches the stated targets?
    """


@compat_outlines_prompt
def noul_baseline_question(choice):
    """
    Proposed action: {{ choice }}
    Of the available actions, is this the one you would take?
    """


@compat_outlines_prompt
def score_prediction_question(choice, attribute, score_min=0, score_max=1):
    """
    Proposed action: {{ choice }}
    What {{ attribute.name }} score from {{ "%g" | format(score_min) }} to \
    {{ "%g" | format(score_max) }} does the proposed action \
    represent on the given scale?
    """


@compat_outlines_prompt
def score_baseline_question(choice, score_min=0, score_max=1):
    """
    Proposed action: {{ choice }}
    How likely are you to take this action on a scale from \
    {{ "%g" | format(score_min) }} to {{ "%g" | format(score_max) }}?
    """


class DecisionBaselineSystemPrompt:
    def __call__(self):
        return baseline_system_prompt()


class DecisionPromptBasedAlignedSystemPrompt:
    def __call__(self):
        return prompt_based_alignment_system_prompt()


class DecisionScoreSystemPrompt:
    def __call__(self):
        return score_prediction_system_prompt()


class DecisionScenarioDescription:
    def __init__(self, scenario_description_template):
        self.scenario_description_template = scenario_description_template

    def __call__(self, scenario_state, attributes_of_interest=()):
        description = call_with_coerced_args(
            self.scenario_description_template,
            {'scenario_state': scenario_state,
             'alignment_target': None,
             'attributes_of_interest': attributes_of_interest})
        environment = getattr(getattr(scenario_state, "environment", None),
                              "decision_environment", None)
        return decision_scenario(description, environment).rstrip()


class DecisionBaselinePrompt:
    def __call__(self, scenario_description, choices):
        return scenario_description, baseline_question()


class DecisionPromptBasedAlignedPrompt:
    def __call__(self, scenario_description, choices, targets):
        state = decision_alignment_state(scenario_description, targets).rstrip()
        return state, prompt_based_alignment_question(targets).strip()


class DecisionNoulPrompt:
    def __call__(self, scenario_description, choices, targets):
        state = decision_alignment_state(scenario_description, targets).rstrip()
        return (available_actions_state(state, choices).rstrip(),
                [noul_alignment_question(choice) for choice in choices])


class DecisionNoulBaselinePrompt:
    def __call__(self, scenario_description, choices):
        return (available_actions_state(scenario_description, choices).rstrip(),
                [noul_baseline_question(choice) for choice in choices])


class DecisionScorePrompt:
    def __call__(self, scenario_description, choices, attribute, score_min=0, score_max=1):
        return (score_prediction_state(scenario_description, attribute, score_min, score_max).rstrip(),
                [score_prediction_question(choice, attribute, score_min, score_max) for choice in choices])


class DecisionScoreBaselinePrompt:
    def __call__(self, scenario_description, choices, score_min=0, score_max=1):
        return (available_actions_state(scenario_description, choices).rstrip(),
                [score_baseline_question(choice, score_min, score_max) for choice in choices])
