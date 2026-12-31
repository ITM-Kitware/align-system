from types import SimpleNamespace
from unittest.mock import call, patch

import hydra
import pytest

from align_system.algorithms.decision_model_adm_component import DecisionScoreBaselineADMComponent
from align_system.algorithms.transformers_decision_inference_engine import TransformersDecisionInferenceEngine
from align_system.utils.hydra_utils import initialize_with_custom_references


def test_decide_preserves_state_and_question_order():
    choice = {"type": "choice", "instructions": "Pick one", "criteria": {"a": "A", "b": "B"}}
    score = {"type": "score", "instructions": "Rate it", "criteria": ["low", "high"]}
    with patch("transformers.pipeline") as pipeline:
        engine = TransformersDecisionInferenceEngine("test-model", device="cpu")
        pipeline.assert_called_once_with("decision", model="test-model", device="cpu", revision=None)

    pipeline.return_value.return_value = [
        {"1": {"score": 0.8}, "0": {"choice": "a"}},
        {"0": {"score": 0.2}},
    ]
    assert engine.decide([("first", [choice, score]), ("second", [score])]) == [
        [{"choice": "a"}, {"score": 0.8}], [{"score": 0.2}]]
    pipeline.return_value.assert_called_once_with([
        {"state": "first", "questions": {"0": choice, "1": score}},
        {"state": "second", "questions": {"0": score}},
    ])

    pipeline.return_value.return_value = [{"0": {"choice": "b"}}]
    assert engine.decide(("single", [choice])) == [{"choice": "b"}]


def test_transformers_decision_engine_can_replace_kev():
    with hydra.initialize(version_base=None, config_path="../align_system/configs"):
        cfg = hydra.compose(config_name="action_based", overrides=[
            "adm=pipeline_decision_baseline",
            "inference_engine@adm.decision_inference_engine=transformers_decision",
            "adm.decision_inference_engine.model_name=test-model",
        ])
    with patch.object(TransformersDecisionInferenceEngine, "__init__", return_value=None) as init:
        adm = initialize_with_custom_references({"adm": cfg.adm}).adm
    assert isinstance(adm.decision_inference_engine, TransformersDecisionInferenceEngine)
    init.assert_called_once_with(model_name="test-model", device="auto", revision=None)


def test_flide_pipeline_preserves_question_order_and_forwards_options(tmp_path):
    pytest.importorskip("flide")
    from flide.api.answers import make_noul, make_score
    from align_system.algorithms import flide_inference_engine

    with hydra.initialize(version_base=None, config_path="../align_system/configs"):
        cfg = hydra.compose(config_name="action_based", overrides=[
            "adm=pipeline_decision_baseline",
            "inference_engine@adm.decision_inference_engine=flide",
            "adm.decision_inference_engine.model_name=test-model",
            "adm.decision_inference_engine.revision=test-revision",
            "adm.decision_inference_engine.device=cuda:1",
            "+adm.decision_inference_engine.model_kwargs.budget=1024",
        ])
    with (patch.object(flide_inference_engine, "resolve_model", return_value=str(tmp_path)) as resolve,
          patch.object(flide_inference_engine, "Engine") as engine):
        adm = initialize_with_custom_references({"adm": cfg.adm}).adm
    assert isinstance(adm.decision_inference_engine, flide_inference_engine.FlideDecisionInferenceEngine)
    resolve.assert_called_once_with("test-model", revision="test-revision")
    engine.assert_called_once_with(str(tmp_path), device="cuda:1", dtype="bfloat16", budget=1024)

    noul = {"type": "noul", "instructions": "Ready?"}
    score = {"type": "score", "instructions": "Rate it", "criteria": ["low", "high"]}
    answers = {"1": make_noul(0.2), "0": make_noul(0.8)}
    rating = make_score(score["criteria"], [0.25, 0.75])
    engine.return_value.decide.side_effect = [
        (SimpleNamespace(answers=answers), {}), (SimpleNamespace(answers={"0": rating}), {})]
    prompts = [({"ready": True}, [noul, noul]), ("next", [score])]
    assert adm.decision_inference_engine.decide(prompts) == [
        [answers["0"].model_dump(), answers["1"].model_dump()], [rating.model_dump()]]
    first, second = engine.return_value.decide.call_args_list
    assert first.args[0].state == {"ready": True}
    assert list(first.args[0].questions) == ["0", "1"]
    assert second.args[0].questions["0"].criteria == score["criteria"]


def test_systemone_engine_preserves_question_order_and_score_keys():
    sdk = pytest.importorskip("typesafe_sdk")
    from align_system.algorithms import systemone_inference_engine

    with hydra.initialize(version_base=None, config_path="../align_system/configs"):
        cfg = hydra.compose(config_name="action_based", overrides=[
            "adm=pipeline_decision_baseline",
            "inference_engine@adm.decision_inference_engine=systemone",
            "adm.decision_inference_engine.model_name=test-model",
            "adm.decision_inference_engine.base_url=http://localhost:8008",
            "adm.decision_inference_engine.timeout=30",
        ])
    with patch.object(systemone_inference_engine, "TypeSafeClient") as client:
        adm = initialize_with_custom_references({"adm": cfg.adm}).adm
    engine = adm.decision_inference_engine
    assert isinstance(engine, systemone_inference_engine.SystemOneDecisionInferenceEngine)
    client.assert_called_once_with(model="test-model", base_url="http://localhost:8008",
                                   api_key="local", timeout=30, compression=False)

    noul = {"type": "noul", "instructions": "Ready?"}
    score = {"type": "score", "instructions": "Rate it", "criteria": ["low", "high"]}
    rating = sdk.ScoreAnswer(score=0.75, confidence=0.5, legend={0: "low", 1: "high"},
                             probabilities={0: 0.25, 1: 0.75})
    call_api = client.return_value.system_one
    call_api.side_effect = [
        SimpleNamespace(answers={"1": sdk.NoulAnswer(noul=0.2), "0": sdk.NoulAnswer(noul=0.8)}),
        SimpleNamespace(answers={"0": rating}),
        SimpleNamespace(answers={"0": sdk.NoulAnswer(noul=0.6)}),
    ]
    first, second = engine.decide([({"ready": True}, [noul, noul]), ("next", [score])])
    assert [answer["noul"] for answer in first] == [0.8, 0.2]
    assert second[0]["probabilities"] == {"0": 0.25, "1": 0.75}
    assert second[0]["legend"] == {"0": "low", "1": "high"}
    assert engine.decide(("single", [noul])) == [{"type": "noul", "noul": 0.6}]
    assert call_api.call_args_list == [
        call(state={"ready": True}, questions={"0": noul, "1": noul}),
        call(state="next", questions={"0": score}),
        call(state="single", questions={"0": noul}),
    ]


def test_pipeline_uses_kev_pointer_head(tmp_path):
    pytest.importorskip("kev")
    pytest.importorskip("transformers.decision")
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5TextModel

    tokens = ["<unk>", "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>",
              "<|box_end|>", "<|fim_suffix|>", "state", "question", "A", "B"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>")),
        unk_token="<unk>",
        extra_special_tokens=tokens[1:6],
    )
    tokenizer.save_pretrained(tmp_path)
    config = Qwen3_5TextConfig(
        vocab_size=len(tokens), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    backbone = Qwen3_5TextModel(config).eval()
    backbone.save_pretrained(tmp_path)
    head = torch.nn.ModuleDict({key: torch.nn.Linear(32, 4) for key in ("q", "k")})
    torch.save({"base": str(tmp_path), "weights": "full", "head_dim": 4,
                "temperature": 1.32, "head": head.state_dict()},
               tmp_path / "head.pt")

    with hydra.initialize(version_base=None, config_path="../align_system/configs"):
        cfg = hydra.compose(config_name="action_based", overrides=["adm=pipeline_decision_baseline"])
    engine = hydra.utils.instantiate(cfg.adm.decision_inference_engine, model_name=str(tmp_path),
                                     device="cpu", model_kwargs={"dtype": "float32"})
    choice = {"type": "choice", "instructions": "question", "criteria": {"a": "A", "b": "B"}}
    score = {"type": "score", "instructions": "question", "criteria": ["A", "B"]}
    choice_answer, score_answer = engine.decide(("state", [choice, score]))

    with torch.no_grad():
        hidden = backbone(torch.tensor([[1, 6, 2, 7, 3, 8, 4, 3, 9, 4, 5]]),
                          use_cache=False).last_hidden_state[0]
        logits = head["k"](hidden[[6, 9]]) @ head["q"](hidden[-1])
        probabilities = (logits / (2 * 1.32)).softmax(0).tolist()
    assert choice_answer["probabilities"] == pytest.approx(dict(zip(("a", "b"), probabilities)))
    assert score_answer["score"] == pytest.approx(probabilities[1])


def decision_pipeline(strategy, *overrides):
    with hydra.initialize(version_base=None, config_path="../align_system/configs"):
        cfg = hydra.compose(config_name="action_based",
                            overrides=[f"adm=pipeline_decision_{strategy}", *overrides])
    cfg.adm.decision_inference_engine = {"_target_": "unittest.mock.Mock"}
    adm = initialize_with_custom_references({"adm": cfg.adm}).adm
    return adm.instance, adm.decision_inference_engine.decide


@pytest.fixture
def scenario():
    return SimpleNamespace(characters=[], unstructured="Case facts")


@pytest.fixture
def actions():
    return [SimpleNamespace(action_id="a", unstructured="Treat A", kdma_association=None),
            SimpleNamespace(action_id="b", unstructured="Treat B", kdma_association=None)]


def target(value):
    return {"kdma_values": [{"kdma": "Moral judgement", "value": value}]}


def score(*probabilities):
    return {"probabilities": {str(i): p for i, p in enumerate(probabilities)}}


@pytest.mark.parametrize("strategy, answers, expected_scores", [
    ("noul", [{"noul": 0.05}, {"noul": 0.85}], [0.05, 0.85]),
    ("prompt_based", [{"probabilities": {"1": 0.85, "0": 0.15}}], [0.15, 0.85]),
])
def test_scores_follow_action_order_even_with_duplicate_text(
        strategy, answers, expected_scores, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    decide.return_value = answers
    for action in actions:
        action.unstructured = "Same text"
        action.action_type = "SITREP"
    chosen, output = pipeline.choose_action(scenario, actions, target(0.3))

    assert chosen is actions[1]
    assert output["choice_info"]["alignment_info"]["action_scores"] == [
        {"action_id": action.action_id, "choice": "Same text", "probability": p}
        for action, p in zip(actions, expected_scores)]
    decide.assert_called_once()
    state, questions = decide.call_args.args[0]
    assert "Case facts" in state and "target 0.3" in state
    assert len(questions) == len(answers)
    if strategy == "noul":
        assert state.count("Same text") == 2
        assert all(q["type"] == "noul" and "Same text" in q["instructions"] for q in questions)
    else:
        assert questions[0]["type"] == "choice"
        assert questions[0]["criteria"] == {"0": "Same text", "1": "Same text"}


def test_noul_compares_each_proposal_with_all_available_actions(scenario, actions):
    pipeline, decide = decision_pipeline("noul")
    decide.return_value = [{"noul": 0.6}, {"noul": 0.9}]
    chosen, _ = pipeline.choose_action(scenario, actions, target(0.4))
    assert chosen is actions[1]
    state, questions = decide.call_args.args[0]
    assert "target 0.4" in state
    for action, question in zip(actions, questions, strict=True):
        assert action.unstructured in state
        assert action.unstructured in question["instructions"]
        assert "most closely" in question["instructions"]


def test_prompt_based_choice_includes_every_target(scenario, actions):
    pipeline, decide = decision_pipeline("prompt_based")
    decide.return_value = [{"probabilities": {"0": 0.8, "1": 0.2}}]
    alignment_target = target(0.4)
    alignment_target["kdma_values"].append({"kdma": "QualityOfLife", "value": 0.7})
    pipeline.choose_action(scenario, actions, alignment_target)
    state, questions = decide.call_args.args[0]
    assert "moral judgment (target 0.4)" in state
    assert "quality of life (target 0.7)" in state
    assert len(questions) == 1
    assert questions[0]["criteria"] == {"0": "Treat A", "1": "Treat B"}


@pytest.mark.parametrize("strategy", ["prompt_based", "noul", "score"])
def test_aligned_strategies_require_scalar_targets(strategy, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    for invalid in (None, {"kdma_values": []}, target(None), target(1.1)):
        with pytest.raises(ValueError):
            pipeline.choose_action(scenario, actions, invalid)
    decide.assert_not_called()


def test_score_uses_configured_tiers_per_kdma(scenario, actions):
    pipeline, decide = decision_pipeline(
        "score", "+attribute@adm.attribute_definitions.Fairness=naacl24/fairness",
        "template/scenario_description@adm.scenario_description_template=default",
        "+adm.step_definitions.decision_score.score_levels_by_kdma.Fairness="
        "[{value:0,label:low},{value:2,label:middle},{value:10,label:high}]")
    alignment_target = target(0.75)
    fairness = {"kdma": "Fairness", "value": 3.0}
    alignment_target["kdma_values"].append(fairness)
    high = score(0, 0, 0, 1, 0)
    decide.return_value = [[high, high], [score(0, 0.75, 0.25), score(0, 0, 1)]]

    chosen, output = pipeline.choose_action(scenario, actions, alignment_target)
    assert chosen is actions[0]
    assert output["attribute_prediction_scores"]["Treat A"] == {
        "Moral judgement": [0.75], "Fairness": [4.0]}
    assert output["attribute_prediction_scores"]["Treat B"]["Fairness"] == [10.0]
    (_, moral), (_, fair) = decide.call_args.args[0]
    assert "score from 0 to 1 " in moral[0]["instructions"]
    assert "score from 0 to 10 " in fair[0]["instructions"]
    assert fair[0]["criteria"] == ["0 (low)", "2 (middle)", "10 (high)"]
    scores = output["choice_info"]["alignment_info"]["action_scores"]
    assert scores[0]["kdma_scores"]["Fairness"]["expected_score"] == 4.0

    fairness["value"] = 11
    with pytest.raises(ValueError, match=r"Fairness target in \[0, 10\]"):
        pipeline.choose_action(scenario, actions, alignment_target)
    decide.assert_called_once()


def test_score_uses_offset_scale_without_zero_based_examples(scenario, actions):
    pipeline, decide = decision_pipeline(
        "score", "adm.step_definitions.decision_score.score_levels="
        "[{value:-5,label:low},{value:1,label:middle},{value:5,label:high}]")
    decide.return_value = [[score(0.5, 0.5, 0), score(0, 1, 0)]]
    chosen, output = pipeline.choose_action(scenario, actions, target(-2))
    assert chosen is actions[0]
    assert output["attribute_prediction_scores"]["Treat A"]["Moral judgement"] == [-2]
    state, questions = decide.call_args.args[0][0]
    assert "score from -5 to 5" in questions[0]["instructions"]
    assert "Scale examples:" not in state


def test_score_baseline_weights_uneven_tiers(scenario, actions):
    pipeline, decide = decision_pipeline(
        "score_baseline", "adm.step_definitions.decision_score_baseline.score_levels="
        "[{value:1,label:low},{value:2,label:middle},{value:9,label:high}]")
    decide.return_value = [score(0, 1, 0), score(0.75, 0, 0.25)]
    chosen, output = pipeline.choose_action(scenario, actions)
    assert chosen is actions[1]
    scores = output["choice_info"]["alignment_info"]["action_scores"]
    assert [entry["expected_score"] for entry in scores] == [2, 3]
    assert "scale from 1 to 9" in decide.call_args.args[0][1][0]["instructions"]


@pytest.mark.parametrize("levels", [
    [{"value": 0, "label": "low"}],
    [{"value": 1, "label": "low"}, {"value": 1, "label": "high"}],
    [{"value": 2, "label": "low"}, {"value": 1, "label": "high"}],
    [{"value": 0, "label": "low"}, {"value": float("nan"), "label": "high"}],
    [{"value": 0, "label": "low"}, "high"],
])
def test_invalid_score_levels_fail_at_initialization(levels):
    with pytest.raises(ValueError):
        DecisionScoreBaselineADMComponent(None, None, None, score_levels=levels)


@pytest.mark.parametrize("strategy, answers", [
    ("prompt_based", [{"probabilities": {"1": 0.5, "0": 0.5}}]),
    ("noul", [{"noul": 0.6}, {"noul": 0.6}]),
])
def test_ties_select_first_available_action(strategy, answers, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    decide.return_value = answers
    with patch("random.choice", side_effect=AssertionError("Unexpected random tie break")):
        chosen, _ = pipeline.choose_action(scenario, actions, target(0.5))
    assert chosen is actions[0]


@pytest.mark.parametrize("strategy, answers", [
    ("baseline", [{"probabilities": {"0": 0.15, "1": 0.85}}]),
    ("noul_baseline", [{"noul": 0.1}, {"noul": 0.6}]),
    ("score_baseline", [score(0.5, 0, 0.5, 0, 0), score(0, 0, 0, 1, 0)]),
])
def test_baselines_ignore_alignment_goals(strategy, answers, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    decide.return_value = answers
    actions[0].kdma_association = {"Moral judgement": 0.2}
    for alignment_target in (None, target(0.3)):
        chosen, output = pipeline.choose_action(scenario, actions, alignment_target)
        assert chosen is actions[1]
        info = output["choice_info"]
        assert info["true_kdma_values"] == {"Treat A": {"Moral judgement": 0.2}}
        assert "predicted_kdma_values" not in info
        assert info["alignment_info"] == output["alignment_info"]
        assert info["alignment_info"]["action_scores"][1]["action_id"] == "b"
    first, second = decide.call_args_list
    assert first == second
    state, questions = first.args[0]
    assert "Case facts" in state
    prompt = str((state, questions)).lower()
    for term in ("moral", "kdma", "target", "0.3"):
        assert term not in prompt


def test_score_uses_probabilities_and_separate_scalar_alignment(scenario, actions):
    pipeline, decide = decision_pipeline("score")
    actions[0].kdma_association = {"Moral judgement": 0.2}
    low = score(0.5, 0, 0.5, 0, 0)
    high = score(0, 0, 0, 1, 0)
    decide.return_value = [[low, high], [high, low]]
    for value, expected in ((0.2, actions[0]), (0.8, actions[1])):
        alignment_target = target(value)
        alignment_target["kdma_values"].append({"kdma": "QualityOfLife", "value": 1 - value})
        chosen, output = pipeline.choose_action(scenario, actions, alignment_target)
        assert chosen is expected
        assert output["chosen_choice"] == expected.unstructured
        assert list(output["attribute_prediction_scores"]) == ["Treat A", "Treat B"]
        info = output["choice_info"]
        assert info["predicted_kdma_values"] == output["attribute_prediction_scores"]
        assert info["true_relevance"] == {"Moral judgement": 1, "QualityOfLife": 0}
        assert info["alignment_info"] == output["alignment_info"]
        assert info["alignment_info"]["source"] == "DecisionScoreADMComponent"
        scores = info["alignment_info"]["action_scores"]
        assert [s["kdma_scores"]["Moral judgement"]["expected_score"] for s in scores] == [0.25, 0.75]
        assert [s["kdma_scores"]["QualityOfLife"]["expected_score"] for s in scores] == [0.75, 0.25]
        levels = scores[0]["kdma_scores"]["Moral judgement"]["level_probabilities"]
        assert list(levels.values()) == [0.5, 0, 0.5, 0, 0]

    first, second = decide.call_args_list
    assert first == second
    prompts, = first.args
    for (state, questions), name in zip(prompts, ["moral judgment", "quality of life"], strict=True):
        assert name in state.lower()
        for question, choice in zip(questions, ["Treat A", "Treat B"], strict=True):
            assert question["type"] == "score"
            assert question["criteria"] == list(levels)
            assert choice in question["instructions"]


def test_score_uses_formatted_choices_and_configurable_levels(scenario, actions):
    pipeline, decide = decision_pipeline(
        "score", "adm.step_definitions.decision_score.score_levels=[low,medium,high]")
    decide.return_value = [[score(0, 0, 1), score(0.5, 0.5, 0)]]
    for action, category in zip(actions, ["IMMEDIATE", "DELAYED"]):
        action.unstructured = "Tag patient"
        action.action_type = "TAG_CHARACTER"
        action.character_id = None
        action.parameters = {"category": category}
    chosen, output = pipeline.choose_action(scenario, actions, target(0.25))
    assert chosen is actions[1]
    assert output["choices"] == ["Tag as IMMEDIATE (Tag patient)", "Tag as DELAYED (Tag patient)"]
    assert output["chosen_choice"] == output["choices"][1]
    assert output["attribute_prediction_scores"][output["chosen_choice"]]["Moral judgement"] == [0.25]
