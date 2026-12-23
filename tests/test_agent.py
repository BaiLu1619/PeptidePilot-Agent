from peptidepilot.agent.loop import PeptidePilotAgent
from peptidepilot.schemas import DesignRequest
from peptidepilot.tools.constraints import compile_with_rules
from peptidepilot.tools.pareto import dominates, rank_candidates
from peptidepilot.schemas import Candidate, DesignConstraints


def test_rule_compiler_extracts_chinese_constraints():
    constraints = compile_with_rules("生成8条长度为12-20 aa、针对大肠杆菌的低溶血抗菌肽")
    assert constraints.min_length == 12
    assert constraints.max_length == 20
    assert constraints.count == 8
    assert constraints.target_pathogen == "Escherichia coli"
    assert constraints.max_hemolysis_risk == 0.35


def test_pareto_marks_dominated_candidate():
    strong = Candidate(
        candidate_id="a",
        sequence="KLLKLLKLLKLL",
        source_backend="test",
        valid=True,
        scores={"amp_score": 0.9, "hemolysis_risk": 0.2, "toxicity_risk": 0.2},
    )
    weak = Candidate(
        candidate_id="b",
        sequence="KLLKLLKLLKLA",
        source_backend="test",
        valid=True,
        scores={"amp_score": 0.7, "hemolysis_risk": 0.4, "toxicity_risk": 0.4},
    )
    assert dominates(strong, weak)
    ranked = rank_candidates([weak, strong], DesignConstraints())
    assert ranked[0].candidate_id == "a"
    assert strong.pareto_front
    assert not weak.pareto_front


def test_react_loop_returns_trace_and_candidates():
    result = PeptidePilotAgent().run(
        DesignRequest(
            prompt="生成6条长度为12-18 aa的广谱抗菌肽",
            provider="rules",
            generator_backend="amp-diffusion",
        )
    )
    kinds = [event.kind for event in result.trace]
    assert "thought" in kinds
    assert "action" in kinds
    assert "observation" in kinds
    assert result.candidates
    assert all(item.rank > 0 for item in result.candidates)
    tools = [event.tool for event in result.trace if event.kind == "action"]
    assert tools[0] == "compile_constraints"
    assert "generate_candidates" in tools
    assert "pareto_select" in tools
