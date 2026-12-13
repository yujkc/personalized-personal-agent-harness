"""Observable delivery constraints should remain distinct from judgments of quality."""

import pytest

from pa_harness.checker import PlanChecker, explicit_constraints, sentence_count
from pa_harness.models import DeliveryConstraints, ResponsePlan


def make_plan(**constraints):
    return ResponsePlan(
        task_goal="Report the overdue rate",
        support_mode="execution",
        structure="conclusion_first",
        constraints=DeliveryConstraints(**constraints),
    )


@pytest.mark.parametrize(("message", "limit"), [
    ("Give me one sentence.", 1),
    ("Explain in TWO sentences.", 2),
    ("Use at most 12 sentences.", 12),
    ("Don't use just two sentences. Use three sentences.", 3),
    ("I drafted two sentences.", None),
    ("Keep this short.", None),
    ("Use 0 sentences.", None),
])
def test_sentence_limits_are_explicit(message, limit):
    assert explicit_constraints(message).max_sentences == limit


def test_ignore_inline_code_code_blocks_and_decimal_points():
    assert sentence_count("It was 1.25. Use `x.y!` here.\n```\nprint('Hello!')\n```") == 2
    check = PlanChecker().check("Conclusion first. The rate was 1.5%.", make_plan(max_sentences=1))
    assert check.violations == ["sentence_budget_exceeded"]
    assert check.realized_strategy["structure_match"] is True


@pytest.mark.parametrize("message", ["Never output JSON.", "Don’t return valid JSON.", "Explain valid JSON."])
def test_discussion_or_negation_is_not_a_format_requirement(message):
    assert explicit_constraints(message).format == "text"


def test_strict_json_rejects_nonfinite_numbers_and_markdown():
    assert explicit_constraints("Return only valid JSON.").format == "json"
    checker, plan = PlanChecker(), make_plan(format="json")
    assert checker.check('{"percent": 15}', plan).passed
    for reply in ('{"percent": NaN}', "```json\n{}\n```", "Infinity"):
        assert checker.check(reply, plan).violations == ["invalid_json_format"]


def test_check_observes_both_artifacts_and_failed_tools(tmp_path):
    workspace = tmp_path / "report"
    workspace.mkdir()
    (workspace / "summary.csv").write_text("percent\n15\n")
    (tmp_path / "external.txt").write_text("external")
    plan = make_plan(artifact_paths=["summary.csv", "missing.csv", "../external.txt"], required_sections=["Notes"])
    check = PlanChecker().check(
        "Summary", plan, workspace=workspace,
        tool_results=[{"tool_call_id": "save", "status": "failed"}],
    )
    assert check.violations == ["missing_required_sections", "missing_artifact"]
    observed = check.realized_strategy
    assert [item["status"] for item in observed["artifacts"]] == ["exists", "missing", "outside_workspace"]
    assert observed["failed_tool_calls"] == ["save"]
    assert observed["structure_match"] is None
