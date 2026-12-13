"""Scoped presentation preferences and feedback attribution using only local state."""

import pytest

from pa_harness.analysis import FeedbackUpdater
from pa_harness.engine import Harness
from pa_harness.models import CheckResult, FeedbackRequest, InteractionRecord, StateUpdate, TurnRequest
from pa_harness.store import EvidenceMemory


@pytest.fixture
def harness():
    with EvidenceMemory(":memory:") as memory:
        yield Harness(memory)


def prepare(harness, message, **kwargs):
    return harness.prepare(TurnRequest(user_id="reader", message=message, **kwargs))


def diagnose(prepared, text, *, violations=(), **kwargs):
    record = InteractionRecord(
        record_id=prepared.request.turn_id,
        prepared=prepared,
        draft="Draft",
        reply="Delivered reply",
        check=CheckResult(violations=list(violations)),
    )
    feedback = FeedbackRequest(user_id="reader", record_id=record.record_id, text=text, **kwargs)
    return FeedbackUpdater().interpret(feedback, record, "feedback-event")


def test_review_preference_outlasts_one_rushed_turn_and_applies_only_to_reviews(harness):
    # Make the observed strategy favor the opposite choice to distinguish the
    # effect of the declared preference from the fallback for a new user.
    for _ in range(2):
        harness.store.update_policy("reader", "review", "conclusion_first", True)
    assert prepare(harness, "Review this draft.").plan.structure == "conclusion_first"

    first = prepare(harness, "From now on, show me the evidence first when reviewing proposals.")
    (preference,) = first.belief.entries
    assert (preference.key, preference.value) == ("structure", "evidence_first")
    assert (preference.timescale, preference.condition) == ("persistent", "review")
    assert first.plan.structure == "evidence_first"

    rushed = prepare(harness, "Review this proposal. I’m in a hurry this time. Just give me the conclusion.")
    assert rushed.plan.support_mode == "review"
    assert rushed.plan.structure == "conclusion_first"
    assert rushed.plan.detail_budget == "compact"
    assert rushed.plan.explanation_depth == "minimal"
    assert [e.timescale for e in rushed.belief.entries if e.value == "conclusion_first"] == ["turn"]

    next_review = prepare(harness, "Review the revised proposal.", project_id="another")
    assert next_review.plan.structure == "evidence_first"
    assert next_review.plan.detail_budget == "normal"
    assert next_review.belief.entries == [preference]
    assert preference.evidence_refs[0] in next_review.plan.evidence_refs
    decision = prepare(harness, "Compare these proposals.")
    assert decision.plan.structure == "conclusion_first"
    assert decision.belief.effective("structure", "decision") is None


@pytest.mark.parametrize(
    "declaration",
    [
        "In reviews, always start with the conclusion.",
        "Going forward, when reviewing proposals, give me the conclusion first.",
        "By default, lead with the conclusion in reviews.",
    ],
)
def test_persistent_condition_survives_commas_and_stops_at_a_new_sentence(harness, declaration):
    first = prepare(harness, declaration + " Include a concrete example.")
    preference, example = first.belief.entries
    assert (preference.timescale, preference.condition) == ("persistent", "review")
    assert (example.key, example.timescale, example.condition) == ("examples", "turn", None)
    assert any("concrete example" in line for line in first.plan.explanation_support)
    later = prepare(harness, "Review the report.")
    assert later.plan.structure == "conclusion_first"
    assert later.plan.explanation_support == []


def test_explicit_turn_marker_resets_scope_inside_a_sentence(harness):
    first = prepare(harness, "Keep it short by default, but this time explain the design in detail.")
    assert first.plan.detail_budget == "expanded"
    assert prepare(harness, "Explain the design again.").plan.detail_budget == "compact"


def test_project_preference_stays_in_the_current_project(harness):
    prepare(harness, "For this project, start reviews with the conclusion.")
    assert prepare(harness, "Review the plan.").plan.structure == "conclusion_first"
    assert prepare(harness, "Review the plan.", project_id="other").plan.structure == "evidence_first"


@pytest.mark.parametrize(
    "instruction",
    [
        "Do not lead with the conclusion.",
        "Don’t start with the answer.",
        "I didn't say I wanted the recommendation first.",
        "Never show the conclusion first in reviews.",
    ],
)
def test_rejecting_a_structure_does_not_request_it(harness, instruction):
    result = prepare(harness, "Review this plan. " + instruction)
    assert not result.belief.entries
    assert result.plan.structure == "evidence_first"


def test_budget_depth_density_and_structure_can_be_specified_independently(harness):
    plan = prepare(
        harness,
        "Explain this briefly but in depth, step by step, one concept at a time.",
    ).plan
    assert (plan.detail_budget, plan.explanation_depth, plan.information_density) == ("compact", "deep", "low")
    assert plan.structure == "steps"
    assert plan.max_chars == 600 and not plan.hard_max_chars
    assert [c.structure for c in plan.candidates if c.selected] == ["steps"]


def test_structured_values_take_precedence_only_when_their_conditions_apply(harness):
    result = prepare(
        harness,
        "Briefly explain these results.",
        max_chars=900,
        updates=[
            StateUpdate(category="preference", key="detail_budget", value="expanded"),
            StateUpdate(
                category="preference", key="structure", value="direct", conditions={"audience": "expert"}
            ),
        ],
        context={"audience": "beginner"},
    )
    assert result.plan.detail_budget == "expanded"
    assert result.plan.structure == "example_first"
    assert result.plan.max_chars == 900 and result.plan.hard_max_chars


@pytest.mark.parametrize(
    ("request_text", "repair"),
    [
        ("Explain the overdue rate.", "missing connection"),
        ("Write the weekly update.", "executable step"),
    ],
)
def test_same_complaint_prompts_different_repairs_without_creating_a_trait(harness, request_text, repair):
    diagnosis = diagnose(prepare(harness, request_text), "This is too complicated.")
    assert diagnosis.targets == ["ambiguous"]
    assert diagnosis.updates == []
    assert repair in diagnosis.repair_instruction


def test_bad_delivery_separates_execution_from_the_requested_preference(harness):
    diagnosis = diagnose(
        prepare(harness, "Run the import."),
        "Too wordy. From now on, keep it short.",
        violations=["character_budget_exceeded"],
        success=False,
    )
    assert diagnosis.targets == ["execution", "preference"]
    assert diagnosis.outcome == {"user_reported_success": False}
    (update,) = diagnosis.updates
    assert (update.key, update.value, update.timescale) == ("detail_budget", "compact", "persistent")
    assert update.evidence_refs == ["feedback-event"]


@pytest.mark.parametrize("complaint", ["This is too detailed.", "Too brief.", "This is too dense."])
def test_criticizing_a_style_does_not_record_a_request_for_it(harness, complaint):
    diagnosis = diagnose(prepare(harness, "Review this draft."), complaint)
    assert diagnosis.target == "ambiguous"
    assert diagnosis.updates == []


def test_content_correction_can_coexist_with_a_scoped_presentation_request(harness):
    diagnosis = diagnose(
        prepare(harness, "Review the draft."),
        "The calculation is wrong. From now on, in reviews, start with the key issues.",
    )
    assert diagnosis.targets == ["task_content", "preference"]
    (update,) = diagnosis.updates
    assert (update.value, update.timescale, update.condition) == ("evidence_first", "persistent", "review")


def test_feedback_respects_explicit_scope_and_preserves_source(harness):
    prepared = prepare(harness, "Review this draft.")
    short = diagnose(prepared, "Make it shorter.")
    assert short.updates[0].timescale == "turn"
    scoped = diagnose(
        prepared,
        "Keep this style.",
        target="preference",
        value="compact",
        timescale="project",
        condition="review",
    )
    (update,) = scoped.updates
    assert (update.key, update.timescale, update.condition) == ("detail_budget", "project", "review")
    assert scoped.evidence_refs == ["interaction:" + prepared.request.turn_id, "feedback-event"]


def test_feedback_records_only_the_named_knowledge_states(harness):
    prepared = prepare(harness, "Explain randomization and variables.", concepts=["randomization", "variables"])
    diagnosis = diagnose(prepared, "I understand variables but I’m still confused about randomization.")
    assert diagnosis.targets == ["understanding"]
    assert [(u.key, u.value) for u in diagnosis.updates] == [
        ("variables", "confirmed"),
        ("randomization", "confused"),
    ]


@pytest.mark.parametrize("text", ["It runs now.", "The script ran successfully.", "Task completed."])
def test_task_completion_does_not_establish_mastery_or_preference(harness, text):
    diagnosis = diagnose(prepare(harness, "Build the report."), text)
    assert diagnosis.outcome == {"task_result": "success"}
    assert "policy_effect" not in diagnosis.targets
    assert not diagnosis.updates


@pytest.mark.parametrize(
    "text",
    [
        "It runs?",
        "If it runs, send the report.",
        "I didn’t say it runs.",
        "It runs but fails on the second row.",
        "The task was not completed.",
        "Task completed with errors.",
    ],
)
def test_uncertain_or_negative_feedback_never_infers_success(harness, text):
    assert not diagnose(prepare(harness, "Run the job."), text).outcome


def test_explicit_negative_outcome_beats_text_matching(harness):
    diagnosis = diagnose(prepare(harness, "Run the job."), "It runs.", success=False)
    assert diagnosis.outcome == {"user_reported_success": False}
    assert diagnosis.targets == ["policy_effect"]


def test_feedback_must_reference_the_same_users_record(harness):
    prepared = prepare(harness, "Review the draft.")
    record = InteractionRecord(
        record_id=prepared.request.turn_id, prepared=prepared, draft="Draft", reply="Reply", check=CheckResult()
    )
    feedback = FeedbackRequest(user_id="someone-else", record_id=record.record_id, text="Always be concise.")
    with pytest.raises(ValueError, match="belonging"):
        FeedbackUpdater().interpret(feedback, record, "feedback-event")
