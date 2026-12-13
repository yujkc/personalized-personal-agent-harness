"""Local interpretation of activity, grounding, obstacles, and initiative."""

import pytest

from pa_harness.analysis import NeedsBuilder, PolicySelector, StateUpdater, interpret_situation
from pa_harness.models import PreparedTurn, ProjectProgress, StateUpdate, TurnRequest
from pa_harness.store import EvidenceMemory


@pytest.fixture
def memory():
    with EvidenceMemory(":memory:") as store:
        yield store


def prepare(memory, message, *, project=None, project_id="study", **kwargs):
    request = TurnRequest(user_id="reader", project_id=project_id, message=message, **kwargs)
    event = memory.record_event("reader", project_id, "request", request.model_dump())
    belief = StateUpdater(memory).update(request, event)
    needs = NeedsBuilder().build(request, belief, project)
    plan = PolicySelector(memory).select(request, belief, needs)
    return PreparedTurn(request=request, belief=belief, situation=belief.situation, needs=needs, plan=plan)


@pytest.mark.parametrize(
    "message",
    [
        "Don't explain why. Just implement the grouping script.",
        "No explanation, download the source.",
        "Skip the explanation and install the package.",
        "I now understand randomization. Generate groups.csv.",
        "I already know how to run a script, please create it.",
    ],
)
def test_accepted_or_declined_explanation_leaves_the_requested_work(memory, message):
    result = prepare(memory, message)
    assert result.needs.support_modes == ["execution"]
    assert "execute_task" in result.plan.content_actions
    assert "explain_gap" not in result.plan.content_actions
    assert "understanding" not in result.plan.desired_progress
    assert result.plan.question is None


@pytest.mark.parametrize(
    "message",
    [
        "Explain how to implement this algorithm.",
        "Teach me how to write and run a script.",
        "Why does the build take so long?",
        "I don’t get why we divide by 80.",
    ],
)
def test_explaining_an_action_does_not_request_that_action(memory, message):
    result = prepare(memory, message)
    assert result.needs.support_modes == ["learning"]
    assert "execute_task" not in result.plan.content_actions
    assert result.plan.structure == "example_first"


def test_explanation_and_execution_follow_the_requested_order(memory):
    result = prepare(memory, "Explain randomization and then implement the grouping script.")
    assert result.needs.support_modes == ["learning", "execution"]
    assert set(result.plan.desired_progress) == {"understanding", "artifact"}
    actions = result.plan.content_actions
    assert actions.index("explain_gap") < actions.index("execute_task")
    assert result.plan.desired_progress["artifact"] == "implement the grouping script"


def test_topic_words_do_not_turn_implementation_into_a_lesson(memory):
    result = prepare(memory, "Build a machine learning model.")
    assert result.needs.support_modes == ["execution"]


def test_recipient_needs_shape_the_deliverable_without_changing_the_user_profile(memory):
    result = prepare(
        memory,
        "Explain randomization to my new colleague. She is confused. Start with an example and keep it short.",
        concepts=["randomization"],
    )
    assert result.belief.entries == []
    assert result.plan.detail_budget == "compact"
    assert result.plan.structure == "example_first"
    assert "recipient" in result.plan.desired_progress["understanding"]
    assert result.situation.resources
    assert prepare(memory, "Explain randomization.").plan.detail_budget == "normal"


def test_known_concept_and_gap_are_distinct_and_bound_to_the_project(memory):
    result = prepare(memory, "I understand variables and I still don't understand randomization.")
    assert result.needs.usable_background == ["variables"]
    assert result.needs.grounding_gaps == ["randomization"]
    assert result.plan.information_density == "low"
    assert result.belief.effective("variables") == "confirmed"
    assert result.belief.effective("randomization") == "confused"
    other = prepare(memory, "Explain variables and randomization.", project_id="other")
    unrelated = prepare(memory, "Explain database indexes.")
    assert not other.situation.knowledge
    assert not unrelated.situation.knowledge


def test_new_acknowledgment_persists_and_presentation_cannot_erase_it(memory):
    prepare(memory, "I'm confused about the concept of randomization.")
    result = prepare(memory, "Now I understand randomization. Generate the file.")
    assert result.needs.usable_background == ["randomization"]
    assert result.needs.grounding_gaps == []
    event = memory.record_event("reader", "study", "reply", {"text": "Random assignment complete."})
    StateUpdater(memory).record_presented(result, "Random assignment complete.", event)
    assert memory.load_belief(result.request).effective("randomization") == "confirmed"
    history = memory.grounding_history("reader", "study", "randomization")
    assert [item["status"] for item in history] == ["confused", "acknowledged", "presented"]
    assert prepare(memory, "Explain random assignment.").needs.usable_background == ["randomization"]


def test_mentioning_an_alias_in_a_reply_cannot_undo_an_existing_gap(memory):
    prepare(memory, "I do not understand randomization.")
    result = prepare(memory, "Explain random assignment.", concepts=["random assignment"])
    reply = "Random assignment uses chance."
    event = memory.record_event("reader", "study", "reply", {"text": reply})
    StateUpdater(memory).record_presented(result, reply, event)
    assert memory.load_belief(result.request).effective("randomization") == "confused"


def test_substrings_and_presentation_alone_never_become_user_knowledge(memory):
    result = prepare(memory, "Explain the rate and denominator.", concepts=["rate", "denominator"])
    reply = "Generate a denominator from the total."
    event = memory.record_event("reader", "study", "reply", {"text": reply})
    StateUpdater(memory).record_presented(result, reply, event)
    belief = memory.load_belief(result.request)
    assert belief.effective("rate") is None
    assert belief.effective("denominator") == "presented"
    assert prepare(memory, "Explain the denominator.").situation.knowledge == []
    prepare(memory, "I understand the rate.")
    assert prepare(memory, "Generate a report.").situation.knowledge == []


@pytest.mark.parametrize(
    "message",
    [
        "Do I understand randomization?",
        "I understand randomization?",
        "If I understand randomization, can I proceed?",
        "Suppose I understand randomization.",
        "I never said I understand randomization.",
        "My student doesn't understand randomization.",
        "She is confused about randomization.",
    ],
)
def test_questions_hypotheticals_and_third_parties_do_not_supply_knowledge(memory, message):
    result = prepare(memory, message, concepts=["randomization"])
    assert result.belief.matching("understanding") == []
    assert memory.grounding_history("reader", "study") == []


def test_pronoun_requires_a_single_known_referent(memory):
    ambiguous = prepare(memory, "I understand it now.", concepts=["variables", "randomization"])
    assert ambiguous.belief.entries == []
    clear = prepare(memory, "I understand it now.", concepts=["randomization"])
    assert clear.needs.usable_background == ["randomization"]


def test_structured_application_evidence_replaces_same_claim_once_even_on_replay(memory):
    request = TurnRequest(
        user_id="reader",
        project_id="study",
        message="I understand the denominator.",
        updates=[
            StateUpdate(
                category="understanding",
                key="denominator",
                value="applied",
                timescale="project",
                basis="observed",
                application_excerpt="I divided 12 by all 80 tickets due this week.",
            )
        ],
    )
    event = memory.record_event("reader", "study", "request", request.model_dump())
    updater = StateUpdater(memory)
    updater.update(request, event)
    updater.update(request, event)
    (grounding,) = memory.grounding_history("reader", "study", "denominator")
    assert grounding["status"] == "applied"
    assert grounding["evidence_id"] == event


def test_continuation_uses_the_unfinished_action(memory):
    project = ProjectProgress(
        user_id="reader",
        project_id="study",
        stage="Groups assigned",
        goal="Compare outcomes",
        next_action="Read the results file and summarize each group.",
    )
    result = prepare(memory, "Pick up where we left off.", project=project)
    assert result.situation.goal == result.plan.desired_progress["artifact"] == project.next_action
    assert project.stage in result.situation.task_representation
    assert result.plan.question is None


def test_meeting_deadline_temporarily_reduces_the_default_budget(memory):
    prepare(memory, "By default, give detailed answers.")
    rushed = prepare(memory, "The meeting starts in two minutes. Give me one sentence I can read aloud.")
    assert rushed.situation.resources == ["The meeting starts in two minutes"]
    assert rushed.plan.detail_budget == "compact"
    assert prepare(memory, "Compare these options.").plan.detail_budget == "expanded"


def test_unknown_obstacle_produces_a_next_step_without_diagnosing_emotion(memory):
    result = prepare(memory, "I'm stuck. This is too complicated. It's due tomorrow. Run the smallest example.")
    situation = result.situation
    assert situation.appraisal.obstructed_goal == "Run the smallest example"
    assert situation.appraisal.expressed_affect == ""
    assert situation.hypothesis_observations[0]["status"] == "unknown"
    assert "resolve_stated_obstacle" in result.plan.content_actions
    assert "execute_task" in result.plan.content_actions
    assert result.plan.question is None
    assert not result.belief.entries


def test_expressed_frustration_is_used_locally(memory):
    result = prepare(memory, "I'm frustrated. I cannot proceed.")
    assert result.plan.support_mode == "support"
    assert result.situation.appraisal.expressed_affect == "I'm frustrated"
    assert result.situation.appraisal.perceived_control == "I cannot proceed"
    assert "offer_manageable_next_step" in result.plan.content_actions
    assert not result.belief.entries


def test_one_material_question_keeps_independent_work_and_respects_an_answer(memory):
    project = ProjectProgress(
        user_id="reader", project_id="study", open_loops=["Team or individual allocation is undecided."]
    )
    result = prepare(memory, "Implement random assignment.", project=project)
    assert result.plan.initiative == "clarify"
    assert "individually" in result.plan.question and "team" in result.plan.question
    assert "complete_independent_work" in result.plan.content_actions
    assert result.plan.independent_work
    question = prepare(memory, "Should we use team allocation?", project=project)
    assert question.plan.initiative == "clarify"
    resolved = prepare(memory, "Use team allocation and implement the workflow.", project=project)
    assert resolved.plan.question is None
    assert resolved.plan.initiative == "proceed"


def test_local_situation_only_uses_evidence_from_this_user_and_project(memory):
    result = prepare(memory, "Build an import script.")
    situation = interpret_situation(
        result.request,
        result.belief,
        evidence=[
            {"id": "other-user", "user_id": "writer", "project_id": "study"},
            {"id": "other-project", "user_id": "reader", "project_id": "private"},
            {"id": "relevant", "user_id": "reader", "project_id": "study"},
        ],
    )
    assert situation.evidence_refs == ["request:" + result.request.turn_id, "relevant"]
    with pytest.raises(ValueError, match="current user and project"):
        interpret_situation(
            result.request, result.belief, ProjectProgress(user_id="writer", project_id="study")
        )
