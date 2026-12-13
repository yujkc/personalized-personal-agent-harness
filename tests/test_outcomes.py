"""Keep feedback tied to the delivered reply and to the outcome it supports."""

import pytest

from pa_harness.engine import Harness
from pa_harness.models import FeedbackRequest, TurnRequest
from pa_harness.outcomes import OutcomeObservation
from pa_harness.store import EvidenceMemory


@pytest.fixture
def harness():
    with EvidenceMemory(":memory:") as store:
        yield Harness(store)


@pytest.fixture
def prepared(harness):
    request = TurnRequest(
        user_id="reader", project_id="reports", message="Why do we divide by 80?", mode="learning"
    )
    turn = harness.prepare(request)
    turn.plan.expected_observation = ["Choose the denominator for another week."]
    return turn


@pytest.fixture
def record(harness, prepared):
    return harness.finish(
        prepared,
        draft="The answer is 15%.",
        reply="Count the 80 tickets due this week. Of those, 12 are overdue.",
        revision_count=1,
    )


def test_feedback_preserves_distinct_dimensions_and_replay_is_idempotent(harness, record):
    feedback = FeedbackRequest(
        user_id="reader",
        record_id=record.record_id,
        text="I understand now. Finding the answer took a while.",
        outcome={"understanding": "understood", "user_burden": "high"},
    )
    diagnosis = harness.feedback(feedback)
    assert harness.feedback(feedback) == diagnosis

    observations = harness.outcomes.for_record("reader", "reports", record.record_id)
    assert len(observations) == 2
    by_dimension = {row["observation"]["dimension"]: row["observation"] for row in observations}
    assert set(by_dimension) == {"understanding", "user_burden"}
    assert by_dimension["understanding"]["user_evidence"] == "reported"
    assert by_dimension["user_burden"]["value"] == "high"
    assert all(row["delivered_reply"] == record.reply for row in observations)
    assert harness.outcomes.experience("reader", "reports", "learning") == []

    (experience,) = harness.store.consolidate_experience("reader", "reports")
    assert experience["version"] == 1
    assert experience["actual_reply"] == record.reply
    assert experience["evidence_root_refs"] == [f"feedback:{feedback.feedback_id}"]


def test_tool_success_records_an_artifact_without_establishing_understanding(harness):
    request = TurnRequest(user_id="reader", project_id="reports", message="Save the report.", mode="execution")
    tool = {"name": "write_file", "status": "success", "arguments": {"path": "report.csv"}}
    record = harness.finish(harness.prepare(request), "Saved.", host_metadata={"tool_results": [tool]})
    assert harness.store.load_project("reader", "reports").artifacts == ["report.csv"]
    assert record.user_outcome == "unknown"

    ref = f"tool:{record.record_id}:0"
    observation = OutcomeObservation(dimension="understanding", value="understood", evidence_refs=[ref])
    with pytest.raises(ValueError, match="User outcomes"):
        harness.outcomes.observe(record, observation, event_id="unsupported", allowed_refs={ref})
    assert harness.outcomes.for_record("reader", "reports", record.record_id) == []


@pytest.mark.parametrize(
    "excerpt, kind, reason",
    [
        ("I understand.", "reported", "Reported understanding"),
        ("I understand.", "application", "acknowledgement"),
        ("5 of 50 is 10%.", "application", "cited user excerpt"),
    ],
)
def test_independent_application_requires_an_actual_demonstration(harness, record, excerpt, kind, reason):
    ref = harness.store.record_event("reader", "reports", "feedback", {"text": "I understand."})
    observation = OutcomeObservation(
        dimension="understanding",
        value="applied",
        evidence_refs=[ref],
        user_excerpt=excerpt,
        user_evidence=kind,
    )
    with pytest.raises(ValueError, match=reason):
        harness.outcomes.observe(record, observation, event_id="unsupported", allowed_refs={ref})
    assert harness.store.get_event("reader", "unsupported") is None


def test_later_application_is_counted_once_even_with_an_extra_assistant_citation(harness, record):
    application = "This week, 5 of the 50 tickets are overdue, so the rate is 10%."
    ref = harness.store.record_event("reader", "reports", "request", {"message": application})
    observation = OutcomeObservation(
        dimension="understanding",
        value="applied",
        polarity="positive",
        evidence_refs=[ref],
        user_excerpt=application,
        user_evidence="application",
        observed_actions=["Identify the group before dividing"],
        delivery_excerpt="Count the 80 tickets due this week.",
        expected_observation_index=0,
    )
    harness.outcomes.observe(record, observation, event_id="first", allowed_refs={ref})
    (observed,) = harness.outcomes.for_record("reader", "reports", record.record_id)
    assert observed["expected_observation"] == record.expected_observation[0]
    assert observed["attribution"] == "observed_association_not_causal"

    refs = [ref, f"interaction:{record.record_id}"]
    repeated = observation.model_copy(update={"evidence_refs": refs})
    harness.outcomes.observe(record, repeated, event_id="second", allowed_refs=set(refs))
    (effect,) = harness.outcomes.experience("reader", "reports", "learning")
    assert effect["positive"] == 1
    assert effect["dimension"] == "understanding"
    assert effect["evidence_refs"] == ["first"]
    assert harness.outcomes.experience("reader", "reports", "review") == []
    assert harness.outcomes.experience("reader", "research", "learning") == []
    assert harness.outcomes.experience("editor", "reports", "learning") == []


@pytest.mark.parametrize(
    "status, excerpt, reason",
    [
        ("completed", "The answer is 15%.", "actual delivery"),
        ("completed", "Formatted report", "actual delivery"),
        ("partial", "Count the tickets.", "Incomplete execution"),
    ],
)
def test_action_attribution_excludes_drafts_failed_tools_and_partial_replies(
    harness, prepared, status, excerpt, reason
):
    record = harness.finish(
        prepared,
        draft="The answer is 15%.",
        reply="Count the tickets.",
        status=status,
        host_metadata={"tool_results": [{"status": "failed", "result": "Formatted report"}]},
    )
    ref = harness.store.record_event("reader", "reports", "feedback", {"text": "That helped."})
    observation = OutcomeObservation(
        dimension="personal_fit",
        value="helpful",
        evidence_refs=[ref],
        observed_actions=["Explain the count"],
        delivery_excerpt=excerpt,
    )
    with pytest.raises(ValueError, match=reason):
        harness.outcomes.observe(record, observation, event_id="unsupported", allowed_refs={ref})
    assert harness.outcomes.experience("reader", "reports", "learning") == []


def test_outcome_sources_must_be_supplied_and_belong_to_the_same_project(harness, record):
    foreign = harness.store.record_event("reader", "research", "feedback", {"text": "Looks good."})
    observation = OutcomeObservation(dimension="task_quality", value="good", evidence_refs=[foreign])
    with pytest.raises(ValueError, match="outside the supplied observation"):
        harness.outcomes.observe(record, observation, event_id="unsupported", allowed_refs=set())
    with pytest.raises(ValueError, match="project"):
        harness.outcomes.observe(record, observation, event_id="unsupported", allowed_refs={foreign})
    assert harness.outcomes.for_record("reader", "reports", record.record_id) == []
