"""Evidence, preference revisions and retrieval with an in-memory SQLite store."""

import pytest

from pa_harness.models import StateUpdate, TurnRequest
from pa_harness.store import EvidenceMemory


@pytest.fixture
def memory():
    with EvidenceMemory(":memory:") as store:
        yield store


def turn(message, *, project="reports", user="reader", **kwargs):
    return TurnRequest(user_id=user, project_id=project, message=message, **kwargs)


def record_request(memory, request):
    return memory.record_event(
        request.user_id, request.project_id, "request", request.model_dump(), f"request:{request.turn_id}"
    )


def review_order(value, *, timescale="persistent", **kwargs):
    return StateUpdate(
        category="preference", key="structure", value=value, timescale=timescale, condition="review", **kwargs
    )


def test_summaries_share_one_observation_and_cannot_make_it_stronger_or_more_recent(memory):
    request = turn("In reviews, show evidence first.")
    original = record_request(memory, request)
    first = memory.upsert_state(request, review_order("evidence_first"), original)

    summary = original
    for n in range(3):
        summary = memory.record_event(
            "reader",
            "reports",
            "summary",
            {"text": f"Review preference, summary {n}"},
            source_refs=[summary, original],
        )
        revision = memory.upsert_state(
            request, review_order("evidence_first", support_strength="strong"), summary
        )
        assert revision.evidence_root_refs == [original]
        assert revision.support_strength == first.support_strength == "weak"
        assert revision.last_observed_at == memory.get_event("reader", original)["created_at"]

    confirmation = turn("Yes, keep leading with evidence in reviews.")
    independent = record_request(memory, confirmation)
    stronger = memory.upsert_state(
        confirmation, review_order("evidence_first", support_strength="strong"), independent
    )
    assert stronger.evidence_root_refs == [original, independent]
    assert stronger.support_strength == "strong"


def test_turn_overrides_project_then_expires_without_changing_personal_preference(memory):
    personal = turn("Lead with evidence in reviews.")
    project = turn("In this project, start each review with the conclusion.")
    rushed = turn("Just answer directly this time.")
    for request, order, scope in [
        (personal, "evidence_first", "persistent"),
        (project, "conclusion_first", "project"),
        (rushed, "direct", "turn"),
    ]:
        memory.upsert_state(request, review_order(order, timescale=scope), record_request(memory, request))

    assert memory.load_belief(rushed).effective("structure", "review") == "direct"
    next_review = memory.load_belief(turn("Review another proposal."))
    assert next_review.effective("structure", "review") == "conclusion_first"
    assert next_review.effective("structure", "learning") is None
    elsewhere = memory.load_belief(turn("Review this.", project="research"))
    assert elsewhere.effective("structure", "review") == "evidence_first"
    assert memory.load_belief(turn("Review this.", user="editor")).entries == []


def test_retraction_keeps_history_and_replaying_an_old_request_cannot_revive_it(memory):
    first = turn("Lead with evidence in reviews.")
    original = review_order("evidence_first", base_version=0)
    ref = record_request(memory, first)
    v1 = memory.upsert_state(first, original, ref)

    correction = turn("Start reviews with the conclusion from now on.")
    v2 = memory.upsert_state(
        correction, review_order("conclusion_first", base_version=1), record_request(memory, correction)
    )
    stale = turn("Outdated edit")
    with pytest.raises(ValueError, match="version conflict"):
        memory.upsert_state(stale, review_order("steps", base_version=1), record_request(memory, stale))
    assert memory.load_belief(stale).effective("structure", "review") == "conclusion_first"

    withdrawal = turn("Drop the rule about review order.")
    v3 = memory.upsert_state(
        withdrawal,
        review_order("conclusion_first", lifecycle="retracted", base_version=2),
        record_request(memory, withdrawal),
    )
    assert (v2.revision_of, v3.revision_of) == (v1.entry_id, v2.entry_id)
    assert memory.upsert_state(first, original, ref).entry_id == v1.entry_id
    query = turn("Lead with evidence in reviews.")
    assert memory.load_belief(query).effective("structure", "review") is None
    history = memory.state_history(query, "structure")
    assert [(e.version, e.lifecycle) for e in history] == [
        (1, "superseded"),
        (2, "superseded"),
        (3, "retracted"),
    ]
    # The original words can still match a search after withdrawal.
    hits = memory.retrieve_context(query, "review")
    assert any(hit["evidence_id"] == ref for hit in hits)
    assert all(hit["kind"] != "state" for hit in hits)


@pytest.mark.parametrize("user, project", [("editor", "reports"), ("reader", "research")])
def test_foreign_evidence_cannot_be_used_as_a_source_for_a_local_update(memory, user, project):
    foreign = record_request(memory, turn("Outside the current scope", user=user, project=project))
    local = turn("Review the proposal.")
    local_ref = record_request(memory, local)
    with pytest.raises(ValueError):
        memory.record_event("reader", "reports", "summary", {}, "invalid", source_refs=[foreign])
    assert memory.get_event("reader", "invalid") is None
    with pytest.raises(ValueError):
        memory.upsert_state(local, review_order("evidence_first", evidence_refs=[foreign]), local_ref)
    assert memory.state_history(local) == []


def test_cross_project_recall_shares_only_matching_personal_preferences(memory):
    source = turn("For the Cedar proposal, put evidence first in technical reviews.")
    update = review_order("evidence_first", conditions={"audience": "technical"})
    entry = memory.upsert_state(source, update, record_request(memory, source))

    query = turn("Review the Cedar proposal.", project="research")
    assert memory.retrieve_context(query, "review") == []
    context = {"audience": "technical"}
    assert memory.retrieve_context(query, "learning", context=context) == []
    (hit,) = memory.retrieve_context(query, "review", context=context)
    assert hit["entry_id"] == entry.entry_id
    assert hit["kind"] == "state"
    assert "Cedar" not in hit["content"]


def test_understanding_is_specific_to_a_task_and_repeated_summaries_do_not_count_twice(memory):
    tickets = turn("For 5 late tickets out of 50, I get 10%.")
    original = record_request(memory, tickets)
    summary = memory.record_event("reader", "reports", "summary", {}, source_refs=[original])
    for ref in (original, summary):
        memory.record_grounding(
            tickets, "denominator", "applied", ref, task_scope="tickets", application_content=tickets.message
        )
    refunds = turn("Which denominator do we use for refunds?")
    memory.record_grounding(
        refunds, "denominator", "confused", record_request(memory, refunds), task_scope="refunds"
    )
    events = memory.grounding_history("reader", "reports", "denominator")
    assert [(e["task_scope"], e["status"]) for e in events] == [("tickets", "applied"), ("refunds", "confused")]
    query = turn("Explain the denominator.", context={"task_scope": "refunds"})
    hits = memory.retrieve_context(query, "learning")
    assert [hit["status"] for hit in hits if hit["kind"] == "grounding"] == ["confused"]


class TopicEncoder:
    """Give two predefined phrases the same direction without using a model."""

    model_id = "synthetic-topics"

    def encode(self, texts):
        return [[2.0, 0.0] if "overdue" in text or "missed deadlines" in text else [0.0, 1.0] for text in texts]


def test_semantic_recall_finds_a_late_passage_and_excludes_other_owners():
    with EvidenceMemory(":memory:", encoder=TopicEncoder()) as memory:
        note = "Routine notes. " * 200 + "Count all missed deadlines."
        ref = record_request(memory, turn(note))
        record_request(memory, turn(note, user="editor"))
        record_request(memory, turn(note, project="research"))
        record_request(memory, turn("Annual budget changes."))
        (hit,) = memory.retrieve_context(turn("Which tickets were overdue?"), "learning")
        assert hit["evidence_id"] == ref
        assert hit["lexical_score"] == 0
        assert hit["semantic_score"] == pytest.approx(1.0)
        assert "missed deadlines" in hit["content"]
        assert memory.retrieval_status["status"] == "semantic"


class UnavailableEncoder:
    model_id = "unavailable"

    def encode(self, texts):
        raise RuntimeError("Encoder unavailable")


@pytest.mark.parametrize("encoder", [None, UnavailableEncoder()], ids=["unconfigured", "failed"])
def test_lexical_fallback_is_visible_and_can_return_an_empty_result(encoder):
    with EvidenceMemory(":memory:", encoder=encoder) as memory:
        ref = record_request(memory, turn("Count overdue tickets."))
        (hit,) = memory.retrieve_context(turn("How many tickets?"), "learning")
        assert hit["evidence_id"] == ref
        assert hit["lexical_score"] > 0
        assert hit["semantic_score"] is None
        assert "degraded" in hit["retrieval_method"]
        assert memory.retrieval_status["status"] == "degraded"
        assert memory.retrieval_status["reason"]
        assert memory.retrieve_context(turn("Calculate the annual budget."), "learning") == []
