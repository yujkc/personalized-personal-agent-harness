"""The planner uses the host protocol directly, without installing a host SDK."""

import asyncio
import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pa_harness.engine import Harness
from pa_harness.models import TurnRequest
from pa_harness.planner import PlannerProviderFailed, PlannerReferenceRepairFailed, SemanticPlanner
from pa_harness.store import EvidenceMemory

pytestmark = pytest.mark.asyncio


def runtime(*responses):
    return SimpleNamespace(
        model="selected-model",
        provider=SimpleNamespace(chat=AsyncMock(side_effect=responses)),
        generation=SimpleNamespace(max_tokens=900, temperature=0.2, reasoning_effort="low"),
    )


def candidate(reference):
    body = {
        "situation": {"goal": "Compare the options"},
        "needs": {"task_goal": "Compare the options", "support_mode": "decision"},
        "plan": {
            "task_goal": "Compare the options", "support_mode": "decision",
            "structure": "conclusion_first", "evidence_refs": [reference],
        },
    }
    return SimpleNamespace(
        content=json.dumps(body), finish_reason="stop", tool_calls=[],
        usage={"input_tokens": 20, "output_tokens": 10, "diagnostic": "provider detail"},
    )


@pytest.fixture
def turn(tmp_path):
    with closing(EvidenceMemory(tmp_path / "test.sqlite3")) as store:
        harness = Harness(store)
        prepared = harness.prepare(TurnRequest(user_id="example", message="Compare these options."))
        inputs = harness.planner_input(prepared)
        yield harness, prepared, inputs
        harness.discard_reference_contract(prepared)


async def test_correction_preserves_input_and_does_not_echo_a_rejected_reference(turn):
    harness, prepared, inputs = turn
    host = runtime(candidate("untrusted text"), candidate(inputs["request_evidence_id"]))
    audit = []
    result = await SemanticPlanner(max_output_tokens=500).plan_grounded(
        host, inputs, validate=harness.reference_validator(prepared), audit=audit.append,
    )
    first, second = (call.kwargs for call in host.provider.chat.await_args_list)
    assert first["messages"][1] == second["messages"][1]
    assert first["model"] == "selected-model"
    assert first["max_tokens"] == 500
    assert first["tools"] == second["tools"] == []
    assert [event["status"] for event in audit] == ["reference_rejected", "accepted"]
    assert "untrusted text" not in json.dumps([second, audit])
    assert "provider detail" not in json.dumps(audit)
    assert result.resolution.reason == "reference_repaired"
    assert result.resolution.usage["input_tokens"] == 40
    applied = harness.apply_interpretation(prepared, result.output)
    assert applied.plan.evidence_refs == [inputs["request_evidence_id"]]


async def test_two_invalid_proposals_leave_the_local_plan_intact(turn):
    harness, prepared, inputs = turn
    host = runtime(candidate("unknown-a"), candidate("unknown-b"))
    audit = []
    result = await SemanticPlanner().plan_grounded(
        host, inputs, validate=harness.reference_validator(prepared), audit=audit.append,
    )
    assert result.output is None and result.resolution.abstained
    assert result.resolution.semantic_updates_skipped
    assert prepared.plan.model_dump(mode="json") == inputs["local_plan"]
    assert host.provider.chat.await_count == 2
    assert audit[-1]["resolution"] == "reference_abstention"


async def test_failed_correction_is_distinct_from_a_bad_citation(turn):
    harness, prepared, inputs = turn
    host = runtime(candidate("unknown"), ConnectionError("provider detail"))
    audit = []
    with pytest.raises(PlannerReferenceRepairFailed) as error:
        await SemanticPlanner().plan_grounded(
            host, inputs, validate=harness.reference_validator(prepared), audit=audit.append,
        )
    assert error.value.reason == "correction_provider_exception:ConnectionError"
    assert len(audit) == 2 and "provider detail" not in json.dumps(audit)


@pytest.mark.parametrize("error", [PlannerProviderFailed("access denied"), asyncio.CancelledError()])
async def test_provider_rejection_and_cancellation_stop_immediately(turn, error):
    harness, prepared, inputs = turn
    host = runtime(error)
    audit = []
    with pytest.raises(type(error)):
        await SemanticPlanner().plan_grounded(
            host, inputs, validate=harness.reference_validator(prepared), audit=audit.append,
        )
    assert len(audit) == 1 and audit[0]["semantic_updates_skipped"]
    assert host.provider.chat.await_count == 1


async def test_no_candidate_on_malformed_response_or_tool_request():
    malformed = candidate("unused")
    malformed.content = "bad JSON"
    tool_request = candidate("unused")
    tool_request.tool_calls = [{"name": "unused"}]
    for response, reason in [(malformed, "invalid_output"), (tool_request, "unexpected_tool_calls")]:
        result = await SemanticPlanner().plan(runtime(response), {})
        assert result.output is None and result.resolution.reason == reason
        assert result.resolution.usage == {"input_tokens": 20, "output_tokens": 10}
