"""Exercise delivery with a temporary workspace and a scripted reviewer."""

import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pa_harness.delivery import DeliveryController
from pa_harness.engine import Harness
from pa_harness.models import TurnRequest
from pa_harness.store import EvidenceMemory

pytestmark = pytest.mark.asyncio


@pytest.fixture
def prepared(tmp_path):
    with closing(EvidenceMemory(tmp_path / "test.sqlite3")) as store:
        return Harness(store).prepare(TurnRequest(user_id="example", message="Summarize the plan."))


def reviewer(content):
    response = SimpleNamespace(content=content, finish_reason="stop", tool_calls=[], usage=None)
    return SimpleNamespace(
        model="selected-model",
        provider=SimpleNamespace(chat=AsyncMock(return_value=response)),
        generation=SimpleNamespace(max_tokens=900, temperature=0.2, reasoning_effort=None),
    )


async def test_soft_budget_and_missing_artifact_do_not_trigger_a_rewrite(prepared, tmp_path):
    host = reviewer("unused")
    draft = "A detailed plan. " * 200
    prepared.plan.hard_max_chars = False
    controller = DeliveryController()
    result = await controller.evaluate(prepared, draft, host)
    assert result.reply == draft and result.check.passed
    prepared.plan.constraints.artifact_paths = ["summary.csv"]
    result = await controller.evaluate(prepared, draft, host, {"workspace": tmp_path})
    assert result.check.violations == ["missing_artifact"]
    assert result.diagnostics["task_followup_required"] == "missing_artifact"
    host.provider.chat.assert_not_awaited()


async def test_format_violation_gets_one_tool_free_revision_and_a_fresh_check(prepared):
    prepared.plan.constraints.format = "json"
    host = reviewer('{"step":"collect data"}')
    result = await DeliveryController().evaluate(prepared, "Collect data.", host)
    assert result.revision_count == 1 and result.check.passed
    assert json.loads(result.reply)["step"] == "collect data"
    host.provider.chat.assert_awaited_once()
    assert host.provider.chat.await_args.kwargs["tools"] == []


async def test_streamed_delivery_cannot_be_rewritten_or_prove_a_failed_action(prepared):
    prepared.plan.content_review_required = True
    draft = "Saved the chart."
    host = reviewer(json.dumps({
        "observations": [
            {"requirement": "Save chart", "target": "execution", "status": "met", "evidence": draft},
            {"requirement": "Explain the colors", "status": "met", "evidence": "Blue means low."},
        ],
        "revised_reply": "An alternate answer.",
    }))
    result = await DeliveryController().evaluate(
        prepared, draft, host,
        {"tool_results": [{"status": "failed", "result": "No chart saved."}]},
        allow_repair=False,
    )
    assert result.reply == draft and result.revision_count == 0
    observations = result.check.realized_strategy["content_observations"]
    assert [item["status"] for item in observations] == ["missing", "uncertain"]
    assert "content_requirement_missing" in result.check.violations


async def test_malformed_review_keeps_the_original_reply(prepared):
    prepared.plan.content_review_required = True
    result = await DeliveryController().evaluate(prepared, "The draft.", reviewer("invalid JSON"))
    assert result.reply == "The draft." and result.revision_count == 0
    assert result.check.semantic_status == "not_checked"
    assert result.diagnostics["review_status"] == "degraded"
