"""Run the optional SDK, session store, and tool loop with a scripted provider."""

import asyncio
import json
from contextlib import closing
from typing import ClassVar

import pytest
import pytest_asyncio

from pa_harness.engine import Harness
from pa_harness.store import EvidenceMemory

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def host(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    pytest.importorskip("nanobot")

    import tiktoken
    from nanobot import Nanobot
    from nanobot.agent.context import ContextBuilder
    from nanobot.agent.loop import AgentLoop
    from nanobot.agent.model_runtime import ModelRuntimeResolver
    from nanobot.agent.tools.base import Tool
    from nanobot.agent.tools.registry import ToolRegistry
    from nanobot.bus.queue import MessageBus
    from nanobot.config.network import NetworkConfig
    from nanobot.config.schema import AgentDefaults, ToolsConfig
    from nanobot.llm_usage import service
    from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
    from nanobot.session.manager import SessionManager
    from nanobot.utils import token_encoding

    from pa_harness.adapter import PersonalNanobot

    # Poll worker completions even in offline test environments that disable
    # the event loop's wakeup socket. The function-scoped loop owns the timer.
    loop = asyncio.get_running_loop()

    def tick():
        loop.call_later(0.01, tick)

    tick()

    # Never fetch a tokenizer vocabulary or discover third-party tool plugins.
    encoding = tiktoken.Encoding(
        name="offline-bytes", pat_str=r"(?s).",
        mergeable_ranks={bytes([value]): value for value in range(256)}, special_tokens={},
    )
    monkeypatch.setattr(token_encoding, "_encoding", encoding)
    monkeypatch.setattr("nanobot.agent.tools.loader.entry_points", lambda **kwargs: ())
    monkeypatch.setattr(service, "_STORES", {})

    class OfflineProvider(LLMProvider):
        def __init__(self):
            super().__init__(provider_name="offline")
            self.calls = []
            self.responses = []

        def get_default_model(self):
            return "test-model"

        async def chat(self, messages, tools=None, **kwargs):
            self.calls.append({"messages": messages, "tools": tools})
            return self.responses.pop(0)

    class Counter(Tool):
        name = "increment"
        description = "Increment the local test counter."
        parameters: ClassVar[dict] = {"type": "object", "properties": {}}
        count = 0

        async def execute(self, **kwargs):
            self.count += 1
            return f"Count is {self.count}."

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    settings = AgentDefaults(
        workspace=str(workspace), timezone="UTC", session_ttl_minutes=0,
        idle_compact_check_interval_seconds=0, langfuse_enabled=False,
    )
    provider, counter, tools = OfflineProvider(), Counter(), ToolRegistry()
    tools.register(counter)
    bot = Nanobot(AgentLoop(
        bus=MessageBus(), settings=settings, tool_registry=tools,
        runtime_resolver=ModelRuntimeResolver.from_provider(
            provider, model=provider.get_default_model(), context_window_tokens=settings.context_window_tokens,
        ),
        context_builder=ContextBuilder(workspace, timezone="UTC"),
        session_manager=SessionManager(workspace), tools_config=ToolsConfig(), network_config=NetworkConfig(),
    ))

    def connect(*responses, planner="local"):
        provider.responses = [
            LLMResponse(content=None, tool_calls=[ToolCallRequest(id="count", name=counter.name, arguments={})])
            if item is counter else LLMResponse(content=item)
            for item in responses
        ]
        return PersonalNanobot(bot, Harness(store), "example", planner=planner)

    with closing(EvidenceMemory(tmp_path / "test.sqlite3")) as store:
        yield connect, provider, counter
    for usage_store in service._STORES.values():
        usage_store.close()


async def test_repair_and_recovery_never_repeat_a_tool(host):
    connect, provider, counter = host
    draft = " ".join(["The counter was incremented."] * 8)
    message = "Increment the counter once."
    async with connect(counter, draft, "Count is 1.") as agent:
        record = await agent.run(message, request_id="counter-request", max_chars=80)
        assert record.draft == draft and record.reply == "Count is 1."
        assert record.host_metadata["host_turn_persisted"]
        assert record.prepared.plan.plan_id in json.dumps(provider.calls[0]["messages"])
        assert provider.calls[2]["tools"] == []
        snapshot = await agent.bot.sessions.get(agent.session_key())
        assert snapshot.messages[-1]["content"].endswith(record.reply)
        assert snapshot.messages[-1]["replaces_record_id"] == record.record_id
        recovered = await agent.recover(record.record_id)
        repeated = await agent.run(message, request_id=record.record_id, max_chars=80)
        assert record.reply == recovered.reply == repeated.reply
        assert counter.count == 1 and len(provider.calls) == 3


async def test_invalid_citations_fall_back_to_the_local_plan_before_delivery(host):
    connect, provider, _ = host
    invalid = json.dumps({
        "situation": {"goal": "Pick a chart"},
        "needs": {"task_goal": "Pick a chart", "support_mode": "decision"},
        "plan": {
            "task_goal": "Pick a chart", "support_mode": "decision",
            "structure": "direct", "evidence_refs": ["unknown"],
        },
    })
    async with connect(invalid, invalid, "Use a line chart.", planner="semantic") as agent:
        record = await agent.run("Which chart shows a trend?")
        assert record.prepared.planning.abstained
        assert record.reply == "Use a line chart."
        assert len(provider.calls) == 3
        assert all(call["tools"] == [] for call in provider.calls[:2])
