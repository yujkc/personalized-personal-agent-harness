"""Input identity, semantic continuation and public delivery event contracts."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pa_harness.models import InteractionRecord, PreparedTurn, new_id

DeliveryMode = Literal["stream_final", "buffer_final"]


class InputIdentity(BaseModel):
    request_id: str
    input_revision: int = 0
    session_generation: str | None = None
    input_digest: str
    message_id: str | None = None

    @classmethod
    def from_text(cls, request_id: str, text: str, **kwargs: Any) -> InputIdentity:
        return cls(request_id=request_id, input_digest=hashlib.sha256(text.encode()).hexdigest(), **kwargs)


class ContinuationContract(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_id: str = Field(default_factory=new_id)
    source_request_id: str
    goal: str
    phase: str = ""
    completed_actions: list[str] = Field(default_factory=list)
    previous_actions: list[str] = Field(default_factory=list)
    next_action: str = Field(min_length=1)
    expected_inputs: list[Literal["continue", "confirm"]] = Field(default_factory=lambda: ["continue"])
    project_version: int
    claim_versions: dict[str, int]
    session_generation: str | None = None
    invalidation_events: list[str] = Field(default_factory=lambda: [
        "new_constraint", "new_artifact", "stage_change", "correction", "claim_change",
    ])
    consumed_by: str | None = None


@dataclass
class PersonalStreamEvent:
    type: str
    request_id: str
    delta: str = ""
    content: str = ""
    record: InteractionRecord | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalized(text: str) -> str:
    return re.sub(r"[\s.!?,:;]+", "", text.casefold())


def claim_versions(prepared: PreparedTurn) -> dict[str, int]:
    # Turn-local resource hypotheses are refreshed by preparation; durable
    # dependencies must not silently change underneath a cached semantic plan.
    return {entry.entry_id: entry.version
            for entry in prepared.belief.entries if entry.timescale != "turn"}


def continuation_matches(contract: ContinuationContract, prepared: PreparedTurn,
                         session_generation: str | None) -> bool:
    request = prepared.request
    if (contract.consumed_by or request.updates or request.project_update is not None
            or request.concepts or request.context):
        return False
    if request.mode is not None or request.max_chars is not None:
        return False
    text = normalized(request.message)
    expected = set()
    if "continue" in contract.expected_inputs:
        expected.update({"continue", "goon", "next"})
    if "confirm" in contract.expected_inputs:
        expected.update({"yes", "ok", "okay"})
    if text not in expected or contract.session_generation != session_generation:
        return False
    if contract.project_version != (prepared.project.version if prepared.project else 0):
        return False
    if contract.claim_versions != claim_versions(prepared):
        return False
    completed = [*contract.completed_actions, *contract.previous_actions,
                 *(prepared.project.completed_steps if prepared.project else [])]
    return normalized(contract.next_action) not in {normalized(action) for action in completed}
