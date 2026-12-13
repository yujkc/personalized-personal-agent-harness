"""Delayed, multidimensional observations tied to actual delivered support."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import Field

from pa_harness.models import Contract, InteractionRecord
from pa_harness.store import EvidenceMemory


class OutcomeObservation(Contract):
    dimension: Literal["task_quality", "task_completion", "understanding", "user_burden", "personal_fit", "action_effect"]
    value: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)
    polarity: Literal["positive", "negative", "unknown"] = "unknown"
    observed_actions: list[str] = Field(default_factory=list)
    delivery_excerpt: str = ""
    user_excerpt: str = ""
    user_evidence: Literal["unknown", "reported", "application"] = "unknown"
    expected_observation_index: int | None = Field(default=None, ge=0)


class OutcomeUpdater:
    def __init__(self, store: EvidenceMemory) -> None:
        self.store = store

    def observe(self, record: InteractionRecord, observation: OutcomeObservation, *, event_id: str,
                allowed_refs: set[str]) -> str:
        req = record.prepared.request
        if not set(observation.evidence_refs).issubset(allowed_refs):
            raise ValueError("Outcome cited evidence outside the supplied observation")
        sources = [self.store.get_event(req.user_id, ref) for ref in observation.evidence_refs]
        if any(source is None or source["project_id"] != req.project_id for source in sources):
            raise ValueError("Outcome sources must belong to the interaction's project")
        if observation.dimension in {"understanding", "user_burden", "personal_fit"} and not any(
            source["kind"] in {"request", "feedback", "user_observation"} for source in sources
        ):
            raise ValueError("User outcomes require user or independently observed evidence")
        if observation.dimension == "understanding":
            applied = observation.value.casefold() in {"applied", "independent application"}
            if applied or observation.polarity == "positive" or observation.user_evidence == "application":
                user_texts = [str(source["payload"].get(key, "")) for source in sources
                              if source["kind"] in {"request", "feedback", "user_observation"}
                              for key in ("message", "text", "content")]
                excerpt = observation.user_excerpt.strip()
                if (not excerpt or not any(excerpt in text for text in user_texts)
                        or observation.user_evidence == "unknown"):
                    raise ValueError("Understanding outcome requires a cited user excerpt and evidence kind")
                if applied and observation.user_evidence != "application":
                    raise ValueError("Reported understanding is not independent application")
                if observation.user_evidence == "application" and excerpt.casefold().strip(".! ") in {
                    "continue", "ok", "yes", "understood", "i understand",
                }:
                    raise ValueError("An acknowledgement is not evidence of user application")
        index = observation.expected_observation_index
        if index is not None and index >= len(record.expected_observation):
            raise ValueError("Unknown expected observation")
        excerpt = observation.delivery_excerpt.strip()
        actual_text = record.reply + "\n" + "\n".join(
            str(tool.get("result", "")) for tool in record.host_metadata.get("tool_results", [])
            if tool.get("status") in {"success", "completed", "ok"}
        )
        if observation.observed_actions and (not excerpt or excerpt not in actual_text):
            raise ValueError("Action attribution requires an excerpt from the actual delivery")
        if record.status != "completed" and observation.observed_actions:
            raise ValueError("Incomplete execution cannot establish a delivered support strategy")
        payload = {
            "record_id": record.record_id, "mode": record.prepared.needs.support_mode,
            "observation": observation.model_dump(),
            "expected_observation": (record.expected_observation[observation.expected_observation_index]
                                     if observation.expected_observation_index is not None else None),
            "source_evidence_refs": observation.evidence_refs,
            "delivered_reply": record.reply[:6000],
            "attribution": "observed_association_not_causal",
        }
        return self.store.record_event(req.user_id, req.project_id, "outcome_observation", payload, event_id)

    def for_record(self, user_id: str, project_id: str, record_id: str) -> list[dict[str, Any]]:
        with self.store._lock:
            rows = self.store._db.execute(
                "SELECT id,payload FROM evidence WHERE user_id=? AND project_id=? AND kind='outcome_observation' ORDER BY created_at,id",
                (user_id, project_id),
            ).fetchall()
        return [{"evidence_id": row["id"], **body} for row in rows
                if (body := json.loads(row["payload"])).get("record_id") == record_id]

    def experience(self, user_id: str, project_id: str, mode: str) -> list[dict[str, Any]]:
        """Aggregate project-scoped actions; reusable personal claims are separate."""
        with self.store._lock:
            rows = self.store._db.execute(
                "SELECT id,payload FROM evidence WHERE user_id=? AND project_id=? AND kind='outcome_observation' ORDER BY created_at,id",
                (user_id, project_id),
            ).fetchall()
        result: dict[tuple[str, str], dict[str, Any]] = {}
        seen: set[tuple[str, str, str]] = set()
        for row in rows:
            body = json.loads(row["payload"])
            if body["mode"] != mode:
                continue
            observation = body["observation"]
            for action in observation["observed_actions"]:
                key = (action, observation["dimension"])
                # Multiple analyses of one user event are one observation, not
                # extra reward. Source aliases are resolved by the memory owner.
                refs = observation["evidence_refs"]
                kinds = {"request", "feedback", "user_observation", "application_result"}
                if observation["dimension"] in {"task_quality", "task_completion"}:
                    kinds.update({"tool_result", "independent_result"})
                root_refs = [ref for ref in self.store.evidence_roots(user_id, refs)
                             if (event := self.store.get_event(user_id, ref)) is not None
                             and event["kind"] in kinds]
                # An extra assistant citation is not an additional outcome. A
                # cumulative reinterpretation sharing an earlier observation is
                # not an independent sample either.
                if not root_refs or any((action, observation["dimension"], ref) in seen for ref in root_refs):
                    continue
                seen.update((action, observation["dimension"], ref) for ref in root_refs)
                aggregate = result.setdefault(key, {"action": action, "dimension": observation["dimension"],
                                                    "positive": 0, "negative": 0, "unknown": 0,
                                                    "evidence_refs": []})
                aggregate[observation["polarity"]] += 1
                aggregate["evidence_refs"].append(row["id"])
        return list(result.values())
