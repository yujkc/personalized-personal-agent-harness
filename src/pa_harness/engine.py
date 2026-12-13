"""The three-layer personalization loop, independent of the model provider."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from pa_harness.analysis import (
    FeedbackUpdater,
    NeedsBuilder,
    PolicySelector,
    StateUpdater,
    _mode,
    interpret_situation,
)
from pa_harness.checker import PlanChecker, explicit_constraints
from pa_harness.models import (
    CheckResult,
    FeedbackDiagnosis,
    FeedbackRequest,
    InteractionRecord,
    PlannerOutput,
    PlanResolution,
    PreparedTurn,
    ProjectUpdate,
    TurnRequest,
)
from pa_harness.outcomes import OutcomeObservation, OutcomeUpdater
from pa_harness.store import EvidenceMemory


def _cited_references(value: Any, path: str = "") -> list[tuple[str, str]]:
    if isinstance(value, dict):
        references = []
        for key, child in value.items():
            # Free-form interpretation dictionaries can contain generated text
            # in their keys. Diagnostics retain schema paths, never those keys.
            safe_key = key if key in {
                "plan", "situation", "needs", "interpretation_chain", "hypothesis_observations",
                "evidence_refs", "counterevidence_refs", "observed_effect_refs", "evidence_root_refs",
                "source_evidence_refs",
            } else "<field>"
            child_path = f"{path}.{safe_key}" if path else safe_key
            if key.endswith("_refs") and isinstance(child, list):
                references.extend((f"{child_path}[{index}]", reference)
                                  for index, reference in enumerate(child) if isinstance(reference, str))
            else:
                references.extend(_cited_references(child, child_path))
        return references
    if isinstance(value, list):
        return [reference for index, child in enumerate(value)
                for reference in _cited_references(child, f"{path}[{index}]")]
    return []


def _content_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _visible_root_references(inputs: dict[str, Any]) -> set[str]:
    # Only host-built provenance fields are trusted. In particular, do not
    # recursively scan current_request, context, message/content, or tool text.
    rows = [*inputs["retrieved_evidence"], *inputs["relevant_belief"],
            *(item["claim"] for item in inputs["conditional_candidates"]),
            *inputs["strategy_experience"]]
    return {reference for row in rows if isinstance(row, dict)
            if isinstance(row.get("evidence_root_refs"), list)
            for reference in row.get("evidence_root_refs", []) if isinstance(reference, str)}


@dataclass(frozen=True)
class _ReferenceContract:
    user_id: str
    project_id: str
    turn_id: str
    allowed: frozenset[str]
    roots: frozenset[str]
    input_sha256: str
    input_hash_scope: str


class PlannerReferenceError(ValueError):
    """Only safe diagnostics cross the planner's corrective-call boundary."""

    def __init__(self, audit_id: str, diagnostics: list[dict[str, Any]]) -> None:
        super().__init__(f"Planner cited evidence outside its input snapshot (diagnostic: {audit_id})")
        self.audit_id = audit_id
        self.feedback = {
            "code": "evidence_reference_outside_frozen_input",
            "rejected_references": [
                {"path": item["path"], "reference_sha256": item["reference_sha256"]}
                for item in diagnostics
            ],
        }


class Harness:
    def __init__(self, store: EvidenceMemory) -> None:
        self.store = store
        self.state_updater = StateUpdater(store)
        self.needs_builder = NeedsBuilder()
        self.policy_selector = PolicySelector(store)
        self.feedback_updater = FeedbackUpdater(store)
        self.checker = PlanChecker()
        self.outcomes = OutcomeUpdater(store)
        self._planner_citations: dict[tuple[str, str], tuple[set[str], str]] = {}
        self._reference_contracts: dict[tuple[str, str], _ReferenceContract] = {}

    def prepare(self, request: TurnRequest) -> PreparedTurn:
        with self.store.transaction():
            if self.store.get_record(request.user_id, request.turn_id) is not None:
                raise ValueError("This turn has already finished; use a new turn_id")
            evidence_id = self.store.record_event(request.user_id, request.project_id,
                                                  "request", request.model_dump(), "request:" + request.turn_id)
            if request.project_update is not None:
                self.store.update_project(request, request.project_update, evidence_id)
        # Semantic encoding and candidate selection never hold a database write
        # transaction. Re-read mutable projections in the short snapshot phase.
        evidence = self.store.retrieve_context(request, request.mode or _mode(request.message) or "execution", context=request.context)
        with self.store.transaction():
            project = self.store.load_project(request.user_id, request.project_id)
            correction = None
            previous = next((r for r in self.store.records(request.user_id, request.project_id)
                             if r.prepared.request.session_id == request.session_id and r.status == "completed"), None)
            # Capture the explicitly supplied preceding delivery with the same
            # snapshot as state/retrieval, even when "continue" has no lexical hit.
            last_delivered = ({
                "evidence_id": "interaction:" + previous.record_id,
                "record_id": previous.record_id,
                "request": previous.prepared.request.message,
                "reply": previous.reply[:6000],
                "plan": previous.prepared.plan.model_dump(mode="json"),
                "check": previous.check.model_dump(mode="json"),
                "task_outcome": previous.task_outcome,
                "user_outcome": previous.user_outcome,
                "observed_outcomes": self.outcomes.for_record(request.user_id, request.project_id, previous.record_id),
            } if previous else None)
            # Only explicit correction-shaped turns are linked automatically. Ordinary
            # questions and external/tool text never become inferred feedback.
            complaint = re.search(
                r"^(?:(?:your answer is|that was|this is|that's)\s+)?"
                r"(?:too long|too complex|too complicated|too verbose|wrong)\b",
                request.message.strip(), re.IGNORECASE,
            )
            understanding_candidate = re.search(
                r"\bI (?:already |now |still )?(?:(?:don't|do not) )?(?:understand|know|get)\b",
                request.message, re.IGNORECASE,
            )
            if previous is not None and (complaint or understanding_candidate):
                feedback = FeedbackRequest(
                    user_id=request.user_id, record_id=previous.record_id, text=request.message,
                    feedback_id="implicit:" + request.turn_id,
                )
                preview = self.feedback_updater.interpret(feedback, previous, evidence_id)
                # Questions and hypotheticals mentioning "I understand" are not
                # confirmations, and must not revive the previous task.
                if complaint or (preview.target == "understanding" and preview.updates):
                    # Diagnose the prior delivery, then apply the user's one
                    # utterance once to the current input's state/trajectory.
                    correction = self.feedback(feedback, _apply_state=False)
            state_request = request
            if correction is not None:
                state_request = request.model_copy(update={"updates": [*correction.updates, *request.updates]})
            belief = self.state_updater.update(state_request, evidence_id)
            belief.context = request.context.copy()
            policy_request = request
            if correction is not None and previous is not None:
                mode = request.mode or _mode(request.message) or previous.prepared.needs.support_mode
                policy_request = request.model_copy(update={"mode": mode})
            belief.situation = interpret_situation(policy_request, belief, project, evidence)
            needs = self.needs_builder.build(policy_request, belief, project=project, memory=evidence)
            if correction is not None and previous is not None:
                # A correction can also introduce a new task ("understood, now
                # create the CSV"). Only a bare repair inherits the old goal.
                if not re.search(r"\b(?:implement|create|run|save|generate|download|write|build|start)\b", request.message, re.IGNORECASE):
                    needs.task_goal = previous.prepared.needs.task_goal
                needs.required_content.append(correction.repair_instruction)
                if correction.target == "execution" and request.max_chars is None:
                    needs.max_chars = min(needs.max_chars, previous.prepared.plan.max_chars)
                elif re.search(r"too long|too verbose", request.message, re.IGNORECASE) and request.max_chars is None:
                    needs.max_chars = min(needs.max_chars, 600)
                    needs.detail_budget = "compact"
                if re.search(r"too complex|too complicated", request.message, re.IGNORECASE):
                    needs.information_density = "low"
                    needs.required_content.append(
                        "Provide the smallest useful deliverable and the next action"
                        if needs.support_mode == "execution" else
                        "Reduce new concepts and explain the missing connection with a concrete example"
                    )
            plan = self.policy_selector.select(policy_request, belief, needs)
            refs = [evidence_id, *(e["evidence_id"] for e in evidence)]
            if last_delivered is not None:
                refs.append(last_delivered["evidence_id"])
                refs.extend(item["evidence_id"] for item in last_delivered["observed_outcomes"])
            experience = self.outcomes.experience(request.user_id, request.project_id, needs.support_mode)
            refs.extend(ref for item in experience for ref in item["evidence_refs"])
            if correction is not None:
                refs.extend(correction.evidence_refs)
            if evidence_id not in plan.evidence_refs:
                plan.evidence_refs.append(evidence_id)
            return PreparedTurn(
                request=request, belief=belief, needs=needs, plan=plan,
                evidence_refs=list(dict.fromkeys(refs)), memory_context=evidence,
                last_delivered_interaction=last_delivered,
                project=project, situation=belief.situation, schema_version="0.2",
                strategy_experience=experience,
            )

    def planner_input(self, prepared: PreparedTurn) -> dict[str, Any]:
        """An explicit snapshot. Runtime I/O happens outside all store transactions."""
        req = prepared.request
        entries = prepared.belief.entries
        relevant = [e for e in entries if e.applies_to(prepared.needs.support_mode, prepared.belief.context)]
        # Concept state needs a task link. Other-project content never enters
        # this view; persistent claims may legitimately cross project scopes.
        concepts = {*req.concepts, *prepared.needs.grounding_gaps, *prepared.needs.usable_background}
        relevant = [e for e in relevant if e.category != "understanding"
                    or e.key in concepts or e.key.casefold() in req.message.casefold()]
        inputs = {
            "schema_version": "0.2",
            "input_identity": {"request_id": req.turn_id, "session_id": req.session_id},
            "current_request": req.model_dump(mode="json"),
            "request_evidence_id": "request:" + req.turn_id,
            "task_snapshot": prepared.project.model_dump(mode="json") if prepared.project else {},
            "relevant_belief": [e.model_dump(mode="json") for e in relevant],
            "conditional_candidates": [
                {"claim": e.model_dump(mode="json"), "applicability": "unresolved"}
                for e in entries if e.lifecycle == "active" and (e.conditions or e.task_scope)
                and e.condition in {None, prepared.needs.support_mode} and e not in relevant
            ],
            "retrieved_evidence": prepared.memory_context,
            "local_interpretation": prepared.situation.model_dump(mode="json"),
            "local_needs": prepared.needs.model_dump(mode="json"),
            "local_plan": prepared.plan.model_dump(mode="json"),
            "last_delivered_interaction": deepcopy(prepared.last_delivered_interaction),
            "pending_observations": [item for item in prepared.memory_context
                                     if item.get("kind") in {"tool_result", "feedback", "outcome_observation", "support_outcome"}],
            "strategy_experience": deepcopy(prepared.strategy_experience),
        }
        # Freeze provenance from the supplied snapshot, not a later mutable
        # prepared object. Callers may append runtime conversation/tool context;
        # it is deliberately outside this trusted provenance/hash boundary.
        key = (req.user_id, req.turn_id)
        # Publish the validator's exact frozen authority, rather than asking
        # the model to discover IDs in arbitrary nested evidence. The catalog
        # is an explanation of this contract; it never grants new authority.
        if key not in self._reference_contracts:
            self._planner_citations[key] = (_visible_root_references(inputs), "")
        contract = self._reference_contract(prepared)
        allowed = sorted(contract.allowed)
        inputs["reference_catalog"] = {
            "policy_version": "harness_visible_root_refs_v1",
            "allowed_evidence_ids": allowed,
            "allowed_ids_sha256": _content_hash(allowed),
            "scope": "exact_frozen_reference_contract",
        }
        if not contract.input_sha256:
            contract = _ReferenceContract(
                contract.user_id, contract.project_id, contract.turn_id,
                contract.allowed, contract.roots, _content_hash(inputs), "harness_planner_input",
            )
            self._reference_contracts[key] = contract
            self._planner_citations[key] = (set(contract.roots), contract.input_sha256)
        return inputs

    def _reference_contract(self, prepared: PreparedTurn) -> _ReferenceContract:
        req = prepared.request
        key = (req.user_id, req.turn_id)
        if key in self._reference_contracts:
            return self._reference_contracts[key]
        allowed = set(prepared.evidence_refs)
        for entry in prepared.belief.entries:
            allowed.update(entry.evidence_refs)
        if prepared.project:
            allowed.update(prepared.project.evidence_refs)
        for item in prepared.memory_context:
            allowed.update(item.get("evidence_refs", []))
        snapshot = self._planner_citations.get(key)
        roots = snapshot[0] if snapshot is not None else set()
        # Resolve provenance once, before model I/O. A correction cannot acquire
        # permission from later DB writes or mutations of the prepared object.
        allowed.update(ref for ref in roots if self.store.get_event(req.user_id, ref) is not None)
        contract = _ReferenceContract(
            req.user_id, req.project_id, req.turn_id, frozenset(allowed), frozenset(roots),
            snapshot[1] if snapshot else _content_hash(prepared.model_dump(mode="json")),
            "harness_planner_input" if snapshot else "prepared_turn_no_planner_input",
        )
        self._reference_contracts[key] = contract
        return contract

    def reference_validator(self, prepared: PreparedTurn) -> Callable[[PlannerOutput], None]:
        """Freeze the existing citation policy without committing a proposal."""
        contract = self._reference_contract(prepared)
        return lambda output: self._validate_references(contract, output)

    def discard_reference_contract(self, prepared: PreparedTurn) -> None:
        """Release a finished or terminal turn, never between validation and apply."""
        key = (prepared.request.user_id, prepared.request.turn_id)
        self._planner_citations.pop(key, None)
        self._reference_contracts.pop(key, None)

    def record_planner_attempt(self, prepared: PreparedTurn, metadata: dict[str, Any]) -> None:
        """Append safe accounting, which is excluded from memory retrieval."""
        self.store.record_event(prepared.request.user_id, prepared.request.project_id,
                                "planner_attempt_audit", metadata)

    def _validate_references(self, contract: _ReferenceContract, output: PlannerOutput) -> None:
        allowed, roots = contract.allowed, contract.roots
        view_refs = _cited_references({
            "plan": output.plan.model_dump(), "situation": output.situation.model_dump(),
            "needs": output.needs.model_dump(),
        })
        rejected = [(path, ref) for path, ref in view_refs if ref not in allowed]
        if rejected:
            diagnostics = []
            for path, ref in rejected:
                # Unknown IDs can themselves contain arbitrary generated text
                # or credentials. Only display canonical opaque event IDs;
                # every other value is identifiable by its digest, not content.
                exists = self.store.get_event(contract.user_id, ref) is not None
                safe_id = ref if exists and re.fullmatch(
                    r"(?:request|interaction|observed|tool|feedback|interpretation|delta|summary|outcome):"
                    r"(?:turn:)?[0-9a-f]{32,64}(?::[0-9]{1,8}){0,4}", ref,
                ) else None
                diagnostics.append({
                    "path": path, "reference_id": safe_id,
                    "reference_sha256": hashlib.sha256(ref.encode("utf-8")).hexdigest(),
                    "supplied_as_root": ref in roots,
                    "exists_for_user": exists,
                })
            audit_id = self.store.record_event(contract.user_id, contract.project_id, "planner_reference_rejection", {
                "revision_id": "harness_grounded_abstention_v3",
                "validation_policy_version": "harness_visible_root_refs_v1",
                "input_sha256": contract.input_sha256,
                "input_hash_scope": contract.input_hash_scope,
                "output_sha256": _content_hash(output.model_dump(mode="json")),
                "rejected_references": diagnostics,
            })
            raise PlannerReferenceError(audit_id, diagnostics)

    def apply_interpretation(self, prepared: PreparedTurn, output: PlannerOutput) -> PreparedTurn:
        """Revalidate against the frozen contract, then commit grounded deltas."""
        req = prepared.request
        source = "request:" + req.turn_id
        contract = self._reference_contract(prepared)
        allowed = contract.allowed
        self._validate_references(contract, output)
        self._planner_citations.pop((req.user_id, req.turn_id), None)
        pending: list[str] = []
        # The planner cannot silently reinterpret a caller's explicit budget.
        needs = output.needs.model_copy(deep=True)
        plan = output.plan.model_copy(deep=True)
        if req.mode is not None:
            needs.support_mode = plan.support_mode = req.mode
        plan.task_goal = needs.task_goal
        plan.support_mode = needs.support_mode
        if req.max_chars is not None:
            needs.max_chars = plan.max_chars = req.max_chars
            needs.hard_max_chars = plan.hard_max_chars = True
        elif not prepared.plan.hard_max_chars:
            needs.hard_max_chars = plan.hard_max_chars = False
        else:
            needs.max_chars = plan.max_chars = prepared.plan.max_chars
            needs.hard_max_chars = plan.hard_max_chars = True
        constraints = explicit_constraints(req.message)
        if constraints.max_sentences is not None:
            plan.constraints.max_sentences = constraints.max_sentences
        if constraints.format != "text":
            plan.constraints.format = constraints.format
        # Exact, current presentation controls need no second model judgment.
        # This preserves semantic action planning while honoring explicit edits.
        for field, values in {
            "structure": {"conclusion_first", "steps", "example_first", "evidence_first", "direct"},
            "detail_budget": {"compact", "normal", "expanded"},
            "explanation_depth": {"minimal", "standard", "deep"},
            "information_density": {"low", "moderate", "high"},
        }.items():
            current = [e for e in prepared.belief.entries if e.category == "preference" and e.key == field
                       and e.support == "explicit" and source in e.evidence_refs
                       and e.condition in {None, needs.support_mode}]
            value = prepared.belief.effective(field, needs.support_mode)
            if current and value in values:
                setattr(plan, field, value)
                if field != "structure":
                    setattr(needs, field, value)
        explicit = {self.store._state_key(req, e): e for e in prepared.belief.entries
                    if e.support == "explicit" and source in e.evidence_refs}
        explicit.update({self.store._state_key(req, u): u for u in req.updates})
        with self.store.transaction():
            if self.store.get_record(req.user_id, req.turn_id) is not None:
                raise ValueError("Cannot apply a late plan to a completed interaction")
            interpretation_id = self.store.record_event(
                req.user_id, req.project_id, "interpretation", output.model_dump(mode="json"),
                "interpretation:" + req.turn_id,
            )
            for delta_index, update in enumerate(output.belief_updates):
                refs = update.evidence_refs or [source]
                if any(ref not in allowed for ref in [*refs, *update.counterevidence_refs, *update.observed_effect_refs]):
                    pending.append(f"{update.key}: unknown evidence")
                    continue
                if update.category == "understanding" and update.value == "applied":
                    user_sources = [event for ref in refs
                                    if (event := self.store.get_event(req.user_id, ref)) is not None
                                    and event["kind"] in {"request", "feedback", "application_result"}]
                    if not update.application_excerpt or not any(
                        update.application_excerpt in str(event["payload"]) for event in user_sources
                    ):
                        pending.append(f"{update.key}: application needs an actual user-work excerpt")
                        continue
                # Cross-project personal claims can inform this view, but new
                # mutations are grounded in this project's new evidence. Their
                # older provenance already lives in the prior claim revision.
                refs = [ref for ref in refs if (event := self.store.get_event(req.user_id, ref)) is not None
                        and event["project_id"] == req.project_id] or [source]
                identity = self.store._state_key(req, update)
                if identity in explicit and (explicit[identity].value != update.value
                                             or explicit[identity].lifecycle != update.lifecycle):
                    pending.append(f"{update.key}: explicit current value takes precedence")
                    continue
                old = next((e for e in prepared.belief.entries if self.store._state_key(req, e) == identity), None)
                bound = update.model_copy(update={
                    "base_version": update.base_version if update.base_version is not None else (old.version if old else 0),
                    "evidence_refs": refs,
                })
                try:
                    with self.store.transaction():
                        delta_id = f"delta:{req.turn_id}:{plan.plan_id}:{delta_index}"
                        self.store.record_event(req.user_id, req.project_id, "belief_delta", {
                            "plan_id": plan.plan_id, "delta_id": delta_id,
                            "update": bound.model_dump(), "source_evidence_refs": refs,
                        }, delta_id, source_refs=refs)
                        self.store.upsert_state(req, bound, delta_id)
                        if bound.category == "understanding" and bound.lifecycle == "active":
                            self.store.record_grounding(req, bound.concept_id or bound.key, bound.value, source, req.message,
                                                        task_scope=bound.task_scope, aliases=bound.concept_aliases,
                                                        gap=bound.grounding_gap, application_content=bound.application_excerpt)
                except ValueError as exc:
                    pending.append(f"{update.key}: {exc}")
            if output.project_update is not None:
                update = output.project_update.model_copy(deep=True)
                if update.base_version is None:
                    update.base_version = prepared.project.version if prepared.project else 0
                try:
                    if req.project_update is None:
                        self.store.update_project(req, update, interpretation_id)
                except ValueError as exc:
                    pending.append(f"project: {exc}")
            for index, feedback in enumerate(output.feedback_updates):
                ids = feedback.get("target_interaction_ids") or [feedback.get("record_id")]
                if not isinstance(ids, list):
                    pending.append("feedback: invalid interaction targets")
                    continue
                for record_id in dict.fromkeys(i for i in ids if isinstance(i, str)):
                    record = self.store.get_record(req.user_id, record_id)
                    if (record is None or record.prepared.request.project_id != req.project_id
                            or "interaction:" + record_id not in allowed):
                        pending.append("feedback: unknown or unsupplied interaction")
                        continue
                    self.store.record_event(req.user_id, req.project_id, "feedback_interpretation", {
                        "source_evidence": source, "record_id": record_id, "interpretation": feedback,
                        "actual_reply": record.reply[:6000], "mode": record.prepared.needs.support_mode,
                    }, f"feedback-interpretation:{req.turn_id}:{index}:{record_id}")
                    for number, value in enumerate(feedback.get("observations", [])):
                        try:
                            observation = OutcomeObservation.model_validate(value)
                            self.outcomes.observe(record, observation,
                                event_id=f"observed:{req.turn_id}:{index}:{record_id}:{number}", allowed_refs=allowed)
                        except (ValueError, TypeError) as exc:
                            pending.append("feedback observation: " + str(exc))
            if pending:
                self.store.record_event(req.user_id, req.project_id, "pending_analysis",
                                        {"source": source, "items": pending}, "pending:" + req.turn_id)
            belief = self.store.load_belief(req)
            belief.situation = output.situation
            belief.context = {**output.situation.context, **req.context}
            project = self.store.load_project(req.user_id, req.project_id)
            self.store.consolidate_experience(req.user_id, req.project_id)
        return prepared.model_copy(update={
            "belief": belief, "situation": output.situation, "needs": needs, "plan": plan,
            "project": project, "continuation": output.continuation,
            "planning": PlanResolution(status="generated", pending_updates=pending),
        })

    def finish(self, prepared: PreparedTurn, draft: str, reply: str | None = None, *,
               revision_count: int = 0, status: str = "completed",
               host_metadata: dict[str, Any] | None = None) -> InteractionRecord:
        final = draft if reply is None else reply
        record = InteractionRecord(
            record_id=prepared.request.turn_id, prepared=prepared, draft=draft, reply=final,
            check=self.checker.check(final, prepared.plan), revision_count=revision_count,
            status=status, host_metadata=host_metadata or {},
            expected_observation=prepared.plan.expected_observation,
        )
        if host_metadata and host_metadata.get("delivery_check"):
            record.check = CheckResult.model_validate(host_metadata["delivery_check"])
        req = prepared.request
        self.discard_reference_contract(prepared)
        with self.store.transaction():
            self.store.save_record(record)
            evidence_id = self.store.record_event(req.user_id, req.project_id,
                                                  "interaction", record.model_dump(), "interaction:" + record.record_id)
            metadata = host_metadata or {}
            mixed = metadata.get("outcome_attribution") == "mixed_inputs"
            for index, tool in enumerate(metadata.get("tool_results", [])):
                if not isinstance(tool, dict):
                    continue
                self.store.record_event(req.user_id, req.project_id, "tool_result", {
                    "record_id": record.record_id, "attribution": "mixed_inputs" if mixed else "current_input",
                    **tool,
                }, f"tool:{record.record_id}:{index}")
            if record.status == "completed" and not mixed:
                self.state_updater.record_presented(prepared, final, evidence_id)
            if not mixed:
                # Only observed successful file operations add project artifacts.
                # A tool succeeding never establishes learning or satisfaction.
                files: list[str] = []
                for tool in metadata.get("tool_results", []):
                    if not isinstance(tool, dict) or tool.get("status") not in {"success", "completed", "ok"}:
                        continue
                    args = tool.get("arguments")
                    if tool.get("name") in {"write_file", "edit_file"} and isinstance(args, dict):
                        path = args.get("path")
                        if isinstance(path, str) and path:
                            files.append(path)
                if files:
                    project = self.store.load_project(req.user_id, req.project_id)
                    self.store.update_project(req, ProjectUpdate(
                        artifacts=list(dict.fromkeys([*project.artifacts, *files])),
                        base_version=project.version,
                    ), evidence_id)
        return record

    def feedback(self, feedback: FeedbackRequest, *, _apply_state: bool = True) -> FeedbackDiagnosis:
        with self.store.transaction():
            previous = self.store.get_feedback(feedback.user_id, feedback.feedback_id, feedback.model_dump_json())
            if previous is not None:
                return previous
            record = self.store.get_record(feedback.user_id, feedback.record_id)
            if record is None:
                raise ValueError("Unknown interaction for this user")
            req = record.prepared.request
            evidence_id = self.store.record_event(feedback.user_id, req.project_id,
                                                  "feedback", feedback.model_dump(), "feedback:" + feedback.feedback_id)
            diagnosis = self.feedback_updater.interpret(feedback, record, evidence_id)
            for update in diagnosis.updates if _apply_state else []:
                self.store.upsert_state(req, update, evidence_id)
                if update.category == "understanding" and update.lifecycle == "active":
                    self.store.record_grounding(req, update.concept_id or update.key, update.value, evidence_id, feedback.text,
                                                task_scope=update.task_scope)
            # Execution errors are not evidence that the chosen strategy is ineffective.
            if (diagnosis.target == "policy_effect" and feedback.success is not None
                    and record.status == "completed" and record.check.passed
                    and record.check.realized_strategy.get("structure_match") is True):
                self.store.update_policy(feedback.user_id, record.prepared.needs.support_mode,
                                         record.prepared.plan.structure, feedback.success)
            if feedback.success is not None or feedback.outcome or diagnosis.outcome:
                # Keep outcomes even when a presentation regex cannot classify the
                # answer. A later semantic planner can use the actual reply.
                self.store.record_event(feedback.user_id, req.project_id, "support_outcome", {
                    "record_id": record.record_id, "mode": record.prepared.needs.support_mode,
                    "planned_actions": record.prepared.plan.content_actions,
                    "delivered_reply": record.reply[:6000],
                    "observed_strategy": record.check.realized_strategy,
                    "targets": diagnosis.targets or [diagnosis.target],
                    "outcome": {**diagnosis.outcome, **feedback.outcome},
                    "user_reported_success": feedback.success,
                }, "outcome:" + feedback.feedback_id)
                dimensions = {"task_quality", "task_completion", "understanding", "user_burden", "personal_fit", "action_effect"}
                observed = {**diagnosis.outcome, **feedback.outcome}
                if feedback.success is not None:
                    observed.setdefault("task_completion", "user_reported_success" if feedback.success else "user_reported_failure")
                for dimension, value in observed.items():
                    if dimension not in dimensions or value is None:
                        continue
                    if dimension == "understanding":
                        value = "user_reported: " + str(value)
                    self.outcomes.observe(record, OutcomeObservation(
                        dimension=dimension, value=str(value), evidence_refs=[evidence_id],
                        user_excerpt=feedback.text, user_evidence="reported",
                    ), event_id=f"observed-feedback:{feedback.feedback_id}:{dimension}", allowed_refs={evidence_id})
            self.store.save_feedback(feedback.user_id, feedback.model_dump_json(), diagnosis)
            self.store.consolidate_experience(feedback.user_id, req.project_id, record.record_id)
            return diagnosis
