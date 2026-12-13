"""Explicit contracts for the personal interaction harness."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

Scope = Literal["turn", "project", "persistent"]
Mode = Literal["decision", "learning", "execution", "review", "support"]
Category = Literal["preference", "understanding", "goal", "constraint", "background", "belief", "appraisal", "resource", "habit"]
FeedbackTarget = Literal["understanding", "preference", "task_content", "execution", "policy_effect", "ambiguous"]


def new_id() -> str:
    return uuid4().hex


def now() -> str:
    return datetime.now(UTC).isoformat()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class StateUpdate(Contract):
    category: Category
    key: str = Field(min_length=1, max_length=160)
    value: str = Field(min_length=1, max_length=2000)
    timescale: Scope = "turn"
    condition: Mode | None = None
    conditions: dict[str, str] = Field(default_factory=dict)
    support: Literal["explicit", "observed", "tentative"] = "explicit"
    dimension: str | None = None
    basis: Literal["declared", "observed", "inferred"] = "declared"
    lifecycle: Literal["active", "retracted"] = "active"
    evidence_refs: list[str] = Field(default_factory=list)
    counterevidence_refs: list[str] = Field(default_factory=list)
    observed_effect_refs: list[str] = Field(default_factory=list)
    support_strength: Literal["weak", "moderate", "strong"] = "weak"
    last_observed_at: str | None = None
    concept_id: str | None = None
    task_scope: str = ""
    concept_aliases: list[str] = Field(default_factory=list)
    grounding_gap: str = ""
    application_excerpt: str = ""
    base_version: int | None = Field(default=None, ge=0)

    def applies_to(self, mode: str | None, context: dict[str, str] | None = None) -> bool:
        from pa_harness.retrieval import conditions_match

        return conditions_match(self.condition, self.conditions, mode, context) and (
            not self.task_scope or (context or {}).get("task_scope") == self.task_scope)


class ProjectUpdate(Contract):
    goal: str | None = None
    stage: str | None = None
    decisions: list[str] | None = None
    artifacts: list[str] | None = None
    completed_steps: list[str] | None = None
    open_loops: list[str] | None = None
    next_action: str | None = None
    base_version: int | None = Field(default=None, ge=0)


class ProjectProgress(Contract):
    user_id: str
    project_id: str
    version: int = 0
    goal: str = ""
    stage: str = ""
    decisions: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    completed_steps: list[str] = Field(default_factory=list)
    open_loops: list[str] = Field(default_factory=list)
    next_action: str = ""
    evidence_refs: list[str] = Field(default_factory=list)


class AppraisalState(Contract):
    event: str = ""
    obstructed_goal: str = ""
    expressed_affect: str = ""
    perceived_control: str = ""
    available_next_step: str = ""


class UserSituation(Contract):
    """Working interpretation, distinct from persistent claims and action prescriptions."""

    goal: str = ""
    context: dict[str, str] = Field(default_factory=dict)
    task_representation: str = ""
    knowledge: list[str] = Field(default_factory=list)
    conditional_patterns: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    appraisal: AppraisalState = Field(default_factory=AppraisalState)
    hypotheses: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    interpretation_chain: list[dict[str, Any]] = Field(default_factory=list)
    hypothesis_observations: list[dict[str, Any]] = Field(default_factory=list)


class TurnRequest(Contract):
    user_id: str = Field(min_length=1, max_length=200)
    project_id: str = Field(default="default", min_length=1, max_length=200)
    session_id: str = Field(default="main", min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=100000)
    turn_id: str = Field(default_factory=new_id)
    mode: Mode | None = None
    max_chars: int | None = Field(default=None, ge=80, le=20000)
    concepts: list[str] = Field(default_factory=list)
    updates: list[StateUpdate] = Field(default_factory=list)
    project_update: ProjectUpdate | None = None
    context: dict[str, str] = Field(default_factory=dict)


class StateEntry(StateUpdate):
    entry_id: str
    user_id: str
    project_id: str | None = None
    turn_id: str | None = None
    evidence_refs: list[str]
    evidence_root_refs: list[str] = Field(default_factory=list)
    updated_at: str
    version: int = 1
    revision_of: str | None = None
    lifecycle: Literal["active", "superseded", "retracted"] = "active"


class UserBelief(Contract):
    user_id: str
    project_id: str
    turn_id: str
    entries: list[StateEntry] = Field(default_factory=list)
    situation: UserSituation = Field(default_factory=UserSituation)
    context: dict[str, str] = Field(default_factory=dict)

    def matching(self, category: str, mode: Mode | None = None,
                 *, context: dict[str, str] | None = None) -> list[StateEntry]:
        return [e for e in self.entries if e.lifecycle == "active" and e.category == category
                and e.applies_to(mode, self.context if context is None else context)]

    def effective(self, key: str, mode: Mode | None = None, default: str | None = None,
                  *, context: dict[str, str] | None = None) -> str | None:
        from pa_harness.memory import normalize_concept

        candidates = [e for e in self.entries if e.lifecycle == "active"
                      and (e.key == key or (e.category == "understanding"
                           and (e.concept_id or normalize_concept(e.key)) == normalize_concept(key)))
                      and e.applies_to(mode, self.context if context is None else context)]
        if not candidates:
            return default
        scope_rank = {"persistent": 0, "project": 1, "turn": 2}
        support_rank = {"tentative": 0, "observed": 1, "explicit": 2}
        return max(candidates, key=lambda e: (scope_rank[e.timescale], support_rank[e.support], e.updated_at)).value


class InteractionNeeds(Contract):
    task_goal: str
    support_mode: Mode
    required_content: list[str] = Field(default_factory=list)
    grounding_gaps: list[str] = Field(default_factory=list)
    usable_background: list[str] = Field(default_factory=list)
    max_chars: int = 1600
    detail_budget: Literal["compact", "normal", "expanded"] = "normal"
    explanation_depth: Literal["minimal", "standard", "deep"] = "standard"
    information_density: Literal["low", "moderate", "high"] = "moderate"
    initiative: Literal["proceed", "state_assumption", "clarify"] = "proceed"
    hard_max_chars: bool = False
    desired_progress: dict[str, str] = Field(default_factory=dict)
    support_modes: list[Mode] = Field(default_factory=list)
    question: str | None = None
    active_needs: list[dict[str, Any]] = Field(default_factory=list)
    initiative_reason: str = ""
    independent_work: list[str] = Field(default_factory=list)


class DeliveryConstraints(Contract):
    max_sentences: int | None = Field(default=None, ge=1, le=100)
    format: Literal["text", "json", "markdown"] = "text"
    required_sections: list[str] = Field(default_factory=list)
    artifact_paths: list[str] = Field(default_factory=list)


class SupportCandidate(Contract):
    candidate_id: str
    content_actions: list[str] = Field(default_factory=list)
    structure: str
    benefits: list[str] = Field(default_factory=list)
    costs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    selected: bool = False


class ResponsePlan(Contract):
    plan_id: str = Field(default_factory=new_id)
    task_goal: str
    support_mode: Mode
    structure: Literal["conclusion_first", "steps", "example_first", "evidence_first", "direct"]
    must_cover: list[str] = Field(default_factory=list)
    explanation_support: list[str] = Field(default_factory=list)
    usable_background: list[str] = Field(default_factory=list)
    max_chars: int = Field(default=1600, ge=80, le=20000)
    detail_budget: Literal["compact", "normal", "expanded"] = "normal"
    explanation_depth: Literal["minimal", "standard", "deep"] = "standard"
    information_density: Literal["low", "moderate", "high"] = "moderate"
    tone: str = "direct, cooperative"
    initiative: Literal["proceed", "state_assumption", "clarify"] = "proceed"
    evidence_refs: list[str] = Field(default_factory=list)
    hard_max_chars: bool = False
    content_actions: list[str] = Field(default_factory=list)
    scaffolding: list[str] = Field(default_factory=list)
    desired_progress: dict[str, str] = Field(default_factory=dict)
    expected_observation: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    question: str | None = None
    constraints: DeliveryConstraints = Field(default_factory=DeliveryConstraints)
    content_review_required: bool = False
    candidates: list[SupportCandidate] = Field(default_factory=list, max_length=3)
    selection_reason: str = ""
    initiative_reason: str = ""
    independent_work: list[str] = Field(default_factory=list)


class PlanResolution(Contract):
    status: Literal["local", "generated", "reused", "degraded", "not_needed"] = "local"
    model: str | None = None
    latency_ms: float = 0
    usage: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    pending_updates: list[str] = Field(default_factory=list)
    planner_attempts: list[dict[str, Any]] = Field(default_factory=list)
    input_identity: dict[str, Any] = Field(default_factory=dict)
    plan_id: str | None = None
    planner_invocation_id: str | None = None
    runtime_ref: dict[str, Any] = Field(default_factory=dict)
    snapshot_version: dict[str, Any] = Field(default_factory=dict)
    delta_commit: Literal["applied", "partial", "none"] = "none"
    transport_retries: int | None = Field(default=None, ge=0)
    pending_analysis: bool = False
    abstained: bool = False
    semantic_updates_skipped: bool = False
    reused_from: str | None = None


class PlannerOutput(Contract):
    belief_updates: list[StateUpdate] = Field(default_factory=list)
    situation: UserSituation
    needs: InteractionNeeds
    plan: ResponsePlan
    project_update: ProjectUpdate | None = None
    feedback_updates: list[dict[str, Any]] = Field(default_factory=list)
    continuation: dict[str, Any] = Field(default_factory=dict)


class PreparedTurn(Contract):
    request: TurnRequest
    belief: UserBelief
    needs: InteractionNeeds
    plan: ResponsePlan
    evidence_refs: list[str] = Field(default_factory=list)
    schema_version: str = "0.1"
    memory_context: list[dict[str, Any]] = Field(default_factory=list)
    last_delivered_interaction: dict[str, Any] | None = None
    project: ProjectProgress | None = None
    planning: PlanResolution = Field(default_factory=PlanResolution)
    situation: UserSituation = Field(default_factory=UserSituation)
    continuation: dict[str, Any] = Field(default_factory=dict)
    strategy_experience: list[dict[str, Any]] = Field(default_factory=list)


class CheckResult(Contract):
    violations: list[str] = Field(default_factory=list)
    realized_strategy: dict[str, Any] = Field(default_factory=dict)
    semantic_status: Literal["not_checked", "checked"] = "not_checked"

    @property
    def passed(self) -> bool:
        return not self.violations


class InteractionRecord(Contract):
    record_id: str
    prepared: PreparedTurn
    draft: str
    reply: str
    check: CheckResult
    status: Literal["completed", "partial", "failed", "cancelled"] = "completed"
    revision_count: int = Field(default=0, ge=0, le=1)
    host_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now)
    task_outcome: str = "unknown"
    user_outcome: str = "unknown"
    expected_observation: list[str] = Field(default_factory=list)
    observed_outcomes: list[dict[str, Any]] = Field(default_factory=list)


class FeedbackRequest(Contract):
    user_id: str
    record_id: str
    text: str = Field(min_length=1, max_length=10000)
    feedback_id: str = Field(default_factory=new_id)
    target: FeedbackTarget | None = None
    timescale: Scope = "turn"
    condition: Mode | None = None
    concept: str | None = None
    value: str | None = None
    success: bool | None = None
    outcome: dict[str, Any] = Field(default_factory=dict)


class FeedbackDiagnosis(Contract):
    feedback_id: str
    record_id: str
    target: FeedbackTarget
    explanation: str
    updates: list[StateUpdate] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    repair_instruction: str = ""
    targets: list[FeedbackTarget] = Field(default_factory=list)
    outcome: dict[str, Any] = Field(default_factory=dict)
