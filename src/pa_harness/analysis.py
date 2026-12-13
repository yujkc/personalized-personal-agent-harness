"""Conservative, deterministic interpretation and policy selection.

These rules recognize common explicit English requests. Callers can supply a
richer interpretation with ``TurnRequest.updates``. A user's claim of understanding
is confirmation. Only supplied application evidence may establish ``applied``.
"""

from __future__ import annotations

import re
from typing import Any

from pa_harness.checker import explicit_constraints
from pa_harness.memory import CONCEPT_ALIASES, normalize_concept
from pa_harness.models import (
    AppraisalState,
    FeedbackDiagnosis,
    FeedbackRequest,
    InteractionNeeds,
    InteractionRecord,
    Mode,
    PreparedTurn,
    ResponsePlan,
    Scope,
    StateUpdate,
    SupportCandidate,
    TurnRequest,
    UserBelief,
    UserSituation,
)


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _scope_marker(text: str) -> Scope | None:
    if _has(r"\b(?:this (?:time|turn|once|reply|response|round)|for now|right now|today|just once)\b", text):
        return "turn"
    if _has(r"\b(?:this|the current) project\b", text):
        return "project"
    if _has(r"\b(?:always|by default|from now on|going forward|in (?:the )?future|every time)\b", text):
        return "persistent"
    return None


def _scope(text: str, default: Scope = "turn") -> Scope:
    return _scope_marker(text) or default


_DECLINED_EXPLANATION = (
    r"\b(?:no explanations?|(?:don['’]t|do not|no need to) explain|"
    r"(?:skip|omit|without|don['’]t need|do not need) (?:an? |the |another )?explanations?)\b"
)
_ACKNOWLEDGMENT = r"\bI (?:already |now |finally )?(?:understand|know|get it|got it)\b"
_CONFUSION = (
    r"\b(?:I (?:still )?(?:don['’]t|do not|cannot|can['’]t) (?:quite )?(?:understand|get)|"
    r"I(?:['’]m| am) (?:still )?(?:confused|unclear|unsure)(?: about| by| on)?|"
    r"^(?:still )?confused(?: about| by)?)\b"
)
_LEARNING = (
    r"\b(?:learn|when (?:I['’]m )?learning|for learning|learning tasks?|"
    r"explain|teach me|why|how (?:does|do|to)|walk me through)\b"
)
_EXECUTION = r"\b(?:implement|execute|build|install|download|run|generate|save|write|create|prepare|organize)\b"
_NEGATED = r"\b(?:don['’]t|do not|never|not|avoid|stop|didn['’]t|did not)\b"


def _clauses(text: str) -> list[str]:
    # Retain question marks for evidence checks and dots inside file names and numbers.
    parts = re.split(
        r"[,!;\n]+|(?<=\?)|\.(?=\s|$)|\bbut\b|\b(?:and )?then\b|\band\s+(?=I\b)",
        text,
        flags=re.IGNORECASE,
    )
    return [part.strip() for part in parts if part.strip()]


def _intent_text(text: str) -> str:
    """Remove acknowledgments and declined explanations before detecting new work."""
    text = re.sub(_DECLINED_EXPLANATION, "", text, flags=re.IGNORECASE)
    return re.sub(_ACKNOWLEDGMENT + r".*$", "", text, flags=re.IGNORECASE)


def _learning_requested(text: str) -> bool:
    for clause in _clauses(text):
        if _has(_DECLINED_EXPLANATION, clause):
            continue
        intent = _intent_text(clause)
        if _has(_LEARNING, intent) or _has(_CONFUSION, intent):
            return True
    return False


def _execution_requested(text: str) -> bool:
    for clause in _clauses(text):
        intent = _intent_text(clause)
        # Describing how to run a command does not request execution.
        if _has(_CONFUSION, intent) or _has(r"\b(?:why|how)\b", intent):
            continue
        if _has(_LEARNING, intent) and not _has(rf"\band (?:please )?{_EXECUTION}", intent):
            continue
        if _has(_EXECUTION, intent) and not _has(rf"{_NEGATED}\s+{_EXECUTION}", intent):
            return True
    return False


def _mode(text: str) -> Mode | None:
    # Explicit delivery after an explanation or acknowledgment wins over topic words.
    clauses = _clauses(text)
    last_learning = max((i for i, c in enumerate(clauses) if _learning_requested(c)), default=-1)
    last_execution = max((i for i, c in enumerate(clauses) if _execution_requested(c)), default=-1)
    if last_execution > last_learning or _has(
        r"\b(?:execution tasks?|when (?:executing|implementing))\b", text
    ):
        return "execution"
    if _has(r"\b(?:reviews?|reviewing|audit|verify|check (?:my |the |this )?(?:code|plan|proposal))\b", text):
        return "review"
    if _has(
        r"\b(?:compare|comparing|comparisons?|recommend|a recommendation|recommendations|"
        r"choose|choosing|decisions?|decide|worth it|which (?:one )?should I)\b",
        text,
    ):
        return "decision"
    if last_learning >= 0:
        return "learning"
    if _has(r"\b(?:upset|frustrated|discouraged|overwhelmed|comfort|reassure me)\b", text):
        return "support"
    return None


def _concept_name(value: str) -> str:
    value = re.sub(r"^(?:the (?:concept of )?|about )", "", value.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+(?:now|already|yet|finally)$", "", value, flags=re.IGNORECASE).strip(" :,.")


def _mentions_concept(text: str, concept: str) -> bool:
    """Use whole terms so that 'rate' does not match 'generate'."""
    canonical = normalize_concept(concept)
    aliases = [alias for alias, identity in CONCEPT_ALIASES.items() if identity == canonical]
    return any(
        _has(rf"(?<!\w){re.escape(term)}(?!\w)", text) for term in (concept, canonical, *aliases) if term
    )


def _audience_task(text: str) -> bool:
    return _has(
        r"\b(?:for|to) (?:my |our |the |a |an )?(?:new |junior )?"
        r"(?:colleagues?|students?|friends?|clients?|child|children|beginners?|teammates?|interns?)\b",
        text,
    )


def _understanding(text: str, concepts: list[str]) -> list[tuple[str, str]]:
    """Extract first-person claims while excluding questions, quotes and hypotheticals."""
    result: list[tuple[str, str]] = []
    for clause in _clauses(text):
        if _has(r"\?|\b(?:if|suppose|assuming|imagine|whether|didn['’]t say|did not say)\b", clause):
            continue
        # Anchor the subject to avoid adopting another person's statement.
        claim = re.match(
            rf"^(?:now |actually |finally )?(?:(?P<gap>{_CONFUSION})|{_ACKNOWLEDGMENT})(?P<topic>.*)$",
            clause,
            flags=re.IGNORECASE,
        )
        if not claim:
            continue
        candidate = _concept_name(claim["topic"])
        named = [c for c in concepts if _mentions_concept(candidate, c)]
        if not named:
            if candidate.casefold() in {"", "it", "this", "that", "this part", "that part", "now", "yet"}:
                named = concepts if len(concepts) == 1 else []
            elif len(candidate) <= 80:
                named = [candidate]
        result.extend((concept, "confused" if claim["gap"] else "confirmed") for concept in named)
    return result


_JUST_ANSWER = r"\b(?:just|only) (?:give me |show me )?(?:the )?(?:answer|conclusion|recommendation)\b"


def _first(text: str, item: str) -> bool:
    return _has(
        rf"\b(?:(?:{item})[-_ ]first|(?:start|begin|lead) "
        r"(?:(?:each |every |the )?(?:reviews?|comparisons?|answers?|explanations?) )?"
        rf"with (?:an? |the |your )?(?:{item}))\b",
        text,
    )


def _preferences(clause: str) -> list[tuple[str, str]]:
    """Read explicit instructions along independent presentation dimensions."""
    preferences = []
    if _has(_DECLINED_EXPLANATION, clause):
        preferences.append(("explanation_depth", "minimal"))
    if _has(_NEGATED, clause) or _has(r"\btoo (?:brief|concise|detailed|short|dense)\b", clause):
        return preferences

    if _first(clause, "conclusion|answer|recommendation") or _has(_JUST_ANSWER, clause):
        preferences.append(("structure", "conclusion_first"))
    if _has(r"\bstep[-_ ]by[-_ ]step\b", clause):
        preferences.append(("structure", "steps"))
    if _first(clause, "example") and not _execution_requested(clause):
        preferences.append(("structure", "example_first"))
    if _first(clause, "evidence|assumptions?|premises?|key issues?"):
        preferences.append(("structure", "evidence_first"))
    if _has(r"\b(?:brief(?:ly)?|concise|shorter|keep it short|in a hurry)\b", clause):
        preferences.append(("detail_budget", "compact"))
    elif _has(r"\b(?:detailed|in detail|more detail|expand on|at length)\b", clause):
        preferences.append(("detail_budget", "expanded"))
    if _has(r"\b(?:in[- ]depth|deep explanation|deep dive|derive|go deeper)\b", clause):
        preferences.append(("explanation_depth", "deep"))
    elif _has(_JUST_ANSWER, clause):
        preferences.append(("explanation_depth", "minimal"))
    if _has(
        r"\b(?:less dense|low (?:information )?density|one concept|one at a time|fewer new concepts)\b", clause
    ):
        preferences.append(("information_density", "low"))
    elif _has(r"\b(?:high (?:information )?density|dense summary)\b", clause):
        preferences.append(("information_density", "high"))
    if _has(r"\b(?:with|give|use|include|show) (?:me )?(?:an? |one )?(?:concrete )?examples?\b", clause):
        preferences.append(("examples", "required"))
    return preferences


def _extract_sentence_updates(
    text: str,
    concepts: list[str],
    default_scope: Scope = "turn",
    *,
    audience: bool = False,
    include_audience: bool = False,
) -> list[StateUpdate]:
    updates: list[StateUpdate] = []
    scope = default_scope
    condition: Mode | None = None
    for clause in _clauses(text):
        marker = _scope_marker(clause)
        if marker is not None:
            if scope != "turn" and marker != scope:
                condition = None
            scope = marker
        condition = _mode(clause) or condition
        if not audience or include_audience or _has(r"\b(?:my own|for me|I prefer)\b", clause):
            for key, value in _preferences(clause):
                updates.append(
                    StateUpdate(
                        category="preference",
                        key=key,
                        value=value,
                        timescale=scope,
                        condition=condition if scope != "turn" else None,
                    )
                )
        if audience and not _has(r"\bI\b", clause):
            continue
        for concept, status in _understanding(clause, concepts):
            updates.append(
                StateUpdate(
                    category="understanding",
                    key=concept,
                    value=status,
                    timescale="project",
                    dimension="knowledge",
                )
            )
    return updates


def _extract_updates(
    text: str,
    concepts: list[str],
    default_scope: Scope = "turn",
    *,
    include_audience: bool = False,
) -> list[StateUpdate]:
    # A scope prefix carries over commas, but not into an unrelated sentence.
    audience = _audience_task(text)
    return [
        update
        for sentence in re.split(r"(?<=[!?;\n])|(?<=\.)(?=\s|$)", text)
        if sentence.strip()
        for update in _extract_sentence_updates(
            sentence,
            concepts,
            default_scope,
            audience=audience,
            include_audience=include_audience,
        )
    ]


def _project_data(project: Any) -> dict[str, Any]:
    return (
        project.model_dump() if hasattr(project, "model_dump") else project if isinstance(project, dict) else {}
    )


def _relevant_understanding(
    request: TurnRequest, belief: UserBelief, mode: Mode
) -> tuple[list[str], list[str]]:
    known: list[str] = []
    gaps: list[str] = []
    named = set(request.concepts) | {u.key for u in request.updates if u.category == "understanding"}
    named_ids = {normalize_concept(concept) for concept in named}
    for concept in dict.fromkeys(e.key for e in belief.matching("understanding", mode)):
        canonical = normalize_concept(concept)
        if canonical not in named_ids and not _mentions_concept(request.message, concept):
            continue
        status = belief.effective(concept, mode)
        if status in {"confirmed", "acknowledged", "applied"}:
            known.append(concept)
        elif status == "confused":
            gaps.append(concept)
    return known, gaps


def _current_preferences(request: TurnRequest, mode: Mode) -> dict[str, str]:
    return {
        update.key: update.value
        for update in [
            *_extract_updates(request.message, request.concepts, include_audience=True),
            *request.updates,
        ]
        if update.category == "preference"
        and update.lifecycle == "active"
        and update.applies_to(mode, request.context)
    }


_TIME_PRESSURE = (
    r"\b(?:in a hurry|deadline|minutes? left|in (?:\d+|one|two|three|five|ten) minutes?|"
    r"(?:due|submit (?:it )?by) (?:today|tomorrow)|short on time|limited time|running out of time)\b"
)
_COMPLEXITY = r"\btoo (?:complex|complicated|difficult|hard)\b"
_AFFECT = r"\b(?:frustrated|upset|discouraged|overwhelmed|angry|sad)\b"
_CONTROL = r"\b(?:(?:don['’]t|do not) know how|(?:can['’]t|cannot) proceed|can do it myself)\b"


def interpret_situation(
    request: TurnRequest,
    belief: UserBelief,
    project: Any = None,
    evidence: list[dict[str, Any]] | None = None,
) -> UserSituation:
    """Make a limited, inspectable working view for the planner.

    This function does not persist inferred traits or treat observed assistant
    behavior as user knowledge. Unknown psychology need not block useful work.
    """
    mode = request.mode or _mode(request.message) or "execution"
    context = _project_data(project)
    if (
        context.get("user_id", request.user_id) != request.user_id
        or context.get("project_id", request.project_id) != request.project_id
    ):
        raise ValueError("Project context must belong to the current user and project")
    clauses = _clauses(request.message)
    matching = [c for c in clauses if _mode(c) == mode]
    goal = (matching[-1] if matching else clauses[-1] if clauses else request.message)[:600]
    continuing = _has(r"\b(?:continue|resume|pick up where we left off)\b", request.message)
    if continuing and context.get("next_action"):
        goal = context["next_action"]
    elif continuing and context.get("goal"):
        goal = context["goal"]
    known, gaps = _relevant_understanding(request, belief, mode)
    knowledge = [f"{concept}: {belief.effective(concept, mode)}" for concept in [*known, *gaps]]
    resources = [c for c in clauses if _has(_TIME_PRESSURE, c)]
    if request.max_chars is not None:
        resources.append(f"Limit the reply to {request.max_chars} characters")
    if _audience_task(request.message):
        resources.append("Adapt the deliverable to the named audience without changing the user's profile")
    related = [e for e in belief.entries if e.lifecycle == "active" and e.applies_to(mode, request.context)]
    patterns = [
        f"{e.key}={e.value} (condition={e.condition or 'general'})"
        for e in related
        if e.category == "preference" and e.timescale != "turn"
    ]
    premises = [c for c in clauses if _has(r"\b(?:assum\w*|premises?|I thought|I meant|what I mean)\b", c)]
    representation = ". ".join(
        [*premises, *([f"Project stage: {context['stage']}"] if context.get("stage") else [])]
    )
    if not representation:
        representation = f"Current activity: {mode}. " + (
            f"Project goal: {context['goal']}" if context.get("goal") else goal
        )
    appraisal = AppraisalState()
    hypotheses: list[str] = []
    difficulty = [
        c
        for c in clauses
        if _has(
            rf"{_COMPLEXITY}|{_AFFECT}|\b(?:stuck|failed|won['’]t run|didn['’]t work|cannot proceed|can['’]t proceed)\b",
            c,
        )
    ]
    if difficulty:
        appraisal = AppraisalState(
            event=". ".join(difficulty),
            obstructed_goal=goal,
            expressed_affect=". ".join(c for c in difficulty if _has(_AFFECT, c)),
            perceived_control=". ".join(c for c in clauses if _has(_CONTROL, c)),
            available_next_step=context.get("next_action", "")
            or (goal if _execution_requested(request.message) else ""),
        )
        if _has(_COMPLEXITY, request.message):
            hypotheses.append(
                "Possible obstacles include information density, a missing connection, or delayed progress."
            )
    refs = ["request:" + request.turn_id, *(ref for entry in related for ref in entry.evidence_refs)]
    refs.extend(context.get("evidence_refs", []))
    for item in evidence or []:
        if (
            item.get("user_id", request.user_id) != request.user_id
            or item.get("project_id", request.project_id) != request.project_id
        ):
            continue
        reference = item.get("evidence_id") or item.get("id")
        if isinstance(reference, str):
            refs.append(reference)
    return UserSituation(
        goal=goal,
        context=request.context,
        task_representation=representation,
        knowledge=knowledge,
        conditional_patterns=patterns,
        resources=resources,
        appraisal=appraisal,
        hypotheses=hypotheses,
        evidence_refs=list(dict.fromkeys(refs)),
        interpretation_chain=[
            {
                "relation": "situation_to_goal",
                "situation": representation,
                "active_goal": goal,
                "evidence_refs": ["request:" + request.turn_id],
            },
            {
                "relation": "knowledge_to_gap",
                "usable_knowledge": known,
                "gaps": gaps,
                "evidence_refs": list(dict.fromkeys(refs)),
            },
            {
                "relation": "resources_to_support",
                "resources": resources,
                "obstructed_goal": appraisal.obstructed_goal,
                "conditions": [mode],
                "evidence_refs": ["request:" + request.turn_id],
            },
        ],
        hypothesis_observations=[
            {
                "hypothesis": hypothesis,
                "expected_observation": "Use subsequent task progress or a volunteered correction to distinguish causes",
                "status": "unknown",
                "evidence_refs": ["request:" + request.turn_id],
            }
            for hypothesis in hypotheses
        ],
    )


class StateUpdater:
    def __init__(self, store: Any):
        self.store = store

    def update(self, request: TurnRequest, evidence_id: str) -> UserBelief:
        # Explicit structured values win over extraction at the same scope/key.
        updates = {
            self.store._state_key(request, u): u
            for u in [*_extract_updates(request.message, request.concepts), *request.updates]
        }
        grounding = {}
        for update in updates.values():
            self.store.upsert_state(request, update, evidence_id)
            if update.category == "understanding":
                grounding[(update.concept_id or update.key, update.task_scope)] = update
        for update in grounding.values():
            if update.lifecycle == "active":
                status = "acknowledged" if update.value == "confirmed" else update.value
                self.store.record_grounding(
                    request,
                    update.concept_id or update.key,
                    status,
                    evidence_id,
                    request.message,
                    task_scope=update.task_scope,
                    aliases=update.concept_aliases,
                    gap=update.grounding_gap,
                    application_content=update.application_excerpt,
                )
        belief = self.store.load_belief(request)
        belief.situation = interpret_situation(request, belief)
        return belief

    def record_presented(self, prepared: PreparedTurn, reply: str, evidence_id: str) -> None:
        request = prepared.request
        belief = self.store.load_belief(request)
        for concept in dict.fromkeys(
            [*request.concepts, *prepared.needs.grounding_gaps, *prepared.needs.usable_background]
        ):
            canonical = normalize_concept(concept)
            if not _mentions_concept(reply, concept):
                continue
            self.store.record_grounding(
                request,
                concept,
                "presented",
                evidence_id,
                reply,
                task_scope=request.context.get("task_scope", ""),
            )
            existing = [
                e
                for e in belief.entries
                if e.category == "understanding" and (e.concept_id or normalize_concept(e.key)) == canonical
            ]
            if any(e.value in {"confirmed", "applied", "confused"} for e in existing):
                continue
            self.store.upsert_state(
                request,
                StateUpdate(
                    category="understanding",
                    key=concept,
                    value="presented",
                    timescale="project",
                    support="observed",
                    basis="observed",
                    dimension="knowledge",
                    task_scope=request.context.get("task_scope", ""),
                ),
                evidence_id,
            )


class NeedsBuilder:
    def build(
        self,
        request: TurnRequest,
        belief: UserBelief,
        project: Any = None,
        memory: list[dict[str, Any]] | None = None,
    ) -> InteractionNeeds:
        mode = request.mode or _mode(request.message) or "execution"
        if not belief.situation.goal or project is not None or memory is not None:
            belief.situation = interpret_situation(request, belief, project, memory)
        situation = belief.situation
        known, gaps = _relevant_understanding(request, belief, mode)
        for observation in situation.knowledge:
            match = re.fullmatch(r"(.+): (confirmed|acknowledged|applied|confused)", observation)
            if not match:
                continue
            concept, status = match.groups()
            if concept not in request.concepts and not _mentions_concept(request.message, concept):
                continue
            target = gaps if status == "confused" else known
            if concept not in target:
                target.append(concept)
        current = _current_preferences(request, mode)

        def preference(key: str, default: str) -> str:
            return current.get(key) or belief.effective(key, mode, default) or default

        urgent = any(_has(_TIME_PRESSURE, resource) for resource in situation.resources)
        budget = current.get("detail_budget") or (
            "compact" if urgent else preference("detail_budget", "normal")
        )
        if budget not in {"compact", "normal", "expanded"}:
            budget = "normal"
        depth = preference(
            "explanation_depth",
            "deep" if mode == "learning" else "minimal" if mode == "execution" else "standard",
        )
        if depth not in {"minimal", "standard", "deep"}:
            depth = "standard"
        density = preference(
            "information_density",
            "low" if mode == "learning" and (gaps or situation.hypotheses) else "moderate",
        )
        if density not in {"low", "moderate", "high"}:
            density = "moderate"
        max_chars = {"compact": 600, "normal": 1600, "expanded": 3200}[budget]
        stored_limit = belief.effective("max_chars", mode)
        if stored_limit and stored_limit.isdigit():
            max_chars = max(80, min(20000, int(stored_limit)))
        required = {
            "decision": ["Give a recommendation", "Explain the decisive reasons", "Give one validation step"],
            "learning": ["Explain the relevant mechanism", "Provide a concrete example"],
            "execution": ["Complete the requested task or give actionable steps"],
            "review": ["Check assumptions and evidence", "Identify problems and concrete corrections"],
            "support": ["Acknowledge the stated difficulty", "Offer a useful next step"],
        }[mode]
        if gaps and (mode != "execution" or _learning_requested(request.message)):
            required = [*required, *(f"Address the understanding gap: {gap}" for gap in gaps)]
        modes: list[Mode] = [mode]
        if _learning_requested(request.message) and "learning" not in modes:
            modes.append("learning")
        if _execution_requested(request.message) and "execution" not in modes:
            modes.append("execution")
        if (
            "learning" in modes
            and "execution" in modes
            and _has(
                rf"\b(?:explain|teach me)\b.{{0,120}}\b(?:then|and)\b.{{0,20}}{_EXECUTION}",
                request.message,
            )
        ):
            modes = ["learning", *(m for m in modes if m != "learning")]
        progress = {
            "decision": {"decision": "A recommendation tied to the user's current constraints"},
            "learning": {"understanding": "A usable connection for " + (", ".join(gaps) or situation.goal)},
            "execution": {"artifact": situation.goal},
            "review": {"assessment": "Identify consequential assumptions and a concrete correction"},
            "support": {"next_step": "A manageable step toward " + situation.goal},
        }[mode].copy()
        if "learning" in modes and "understanding" not in progress:
            progress["understanding"] = "Clarify the requested mechanism in the current task"
        if "execution" in modes and "artifact" not in progress:
            progress["artifact"] = situation.goal
            required.append("Produce the requested artifact or execution result")
        if _audience_task(request.message) and "understanding" in progress:
            progress["understanding"] = (
                "Help the named recipient understand without assessing the user's mastery"
            )
        if situation.appraisal.obstructed_goal:
            required.append(
                "Address the stated obstacle and make one useful step toward "
                + situation.appraisal.obstructed_goal
            )
        question = None
        ambiguity = request.message + " " + " ".join(_project_data(project).get("open_loops", []))
        uncertain = r"\b(?:uncertain|undecided|unsure|unclear|unresolved|not yet decided)\b"
        resolved_unit = any(
            _has(
                r"\b(?:use (?:individual|team|cluster) allocation|(?:assign|allocate|randomize) "
                r"(?:by (?:individual|team|cluster)|individually|each participant independently))\b",
                clause,
            )
            and not _has(rf"\?|{uncertain}|{_NEGATED}", clause)
            for clause in _clauses(request.message)
        )
        if (
            not resolved_unit
            and _has(r"\bindividuals?\b", ambiguity)
            and _has(r"\b(?:teams?|clusters?)\b", ambiguity)
            and _has(uncertain, ambiguity)
        ):
            question = "Should we assign participants individually or keep everyone on the same team together?"
            required.append(
                "Complete input validation and other independent work while awaiting the allocation-unit answer"
            )
        return InteractionNeeds(
            task_goal=situation.goal,
            support_mode=mode,
            support_modes=modes,
            required_content=required,
            grounding_gaps=gaps,
            usable_background=known,
            max_chars=request.max_chars if request.max_chars is not None else max_chars,
            detail_budget=budget,
            explanation_depth=depth,
            information_density=density,
            desired_progress=progress,
            question=question,
            initiative="clarify" if question else "proceed",
            hard_max_chars=request.max_chars is not None,
            active_needs=[
                {
                    "need": item,
                    "priority": "primary" if index == 0 else "secondary",
                    "reason_refs": situation.evidence_refs,
                }
                for index, item in enumerate(required)
            ],
            initiative_reason=(
                "The allocation unit determines whether participants must stay together"
                if question
                else "The current goal permits useful progress without an additional answer"
            ),
            independent_work=["Validate inputs and prepare a configurable workflow"] if question else [],
        )


class PolicySelector:
    def __init__(self, store: Any = None):
        self.store = store

    def select(self, request: TurnRequest, belief: UserBelief, needs: InteractionNeeds) -> ResponsePlan:
        mode = needs.support_mode
        defaults = {
            "decision": "conclusion_first",
            "learning": "example_first",
            "execution": "steps",
            "review": "evidence_first",
            "support": "direct",
        }
        candidates = {
            "decision": ["conclusion_first", "evidence_first"],
            "learning": ["example_first", "steps"],
            "execution": ["steps", "direct"],
            "review": ["evidence_first", "conclusion_first"],
            "support": ["direct", "steps"],
        }[mode]
        current = _current_preferences(request, mode)
        structure = current.get("structure") or belief.effective("structure", mode)
        explicit_structure = structure in {
            "conclusion_first",
            "steps",
            "example_first",
            "evidence_first",
            "direct",
        }
        if not explicit_structure:
            effects = self.store.policy_scores(request.user_id, mode) if self.store else {}
            structure = max(
                candidates,
                key=lambda item: (
                    (0.2 if item == defaults[mode] else 0.0) + max(0.0, min(1.0, effects.get(item, 0.5)))
                ),
            )
        explaining = "learning" in (needs.support_modes or [mode])
        support = [f"Focus explanation on: {gap}" for gap in needs.grounding_gaps] if explaining else []
        if (
            explaining
            or current.get("examples") == "required"
            or belief.effective("examples", mode) == "required"
        ):
            support.append("Use one concrete example tied to the current task")
        if needs.usable_background:
            support.append("Build on confirmed understanding and skip repeated introductions")
        actions_by_mode = {
            "decision": ["recommend", "explain_decisive_reason", "propose_validation"],
            "learning": ["explain_gap", "connect_to_known_background"],
            "execution": ["execute_task", "produce_artifact", "verify_result"],
            "review": ["inspect_assumptions", "identify_consequential_issue", "propose_correction"],
            "support": ["acknowledge_stated_difficulty", "offer_manageable_next_step"],
        }
        actions = list(
            dict.fromkeys(
                action for selected in (needs.support_modes or [mode]) for action in actions_by_mode[selected]
            )
        )
        if belief.situation.appraisal.obstructed_goal:
            actions.append("resolve_stated_obstacle")
        if needs.question:
            actions = ["ask_one_material_question", "complete_independent_work", *actions]
        observations = [
            "Record delivered actions and available results. Leave user outcomes unknown until there is evidence."
        ]
        if explaining:
            observations.append(
                "If later volunteered, record the user's acknowledgment or application separately from presentation"
            )
        if "execution" in (needs.support_modes or [mode]):
            observations.append("Check tool results and verify that the requested artifact exists")
        checks = ["Required content is actually delivered", "Claims of execution match available tool results"]
        if needs.hard_max_chars:
            checks.append("Respect the explicit character limit")
        evidence_refs = list(
            dict.fromkeys(
                [
                    *(
                        ref
                        for entry in belief.entries
                        if entry.lifecycle == "active" and entry.applies_to(mode, belief.context)
                        for ref in entry.evidence_refs
                    ),
                    *belief.situation.evidence_refs,
                ]
            )
        )
        return ResponsePlan(
            task_goal=needs.task_goal,
            support_mode=mode,
            structure=structure,
            must_cover=needs.required_content,
            explanation_support=support,
            usable_background=needs.usable_background,
            max_chars=needs.max_chars,
            detail_budget=needs.detail_budget,
            explanation_depth=needs.explanation_depth,
            information_density=needs.information_density,
            initiative=needs.initiative,
            evidence_refs=evidence_refs,
            hard_max_chars=needs.hard_max_chars,
            content_actions=actions,
            scaffolding=support,
            desired_progress=needs.desired_progress,
            expected_observation=observations,
            checks=checks,
            question=needs.question,
            constraints=explicit_constraints(request.message),
            candidates=[
                SupportCandidate(
                    candidate_id="local:" + choice,
                    structure=choice,
                    content_actions=actions,
                    benefits=(
                        ["Matches an applicable explicit presentation requirement"]
                        if explicit_structure and choice == structure
                        else ["Provides the current task's required content with " + choice]
                    ),
                    costs=(
                        ["May delay action with background"]
                        if choice == "evidence_first" and mode == "execution"
                        else ["No additional clarification turn required"]
                        if not needs.question
                        else ["One answer is needed for the dependent decision"]
                    ),
                    evidence_refs=evidence_refs,
                    selected=choice == structure,
                )
                for choice in list(dict.fromkeys([structure, *candidates]))[:3]
            ],
            selection_reason=(
                "Use the current or applicable declared preference"
                if explicit_structure
                else "Use task fit and observed presentation scores without assuming a benefit to the user"
            ),
            initiative_reason=needs.initiative_reason,
            independent_work=needs.independent_work,
        )


def _reported_success(text: str) -> bool:
    # A question, condition, or caveat makes a bare success phrase inconclusive.
    if _has(
        r"\?|\b(?:if|when|whether|suppose|assuming|once|unless|not|never|no|failed|fails|"
        r"unsuccessful|crashes|crashed|with errors|without success|[a-z]+n['’]t)\b",
        text,
    ):
        return False
    return _has(
        r"\b(?:(?:it|the script|the program) (?:now )?runs|ran successfully|"
        r"(?:task|job) (?:is |was |has been )?(?:complete|completed)|"
        r"(?:I|we) completed the (?:task|job))\b",
        text,
    )


class FeedbackUpdater:
    def __init__(self, store: Any = None):
        self.store = store

    def interpret(
        self, feedback: FeedbackRequest, record: InteractionRecord, evidence_id: str
    ) -> FeedbackDiagnosis:
        if feedback.user_id != record.prepared.request.user_id or feedback.record_id != record.record_id:
            raise ValueError("Feedback must reference an interaction belonging to this user")
        text = feedback.text
        concepts = [feedback.concept] if feedback.concept else record.prepared.request.concepts
        updates = _extract_updates(text, concepts)
        understanding = [u for u in updates if u.category == "understanding"]
        preferences = [u for u in updates if u.category == "preference"]
        complaint = _has(
            rf"{_COMPLEXITY}|\b(?:too (?:long|much|many|verbose|wordy|dense|brief|short|detailed)|"
            r"(?:didn['’]t|did not|doesn['’]t|does not) (?:follow|match|meet))\b",
            text,
        )
        if (
            feedback.target == "understanding"
            and feedback.concept
            and feedback.value in {"presented", "confirmed", "applied", "confused"}
        ):
            understanding = [
                StateUpdate(
                    category="understanding", key=feedback.concept, value=feedback.value, timescale="project"
                )
            ]
        if feedback.target == "preference" and not preferences and feedback.value:
            value_keys = {
                **dict.fromkeys(
                    ["conclusion_first", "steps", "example_first", "evidence_first", "direct"], "structure"
                ),
                **dict.fromkeys(["compact", "normal", "expanded"], "detail_budget"),
                **dict.fromkeys(["minimal", "standard", "deep"], "explanation_depth"),
                **dict.fromkeys(["low", "moderate", "high"], "information_density"),
            }
            if feedback.value in value_keys:
                preferences = [
                    StateUpdate(category="preference", key=value_keys[feedback.value], value=feedback.value)
                ]
        targets = [feedback.target] if feedback.target else []
        execution_defect = bool(record.check.violations) and (complaint or feedback.success is False)
        if execution_defect:
            targets.append("execution")
        if _has(r"\b(?:incorrect|wrong|premises?|miscalculated|calculation error|factual error)\b", text):
            targets.append("task_content")
        if understanding:
            targets.append("understanding")
        if preferences:
            targets.append("preference")
        if feedback.success is not None and not execution_defect:
            targets.append("policy_effect")
        targets = list(dict.fromkeys(targets)) or ["ambiguous"]
        target = targets[0]
        # Distinct corrections coexist. Neither complaints nor inferred causes
        # create a durable preference or understanding claim by themselves.
        updates = [*understanding, *preferences]
        if "timescale" in feedback.model_fields_set:
            updates = [u.model_copy(update={"timescale": feedback.timescale}) for u in updates]
        if feedback.condition is not None:
            updates = [u.model_copy(update={"condition": feedback.condition}) for u in updates]
        explanations = {
            "understanding": "Update the named concept only. Acknowledgment alone does not prove application.",
            "preference": "Apply the explicit interaction preference at its stated scope.",
            "task_content": "Recheck the facts or premises without inferring a personal preference.",
            "execution": "The reply violated the plan. Repair delivery without penalizing the selected strategy.",
            "policy_effect": "Record the explicit task outcome against the strategy actually delivered.",
            "ambiguous": "The cause is uncertain. Leave durable state unchanged.",
        }
        repairs = {
            "understanding": "Repair only the stated understanding gap and build on confirmed concepts.",
            "preference": "Revise the response using the user's stated preference.",
            "task_content": "Verify the corrected premise and revise affected conclusions.",
            "execution": "Revise the response to satisfy the original plan and the reported execution problem.",
            "policy_effect": "Continue from the reported outcome.",
            "ambiguous": "Offer a next step that helps across the plausible causes and leave the cause open.",
        }
        if complaint and target == "ambiguous":
            if record.prepared.needs.support_mode == "learning":
                repairs["ambiguous"] = (
                    "Introduce fewer concepts at once. Explain one missing connection with a concrete example "
                    "and continue the task without requiring a quiz."
                )
            elif record.prepared.needs.support_mode == "execution":
                repairs["ambiguous"] = (
                    "Deliver the next executable step or smallest useful artifact first. "
                    "Reduce background and proceed without asking about preferences."
                )
        outcome = dict(feedback.outcome)
        if feedback.success is not None:
            outcome["user_reported_success"] = feedback.success
        if feedback.success is not False and _reported_success(text):
            outcome.setdefault("task_result", "success")
        updates = [
            u.model_copy(update={"evidence_refs": list(dict.fromkeys([*u.evidence_refs, evidence_id]))})
            for u in updates
        ]
        return FeedbackDiagnosis(
            feedback_id=feedback.feedback_id,
            record_id=record.record_id,
            target=target,
            targets=targets,
            explanation=" ".join(explanations[t] for t in targets),
            updates=updates,
            evidence_refs=["interaction:" + record.record_id, evidence_id],
            repair_instruction=" ".join(repairs[t] for t in targets),
            outcome=outcome,
        )
