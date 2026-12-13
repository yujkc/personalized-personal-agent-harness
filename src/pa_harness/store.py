"""Evidence-backed state and interaction persistence, separate from host memory."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from pa_harness.memory import experience_observation, normalize_concept, referenced_ids
from pa_harness.models import (
    FeedbackDiagnosis,
    InteractionRecord,
    ProjectProgress,
    ProjectUpdate,
    StateEntry,
    StateUpdate,
    TurnRequest,
    UserBelief,
    new_id,
    now,
)
from pa_harness.retrieval import LocalONNXEncoder, PurposeRetriever, SemanticEncoder


class EvidenceMemory:
    """SQLite evidence ledger. All public lookups require an owner identity."""

    def __init__(self, path: str | Path, *, encoder: SemanticEncoder | None = None,
                 retriever: PurposeRetriever | None = None) -> None:
        if retriever is not None and encoder is not None:
            raise ValueError("Pass an encoder or an existing retriever, not both")
        self.path = Path(path) if str(path) != ":memory:" else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS evidence (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS evidence_owner ON evidence(user_id, project_id);
            CREATE TABLE IF NOT EXISTS state (
                user_id TEXT NOT NULL, scope TEXT NOT NULL, scope_id TEXT NOT NULL,
                category TEXT NOT NULL, key TEXT NOT NULL, condition TEXT NOT NULL,
                body TEXT NOT NULL,
                PRIMARY KEY(user_id, scope, scope_id, category, key, condition)
            );
            CREATE TABLE IF NOT EXISTS interactions (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                session_id TEXT NOT NULL, mode TEXT NOT NULL, body TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS interaction_owner
                ON interactions(user_id, project_id, created_at);
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, record_id TEXT NOT NULL,
                request TEXT NOT NULL, diagnosis TEXT NOT NULL,
                FOREIGN KEY(record_id) REFERENCES interactions(id)
            );
            CREATE TABLE IF NOT EXISTS policy_effects (
                user_id TEXT NOT NULL, mode TEXT NOT NULL, structure TEXT NOT NULL,
                successes INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(user_id, mode, structure)
            );
        """)
        self._migrate()
        self._migrate_v3()
        reason = ""
        if encoder is None and retriever is None:
            directory = None
            settings_path = self.path.parent / "settings.json" if self.path else None
            if settings_path is not None and settings_path.is_file():
                try:
                    directory = json.loads(settings_path.read_text()).get("memory_encoder_dir")
                    if directory and not Path(directory).expanduser().is_absolute():
                        directory = settings_path.parent / directory
                except (ValueError, OSError, AttributeError) as exc:
                    reason = f"Invalid memory settings: {exc}"
            directory = directory or os.environ.get("PA_HARNESS_ENCODER_DIR")
            if directory:
                try:
                    encoder = LocalONNXEncoder(directory)
                except Exception as exc:  # noqa: BLE001 — keep local recall available on encoder failure
                    # ONNX Runtime's InvalidProtobuf/RuntimeException derive
                    # directly from Exception, not RuntimeError. Local model
                    # failure must preserve an explicitly degraded memory path.
                    reason = f"Local semantic encoder unavailable: {type(exc).__name__}: {exc}"
        # A host may reopen the same user's database between operations while
        # retaining its bounded, text-keyed embedding cache. No rows, candidate
        # lists, ownership decisions, or SQLite connection live in this cache.
        self.retriever = retriever if retriever is not None else PurposeRetriever(encoder, degraded_reason=reason)

    @property
    def retrieval_status(self) -> dict[str, Any]:
        return dict(self.retriever.status)

    def _migrate(self) -> None:
        """Atomically seed v2 history from surviving v1 snapshots, never invent it."""
        statements = (
            "CREATE TABLE IF NOT EXISTS memory_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
            """CREATE TABLE IF NOT EXISTS state_revisions (
                entry_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, scope TEXT NOT NULL,
                scope_id TEXT NOT NULL, category TEXT NOT NULL, key TEXT NOT NULL,
                condition TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
                UNIQUE(user_id, scope, scope_id, category, key, condition, version)
            )""",
            """CREATE TABLE IF NOT EXISTS state_mutations (
                user_id TEXT NOT NULL, scope TEXT NOT NULL, scope_id TEXT NOT NULL,
                category TEXT NOT NULL, key TEXT NOT NULL, condition TEXT NOT NULL,
                evidence_id TEXT NOT NULL, signature TEXT NOT NULL, entry_id TEXT NOT NULL,
                PRIMARY KEY(user_id, scope, scope_id, category, key, condition, evidence_id),
                FOREIGN KEY(entry_id) REFERENCES state_revisions(entry_id)
            )""",
            """CREATE TABLE IF NOT EXISTS grounding_events (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                turn_id TEXT NOT NULL, concept TEXT NOT NULL, status TEXT NOT NULL,
                evidence_id TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(user_id, project_id, concept, evidence_id),
                FOREIGN KEY(evidence_id) REFERENCES evidence(id)
            )""",
            """CREATE INDEX IF NOT EXISTS grounding_owner
                ON grounding_events(user_id, project_id, concept)""",
            """CREATE TABLE IF NOT EXISTS projects (
                user_id TEXT NOT NULL, project_id TEXT NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(user_id, project_id)
            )""",
            """CREATE TABLE IF NOT EXISTS project_revisions (
                user_id TEXT NOT NULL, project_id TEXT NOT NULL, version INTEGER NOT NULL,
                evidence_id TEXT NOT NULL, signature TEXT NOT NULL, body TEXT NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY(user_id, project_id, version),
                UNIQUE(user_id, project_id, evidence_id),
                FOREIGN KEY(evidence_id) REFERENCES evidence(id)
            )""",
        )
        with self.transaction():
            for statement in statements:
                self._db.execute(statement)
            version = self._db.execute("SELECT value FROM memory_meta WHERE key='schema_version'").fetchone()
            if version is not None and int(version["value"]) >= 2:
                return
            for row in self._db.execute("SELECT * FROM state").fetchall():
                body = json.loads(row["body"])
                body.setdefault("basis", {"explicit": "declared", "observed": "observed",
                                           "tentative": "inferred"}.get(body.get("support"), "declared"))
                entry = StateEntry.model_validate(body)
                key = tuple(row[name] for name in ("user_id", "scope", "scope_id", "category", "key", "condition"))
                self._db.execute("INSERT INTO state_revisions VALUES (?,?,?,?,?,?,?,?,?)",
                                 (entry.entry_id, *key, entry.version, entry.model_dump_json()))
                self._db.execute("UPDATE state SET body=? WHERE user_id=? AND scope=? AND scope_id=? AND category=? AND key=? AND condition=?",
                                 (entry.model_dump_json(), *key))
                # v1 retained only the latest understanding snapshot. Its evidence
                # supports one event, not a reconstruction of previously lost events.
                if entry.category == "understanding" and entry.value in {"presented", "confirmed", "acknowledged", "applied", "confused"}:
                    project_id = entry.project_id
                    for ref in reversed(entry.evidence_refs):
                        event = self.get_event(entry.user_id, ref)
                        if event is not None and (project_id is None or event["project_id"] == project_id):
                            self._db.execute("""INSERT OR IGNORE INTO grounding_events VALUES (?,?,?,?,?,?,?,?,?)""", (
                                "legacy:" + entry.entry_id, entry.user_id, event["project_id"],
                                entry.turn_id or "", entry.key, "acknowledged" if entry.value == "confirmed" else entry.value,
                                ref, entry.value, entry.updated_at,
                            ))
                            break
            for row in self._db.execute("SELECT * FROM interactions").fetchall():
                identity = "interaction:" + row["id"]
                if self.get_event(row["user_id"], identity) is None:
                    self.record_event(row["user_id"], row["project_id"], "interaction",
                                      json.loads(row["body"]), identity)
            self._db.execute("INSERT OR REPLACE INTO memory_meta VALUES ('schema_version', '2')")

    def _migrate_v3(self) -> None:
        """Add provenance, derived experience and task-scoped grounding atomically."""
        with self.transaction():
            self._db.execute("""CREATE TABLE IF NOT EXISTS evidence_sources (
                event_id TEXT NOT NULL, source_id TEXT NOT NULL,
                PRIMARY KEY(event_id,source_id),
                FOREIGN KEY(event_id) REFERENCES evidence(id), FOREIGN KEY(source_id) REFERENCES evidence(id))""")
            self._db.execute("""CREATE TABLE IF NOT EXISTS concept_aliases (
                user_id TEXT NOT NULL, project_id TEXT NOT NULL, alias TEXT NOT NULL,
                concept_id TEXT NOT NULL, evidence_id TEXT NOT NULL,
                PRIMARY KEY(user_id,project_id,alias), FOREIGN KEY(evidence_id) REFERENCES evidence(id))""")
            self._db.execute("""CREATE TABLE IF NOT EXISTS memory_experiences (
                user_id TEXT NOT NULL, project_id TEXT NOT NULL, record_id TEXT NOT NULL,
                version INTEGER NOT NULL, signature TEXT NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(user_id,project_id,record_id))""")
            version = int(self._db.execute("SELECT value FROM memory_meta WHERE key='schema_version'").fetchone()["value"])
            if version >= 3:
                return
            self._db.execute("ALTER TABLE grounding_events RENAME TO grounding_events_v2")
            self._db.execute("DROP INDEX IF EXISTS grounding_owner")
            self._db.execute("""CREATE TABLE grounding_events (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                turn_id TEXT NOT NULL, concept TEXT NOT NULL, status TEXT NOT NULL,
                evidence_id TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,
                concept_id TEXT NOT NULL, task_scope TEXT NOT NULL, gap TEXT NOT NULL,
                application_content TEXT NOT NULL,
                UNIQUE(user_id,project_id,concept_id,task_scope,evidence_id),
                FOREIGN KEY(evidence_id) REFERENCES evidence(id))""")
            for row in self._db.execute("SELECT * FROM grounding_events_v2 ORDER BY rowid").fetchall():
                canonical = normalize_concept(row["concept"])
                # Preserve all old observations even if old aliases collide. A
                # migration never invents that two differently recorded events agree.
                collision = self._db.execute("""SELECT 1 FROM grounding_events WHERE
                    user_id=? AND project_id=? AND concept_id=? AND task_scope='' AND evidence_id=?""",
                    (row["user_id"], row["project_id"], canonical, row["evidence_id"])).fetchone()
                if collision:
                    canonical = canonical + "#legacy:" + row["id"]
                self._db.execute("INSERT INTO grounding_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    row["id"], row["user_id"], row["project_id"], row["turn_id"], row["concept"],
                    "acknowledged" if row["status"] == "confirmed" else row["status"],
                    row["evidence_id"], row["content"], row["created_at"], canonical, "", "", ""))
            self._db.execute("DROP TABLE grounding_events_v2")
            self._db.execute("CREATE INDEX grounding_owner ON grounding_events(user_id,project_id,concept_id,task_scope)")
            for row in self._db.execute("SELECT * FROM evidence ORDER BY rowid").fetchall():
                self._link_sources(row["user_id"], row["project_id"], row["kind"],
                                   json.loads(row["payload"]), row["id"], None)
            # Replay signatures include model defaults; materialize new defaults
            # during the schema upgrade so a pre-upgrade request still replays.
            for row in self._db.execute("SELECT rowid,signature FROM state_mutations").fetchall():
                signature = json.loads(row["signature"])
                signature["update"] = StateUpdate.model_validate(signature["update"]).model_dump()
                self._db.execute("UPDATE state_mutations SET signature=? WHERE rowid=?",
                                 (self._signature(signature), row["rowid"]))
            for row in self._db.execute("SELECT * FROM state WHERE category='understanding'").fetchall():
                canonical = normalize_concept(row["key"])
                identity = tuple(row[k] for k in ("user_id", "scope", "scope_id", "category"))
                conflict = self._db.execute("SELECT 1 FROM state WHERE user_id=? AND scope=? AND scope_id=? AND category=? AND key=? AND condition=?",
                                            (*identity, canonical, row["condition"])).fetchone()
                if canonical != row["key"] and not conflict:
                    for table in ("state", "state_revisions", "state_mutations"):
                        self._db.execute(f"UPDATE {table} SET key=? WHERE user_id=? AND scope=? AND scope_id=? AND category=? AND key=? AND condition=?",
                                         (canonical, *identity, row["key"], row["condition"]))
            self._db.execute("UPDATE memory_meta SET value='3' WHERE key='schema_version'")

    @contextmanager
    def transaction(self) -> Iterator[None]:
        # Reserve a writer before reading versions: two connections must not both
        # read an old snapshot and then fail to upgrade a deferred transaction.
        # Savepoints retain engine-level atomic updates across nested store methods.
        with self._lock:
            outer = not self._db.in_transaction
            if outer:
                self._db.execute("BEGIN IMMEDIATE")
            token = "sp_" + new_id()
            self._db.execute(f"SAVEPOINT {token}")
            try:
                yield
            except BaseException:
                self._db.execute(f"ROLLBACK TO {token}")
                self._db.execute(f"RELEASE {token}")
                if outer:
                    self._db.execute("ROLLBACK")
                raise
            else:
                self._db.execute(f"RELEASE {token}")
                if outer:
                    self._db.execute("COMMIT")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def record_event(self, user_id: str, project_id: str, kind: str,
                     payload: dict[str, Any], event_id: str | None = None,
                     *, source_refs: list[str] | None = None) -> str:
        identity = event_id or new_id()
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.transaction():
            row = self._db.execute("SELECT * FROM evidence WHERE id=?", (identity,)).fetchone()
            if row is not None:
                if (row["user_id"], row["project_id"], row["kind"], row["payload"]) != (user_id, project_id, kind, encoded):
                    raise ValueError("Evidence ID already belongs to a different event")
                self._link_sources(user_id, project_id, kind, payload, identity, source_refs, replay=True)
                return identity
            self._db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?)",
                             (identity, user_id, project_id, kind, encoded, now()))
            self._link_sources(user_id, project_id, kind, payload, identity, source_refs)
        return identity

    def _link_sources(self, user_id: str, project_id: str, kind: str, payload: dict[str, Any],
                      event_id: str, refs: list[str] | None, *, replay: bool = False) -> None:
        # During the v1 -> v2 migration source tables do not exist yet.
        if not self._db.execute("SELECT 1 FROM sqlite_master WHERE name='evidence_sources'").fetchone():
            return
        derived = kind in {"interpretation", "feedback_interpretation", "experience_summary", "summary",
                           "outcome_observation", "support_outcome", "belief_delta"}
        sources = list(refs) if refs is not None else (referenced_ids(payload) if derived else [])
        if refs is None and kind == "interpretation" and event_id.startswith("interpretation:"):
            sources.append("request:" + event_id.removeprefix("interpretation:"))
        if refs is None and kind == "support_outcome" and event_id.startswith("outcome:"):
            sources.append("feedback:" + event_id.removeprefix("outcome:"))
        accepted = []
        for source in dict.fromkeys(sources):
            event = self.get_event(user_id, source)
            if source == event_id or event is None or event["project_id"] != project_id:
                if refs is not None:
                    raise ValueError("Derived evidence sources must exist in the same user/project and cannot be self")
                continue
            if event_id in self.evidence_roots(user_id, [source]):
                raise ValueError("Evidence provenance cannot contain cycles")
            accepted.append(source)
        if replay:
            previous = [row["source_id"] for row in self._db.execute(
                "SELECT source_id FROM evidence_sources WHERE event_id=? ORDER BY source_id", (event_id,)).fetchall()]
            if refs is not None and sorted(accepted) != previous:
                raise ValueError("Evidence provenance is immutable")
            return
        for source in accepted:
            self._db.execute("INSERT OR IGNORE INTO evidence_sources VALUES (?,?)", (event_id, source))

    def evidence_roots(self, user_id: str, refs: list[str]) -> list[str]:
        """Resolve derivations to original observations; one source counts once.

        Unattributed model summaries are not independent evidence. Other projects
        are not read here except for caller-supplied IDs owned by this user.
        """
        roots, visiting = [], set()
        derived = {"interpretation", "feedback_interpretation", "experience_summary", "summary", "outcome_observation", "belief_delta"}

        def visit(identity: str) -> None:
            event = self.get_event(user_id, identity)
            if event is None:
                raise ValueError("Unknown evidence root or owner")
            if identity in visiting:
                raise ValueError("Evidence provenance cannot contain cycles")
            visiting.add(identity)
            with self._lock:
                sources = self._db.execute("SELECT source_id FROM evidence_sources WHERE event_id=? ORDER BY source_id",
                                           (identity,)).fetchall()
            if sources:
                for source in sources:
                    visit(source["source_id"])
            elif event["kind"] not in derived:
                roots.append(identity)
            visiting.remove(identity)

        for ref in refs:
            visit(ref)
        return list(dict.fromkeys(roots))

    def get_event(self, user_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM evidence WHERE id=? AND user_id=?", (event_id, user_id)).fetchone()
        if row is None:
            return None
        return {**dict(row), "payload": json.loads(row["payload"])}

    def _require_evidence(self, request: TurnRequest, evidence_id: str, *, current_turn: bool = False) -> dict[str, Any]:
        evidence = self.get_event(request.user_id, evidence_id)
        if evidence is None or evidence["project_id"] != request.project_id:
            raise ValueError("Updates require evidence from the same user and project")
        if current_turn:
            payload = evidence["payload"]
            turn_id = None
            if evidence["kind"] == "request":
                turn_id = payload.get("turn_id")
            elif evidence["kind"] in {"feedback", "interaction", "support_outcome"}:
                turn_id = payload.get("record_id")
            if turn_id is not None and turn_id != request.turn_id:
                raise ValueError("An event from another turn cannot be applied as current-turn evidence")
        return evidence

    def _state_key(self, request: TurnRequest, update: StateUpdate) -> tuple[str, ...]:
        scope_id = {"persistent": "", "project": request.project_id, "turn": request.turn_id}[update.timescale]
        condition = update.condition or ""
        if update.conditions or update.task_scope:
            condition = self._signature({"mode": update.condition, "conditions": update.conditions,
                                         "task_scope": update.task_scope})
        key = (self.canonical_concept(request.user_id, request.project_id, update.concept_id or update.key)
               if update.category == "understanding" else update.key)
        if update.category == "understanding":
            with self._lock:
                existing = self._db.execute("SELECT key FROM state WHERE user_id=? AND scope=? AND scope_id=? AND category=? AND condition=? ORDER BY rowid DESC",
                                            (request.user_id, update.timescale, scope_id, update.category, condition)).fetchall()
            key = next((row["key"] for row in existing
                        if self.canonical_concept(request.user_id, request.project_id, row["key"]) == key), key)
        return (request.user_id, update.timescale, scope_id, update.category, key, condition)

    @staticmethod
    def _signature(value: dict[str, Any]) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def upsert_state(self, request: TurnRequest, update: StateUpdate, evidence_id: str) -> StateEntry:
        key = self._state_key(request, update)
        signature = self._signature({"project_id": request.project_id, "turn_id": request.turn_id,
                                     "update": update.model_dump()})
        with self.transaction():
            self._require_evidence(request, evidence_id, current_turn=True)
            for ref in [*update.evidence_refs, *update.counterevidence_refs, *update.observed_effect_refs]:
                self._require_evidence(request, ref)
            replay = self._db.execute("""
                SELECT signature, entry_id FROM state_mutations
                WHERE user_id=? AND scope=? AND scope_id=? AND category=? AND key=? AND condition=? AND evidence_id=?
            """, (*key, evidence_id)).fetchone()
            if replay is not None:
                if replay["signature"] != signature:
                    raise ValueError("Evidence was already applied with a different state update")
                previous_result = self._db.execute("SELECT body FROM state_revisions WHERE entry_id=?",
                                                   (replay["entry_id"],)).fetchone()
                return self._read_entry(previous_result["body"])
            previous = self._db.execute(
                "SELECT body FROM state WHERE user_id=? AND scope=? AND scope_id=? AND category=? AND key=? AND condition=?", key,
            ).fetchone()
            old = self._read_entry(previous["body"]) if previous else None
            if old is not None and update.timescale == "turn" and old.project_id != request.project_id:
                raise ValueError("A turn identity cannot be reused across projects")
            if update.base_version is not None and update.base_version != (old.version if old else 0):
                raise ValueError("State version conflict")
            refs = list(dict.fromkeys([*(old.evidence_refs if old else []), *update.evidence_refs, evidence_id]))
            fields = update.model_dump(exclude={"evidence_refs", "base_version"})
            if update.category == "understanding":
                fields["concept_id"] = self.canonical_concept(request.user_id, request.project_id, update.concept_id or update.key)
            fields["counterevidence_refs"] = list(dict.fromkeys([
                *(old.counterevidence_refs if old else []), *update.counterevidence_refs]))
            fields["observed_effect_refs"] = list(dict.fromkeys([
                *(old.observed_effect_refs if old else []), *update.observed_effect_refs]))
            roots = self.evidence_roots(request.user_id, refs)
            old_roots = self.evidence_roots(request.user_id, old.evidence_refs) if old else []
            # A parser or summary cannot manufacture an increase in support.
            if old and "support_strength" not in update.model_fields_set:
                fields["support_strength"] = old.support_strength
            if old and not (set(roots) - set(old_roots)):
                rank = {"weak": 0, "moderate": 1, "strong": 2}
                if rank[fields["support_strength"]] > rank[old.support_strength]:
                    fields["support_strength"] = old.support_strength
            if not roots:
                fields["support_strength"] = "weak"
            observed_times = [self.get_event(request.user_id, ref)["created_at"] for ref in roots]
            fields["last_observed_at"] = max(observed_times) if observed_times else None
            if "basis" not in update.model_fields_set:
                fields["basis"] = {"explicit": "declared", "observed": "observed", "tentative": "inferred"}[update.support]
            if (old is not None and old.lifecycle == "active" and old.basis == "declared"
                    and fields["basis"] == "inferred" and update.timescale != "turn"
                    and (update.value != old.value or update.lifecycle != old.lifecycle)):
                raise ValueError("Inferred state cannot replace a declared claim without stronger evidence")
            if old is not None and old.basis == "declared" and fields["basis"] == "inferred" and update.value == old.value:
                # An additional tentative observation does not erase a declaration.
                fields["basis"], fields["support"] = old.basis, old.support
            entry = StateEntry(
                **fields, entry_id=new_id(), version=old.version + 1 if old else 1,
                revision_of=old.entry_id if old else None,
                user_id=request.user_id,
                project_id=request.project_id if update.timescale != "persistent" else None,
                turn_id=request.turn_id if update.timescale == "turn" else None,
                evidence_refs=refs, evidence_root_refs=roots, updated_at=now(),
            )
            self._db.execute("INSERT INTO state_revisions VALUES (?,?,?,?,?,?,?,?,?)",
                             (entry.entry_id, *key, entry.version, entry.model_dump_json()))
            self._db.execute("INSERT OR REPLACE INTO state VALUES (?,?,?,?,?,?,?)", (*key, entry.model_dump_json()))
            self._db.execute("INSERT INTO state_mutations VALUES (?,?,?,?,?,?,?,?,?)",
                             (*key, evidence_id, signature, entry.entry_id))
        return entry

    def _read_entry(self, encoded: str) -> StateEntry:
        entry = StateEntry.model_validate_json(encoded)
        if entry.category == "understanding":
            entry = entry.model_copy(update={"concept_id": self.canonical_concept(
                entry.user_id, entry.project_id or "", entry.concept_id or entry.key)})
        if entry.evidence_refs and not entry.evidence_root_refs:
            valid = [ref for ref in entry.evidence_refs if self.get_event(entry.user_id, ref) is not None]
            roots = self.evidence_roots(entry.user_id, valid)
            entry = entry.model_copy(update={
                "evidence_root_refs": roots,
                "last_observed_at": entry.last_observed_at or max(
                    (self.get_event(entry.user_id, ref)["created_at"] for ref in roots), default=None),
            })
        return entry

    def load_belief(self, request: TurnRequest) -> UserBelief:
        with self._lock:
            rows = self._db.execute("""
                SELECT body FROM state WHERE user_id=? AND
                (scope='persistent' OR (scope='project' AND scope_id=?) OR (scope='turn' AND scope_id=?))
                ORDER BY rowid
            """, (request.user_id, request.project_id, request.turn_id)).fetchall()
        entries = [self._read_entry(r["body"]) for r in rows]
        return UserBelief(user_id=request.user_id, project_id=request.project_id, turn_id=request.turn_id,
                          context=request.context,
                          entries=[e for e in entries if e.lifecycle == "active"
                                   and (e.timescale == "persistent" or e.project_id == request.project_id)])

    def state_history(self, request: TurnRequest, key: str | None = None) -> list[StateEntry]:
        with self._lock:
            rows = self._db.execute("""
                SELECT r.body, s.body AS current_body FROM state_revisions r
                JOIN state s ON s.user_id=r.user_id AND s.scope=r.scope AND s.scope_id=r.scope_id
                    AND s.category=r.category AND s.key=r.key AND s.condition=r.condition
                WHERE r.user_id=? AND
                    (r.scope='persistent' OR (r.scope='project' AND r.scope_id=?) OR (r.scope='turn' AND r.scope_id=?))
                    ORDER BY r.rowid
            """, (request.user_id, request.project_id, request.turn_id)).fetchall()
        entries = []
        for row in rows:
            entry = self._read_entry(row["body"])
            if entry.timescale != "persistent" and entry.project_id != request.project_id:
                continue
            if key is not None and entry.key != key and not (
                    entry.category == "understanding" and entry.concept_id == self.canonical_concept(request.user_id, request.project_id, key)):
                continue
            current = self._read_entry(row["current_body"])
            if entry.entry_id != current.entry_id and entry.lifecycle == "active":
                entry = entry.model_copy(update={"lifecycle": "superseded"})
            entries.append(entry)
        return entries

    def canonical_concept(self, user_id: str, project_id: str, concept: str) -> str:
        canonical = normalize_concept(concept)
        with self._lock:
            row = self._db.execute("SELECT concept_id FROM concept_aliases WHERE user_id=? AND project_id=? AND alias=?",
                                   (user_id, project_id, canonical)).fetchone()
        return row["concept_id"] if row else canonical

    def register_concept_alias(self, request: TurnRequest, alias: str, concept_id: str, evidence_id: str) -> str:
        canonical = self.canonical_concept(request.user_id, request.project_id, concept_id)
        alias = normalize_concept(alias)
        if not alias or not canonical:
            raise ValueError("Concept aliases cannot be empty")
        with self.transaction():
            self._require_evidence(request, evidence_id)
            old = self._db.execute("SELECT concept_id FROM concept_aliases WHERE user_id=? AND project_id=? AND alias=?",
                                   (request.user_id, request.project_id, alias)).fetchone()
            if old and old["concept_id"] != canonical:
                raise ValueError("Concept alias already has a different meaning")
            self._db.execute("INSERT OR IGNORE INTO concept_aliases VALUES (?,?,?,?,?)",
                             (request.user_id, request.project_id, alias, canonical, evidence_id))
        return canonical

    def grounding_history(self, user_id: str, project_id: str, concept: str | None = None,
                          *, task_scope: str | None = None) -> list[dict[str, Any]]:
        canonical = self.canonical_concept(user_id, project_id, concept) if concept is not None else None
        with self._lock:
            rows = self._db.execute("""
                SELECT * FROM grounding_events WHERE user_id=? AND project_id=?
                    AND (? IS NULL OR task_scope=?) ORDER BY rowid
            """, (user_id, project_id, task_scope, task_scope)).fetchall()
        events = []
        for row in rows:
            resolved = self.canonical_concept(user_id, project_id, row["concept"])
            if canonical is not None and resolved != canonical and row["concept_id"] != canonical:
                continue
            events.append({**dict(row), "concept_id": resolved,
                           "evidence_root_refs": self.evidence_roots(user_id, [row["evidence_id"]])})
        return events

    def record_grounding(self, request: TurnRequest, concept: str, status: str,
                         evidence_id: str, content: str = "", *, task_scope: str = "",
                         aliases: list[str] | None = None, gap: str = "", application_content: str = "") -> None:
        status = "acknowledged" if status == "confirmed" else status
        if not concept.strip() or status not in {"presented", "acknowledged", "applied", "confused"}:
            raise ValueError("Grounding requires a concept and a valid event status")
        canonical = self.canonical_concept(request.user_id, request.project_id, concept)
        with self.transaction():
            self._require_evidence(request, evidence_id, current_turn=True)
            for alias in aliases or []:
                self.register_concept_alias(request, alias, canonical, evidence_id)
            previous = self._db.execute("""
                SELECT turn_id, status, content, gap, application_content FROM grounding_events
                WHERE user_id=? AND project_id=? AND concept_id=? AND task_scope=? AND evidence_id=?
            """, (request.user_id, request.project_id, canonical, task_scope, evidence_id)).fetchone()
            if previous is not None:
                if tuple(previous) != (request.turn_id, status, content, gap, application_content):
                    raise ValueError("Grounding evidence was already applied with a different event")
                return
            roots = self.evidence_roots(request.user_id, [evidence_id])
            # A second interpretation of the same observation is not a second
            # demonstration. Different statuses remain distinct interpretations.
            for previous_event in self.grounding_history(request.user_id, request.project_id, canonical, task_scope=task_scope):
                if (roots and set(previous_event["evidence_root_refs"]) == set(roots)
                        and previous_event["status"] == status):
                    return
            self._db.execute("INSERT INTO grounding_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                new_id(), request.user_id, request.project_id, request.turn_id, concept,
                status, evidence_id, content, now(), canonical, task_scope, gap, application_content,
            ))

    def load_project(self, user_id: str, project_id: str) -> ProjectProgress:
        with self._lock:
            row = self._db.execute("SELECT body FROM projects WHERE user_id=? AND project_id=?",
                                   (user_id, project_id)).fetchone()
        return ProjectProgress.model_validate_json(row["body"]) if row else ProjectProgress(user_id=user_id, project_id=project_id)

    def update_project(self, request: TurnRequest, update: ProjectUpdate, evidence_id: str) -> ProjectProgress:
        signature = self._signature({"turn_id": request.turn_id, "update": update.model_dump()})
        with self.transaction():
            self._require_evidence(request, evidence_id, current_turn=True)
            previous = self._db.execute("""
                SELECT signature, body FROM project_revisions WHERE user_id=? AND project_id=? AND evidence_id=?
            """, (request.user_id, request.project_id, evidence_id)).fetchone()
            if previous is not None:
                if previous["signature"] != signature:
                    raise ValueError("Evidence was already applied with a different project update")
                return ProjectProgress.model_validate_json(previous["body"])
            old = self.load_project(request.user_id, request.project_id)
            if update.base_version is not None and update.base_version != old.version:
                raise ValueError("Project version conflict")
            fields = update.model_dump(exclude={"base_version"}, exclude_none=True)
            refs = fields.pop("evidence_refs", [])
            for ref in refs:
                self._require_evidence(request, ref)
            entry = ProjectProgress.model_validate({
                **old.model_dump(), **fields, "version": old.version + 1,
                "evidence_refs": list(dict.fromkeys([*old.evidence_refs, *refs, evidence_id])),
            })
            self._db.execute("INSERT INTO project_revisions VALUES (?,?,?,?,?,?,?)", (
                request.user_id, request.project_id, entry.version, evidence_id,
                signature, entry.model_dump_json(), now(),
            ))
            self._db.execute("INSERT OR REPLACE INTO projects VALUES (?,?,?)",
                             (request.user_id, request.project_id, entry.model_dump_json()))
        return entry

    def save_record(self, record: InteractionRecord) -> None:
        req = record.prepared.request
        if record.record_id != req.turn_id:
            raise ValueError("Record identity must match the prepared turn")
        with self.transaction():
            existing = self._db.execute("SELECT body FROM interactions WHERE id=?", (record.record_id,)).fetchone()
            if existing:
                if InteractionRecord.model_validate_json(existing["body"]) != record:
                    raise ValueError("An interaction record is immutable")
                return
            self._db.execute("INSERT INTO interactions VALUES (?,?,?,?,?,?,?)", (
                record.record_id, req.user_id, req.project_id, req.session_id,
                record.prepared.needs.support_mode, record.model_dump_json(), record.created_at,
            ))
            self.record_event(req.user_id, req.project_id, "interaction", record.model_dump(),
                              "interaction:" + record.record_id)

    def get_record(self, user_id: str, record_id: str) -> InteractionRecord | None:
        with self._lock:
            row = self._db.execute("SELECT body FROM interactions WHERE id=? AND user_id=?", (record_id, user_id)).fetchone()
        return InteractionRecord.model_validate_json(row["body"]) if row else None

    def records(self, user_id: str, project_id: str, limit: int = 50) -> list[InteractionRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM interactions WHERE user_id=? AND project_id=? ORDER BY created_at DESC LIMIT ?",
                (user_id, project_id, max(0, min(limit, 500))),
            ).fetchall()
        return [InteractionRecord.model_validate_json(r["body"]) for r in rows]

    def retrieve(self, request: TurnRequest, mode: str, limit: int = 6) -> list[dict[str, Any]]:
        """Compatibility view of relevant interactions, searching the full history."""
        tokens = self._tokens(request.message + " " + " ".join(request.concepts))
        ranked: list[tuple[float, InteractionRecord]] = []
        with self._lock:
            rows = self._db.execute("SELECT body FROM interactions WHERE user_id=? AND project_id=?",
                                   (request.user_id, request.project_id)).fetchall()
        for row in rows:
            record = InteractionRecord.model_validate_json(row["body"])
            if record.status != "completed":
                continue
            score = self._similarity(tokens, record.prepared.request.message + " " + record.reply)
            if score > 0:
                score += 0.15 if record.prepared.needs.support_mode == mode else 0
                ranked.append((score, record))
        ranked.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [{"record_id": r.record_id, "request": r.prepared.request.message[:1200],
                 "reply": r.reply[:2400], "support_mode": r.prepared.needs.support_mode}
                for _, r in ranked[:max(0, limit)]]

    @staticmethod
    def _tokens(text: str) -> set[str]:
        # Use bigrams for unsegmented CJK text and words for the English rules.
        # Single characters otherwise make unrelated history match.
        stop = {"a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "how",
                "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "the", "this", "to",
                "we", "what", "with", "you", "your"}
        tokens = set()
        for part in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text.lower()):
            if "\u3400" <= part[0] <= "\u9fff":
                tokens.update(part[index:index + 2] for index in range(len(part) - 1))
            else:
                tokens.add(part)
        return tokens - stop

    @classmethod
    def _similarity(cls, tokens: set[str], content: str) -> float:
        other = cls._tokens(content)
        return len(tokens & other) / math.sqrt(max(1, len(tokens) * len(other)))

    @staticmethod
    def _snippet(content: str, tokens: set[str], limit: int = 2400) -> str:
        if len(content) <= limit:
            return content
        lower = content.lower()
        positions = [lower.find(token) for token in tokens if token in lower]
        start = max(0, min(positions, default=0) - 240)
        end = min(len(content), start + limit)
        return ("…" if start else "") + content[start:end] + ("…" if end < len(content) else "")

    @staticmethod
    def _event_content(kind: str, payload: dict[str, Any]) -> tuple[str, str | None]:
        if kind == "interaction":
            if payload.get("status", "completed") != "completed":
                return "", None
            prepared = payload.get("prepared", {})
            request = prepared.get("request", {})
            return ("User: " + str(request.get("message", "")) + "\nAssistant: " + str(payload.get("reply", "")),
                    prepared.get("needs", {}).get("support_mode"))
        observed_fields = {
            "support_outcome": ("planned_actions", "delivered_reply", "observed_strategy", "outcome", "user_reported_success"),
            "tool_result": ("name", "tool_name", "arguments", "result"),
            "feedback_interpretation": ("interpretation", "actual_reply"),
            "outcome_observation": ("observation", "delivered_reply"),
        }
        if kind in observed_fields:
            # These are observations, not reward labels. Preserve the user's actual
            # outcome and delivered response so later planning can interpret them.
            parts = []
            for key in observed_fields[kind]:
                value = payload.get(key)
                if value is not None:
                    parts.append(f"{key}: " + (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)))
            return "\n".join(parts), payload.get("mode")
        for key in ("text", "message", "content"):
            if isinstance(payload.get(key), str):
                return payload[key], payload.get("mode")
        return "", payload.get("mode")

    def consolidate_experience(self, user_id: str, project_id: str,
                               record_id: str | None = None) -> list[dict[str, Any]]:
        """On-demand materialized view of actual feedback, never new evidence.

        No background model, automatic forgetting, causal credit or fabricated
        success. Unknown dimensions stay unknown, and replay does not add support.
        """
        with self.transaction():
            rows = self._db.execute("""SELECT * FROM evidence WHERE user_id=? AND project_id=?
                AND kind IN ('feedback','support_outcome','feedback_interpretation','outcome_observation')
                ORDER BY rowid""", (user_id, project_id)).fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                payload = json.loads(row["payload"])
                identity = payload.get("record_id")
                if not isinstance(identity, str) or not identity or (record_id is not None and identity != record_id):
                    continue
                # A linked result without a completed delivery is retained as raw
                # evidence, but is not consolidated into successful support.
                record = self.get_record(user_id, identity)
                if record is None or record.prepared.request.project_id != project_id or record.status != "completed":
                    continue
                grouped.setdefault(identity, []).append({**dict(row), "payload": payload})
            for identity, events in grouped.items():
                refs = [event["id"] for event in events]
                roots = self.evidence_roots(user_id, refs)
                observations, seen = [], set()
                for event in events:
                    observation = experience_observation(event)
                    source_roots = self.evidence_roots(user_id, [event["id"]])
                    # Keep distinct outcome dimensions, but dedup a repeated
                    # interpretation of the same dimension and source observation.
                    dimension = observation["observation"].get("dimension", event["kind"])
                    marker = (tuple(sorted(source_roots)), dimension)
                    if marker in seen:
                        continue
                    seen.add(marker)
                    observations.append({**observation, "source_evidence_refs": [event["id"]],
                                         "evidence_root_refs": source_roots})
                record = self.get_record(user_id, identity)
                body = {"record_id": identity, "mode": record.prepared.needs.support_mode,
                        "task": record.prepared.request.message, "actual_reply": record.reply,
                        "observations": observations, "evidence_refs": refs, "evidence_root_refs": roots,
                        "attribution": "observational; unknown outcome is not success"}
                signature = self._signature(body)
                previous = self._db.execute("SELECT version,signature FROM memory_experiences WHERE user_id=? AND project_id=? AND record_id=?",
                                            (user_id, project_id, identity)).fetchone()
                if previous and previous["signature"] == signature:
                    continue
                version = previous["version"] + 1 if previous else 1
                body["version"] = version
                self._db.execute("INSERT OR REPLACE INTO memory_experiences VALUES (?,?,?,?,?,?)",
                                 (user_id, project_id, identity, version, signature, json.dumps(body, ensure_ascii=False)))
        return self.experience_history(user_id, project_id, record_id)

    def experience_history(self, user_id: str, project_id: str,
                           record_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("""SELECT body FROM memory_experiences WHERE user_id=? AND project_id=?
                AND (? IS NULL OR record_id=?) ORDER BY rowid""", (user_id, project_id, record_id, record_id)).fetchall()
        return [json.loads(row["body"]) for row in rows]

    def retrieve_context(self, request: TurnRequest, mode: str, limit: int = 8,
                         *, context: dict[str, str] | None = None) -> list[dict[str, Any]]:
        """Recall semantic candidates, then rank their use for the current activity.

        Same-project raw evidence only; cross-project transfer is limited to
        applicable persistent claims. Encoder inference is outside store writes.
        Local model failure is visible through retrieval_status and item metadata.
        """
        if limit <= 0:
            return []
        candidates = []
        project = self.load_project(request.user_id, request.project_id)
        facts = {"project_id": request.project_id, "stage": project.stage,
                 "session_id": request.session_id, **request.context, **(context or {})}

        def add(evidence_id: str, kind: str, content: str, source: str,
                timestamp: str, **metadata: Any) -> None:
            if not content:
                return
            refs = metadata.get("evidence_refs", [evidence_id])
            candidates.append({"evidence_id": evidence_id, "kind": kind, "content": content,
                               "source": source, "created_at": timestamp,
                               "evidence_root_refs": self.evidence_roots(request.user_id, refs), **metadata})

        for entry in self.load_belief(request).entries:
            if not entry.applies_to(mode, facts):
                continue
            refs = [ref for ref in entry.evidence_refs if self.get_event(request.user_id, ref) is not None]
            if refs:
                applicable = entry.category == "preference" and entry.key in {
                    "structure", "detail_budget", "explanation_depth", "information_density", "initiative", "tone", "max_chars"}
                add(refs[-1], "state", f"{entry.key}: {entry.value}", "state", entry.updated_at,
                    evidence_refs=refs, entry_id=entry.entry_id, version=entry.version,
                    timescale=entry.timescale, condition=entry.condition, conditions=entry.conditions,
                    basis=entry.basis, support_strength=entry.support_strength,
                    counterevidence_refs=entry.counterevidence_refs, observed_effect_refs=entry.observed_effect_refs,
                    concept_id=entry.concept_id, task_scope=entry.task_scope, applicable=applicable)
        if project.version:
            refs = [ref for ref in project.evidence_refs if self.get_event(request.user_id, ref) is not None]
            if refs:
                content = json.dumps(project.model_dump(exclude={"user_id", "project_id", "version", "evidence_refs"}), ensure_ascii=False)
                continuing = bool(re.match(r"^(?:continue\b|what next\b|status\b)", request.message.strip(), re.IGNORECASE))
                add(refs[-1], "project", content, "project", "", evidence_refs=refs,
                    version=project.version, applicable=continuing)
        with self._lock:
            events = self._db.execute("SELECT * FROM evidence WHERE user_id=? AND project_id=?",
                                      (request.user_id, request.project_id)).fetchall()
        for event in events:
            if event["id"] == "request:" + request.turn_id:
                continue
            payload = json.loads(event["payload"])
            content, event_mode = self._event_content(event["kind"], payload)
            add(event["id"], event["kind"], content, "evidence", event["created_at"],
                evidence_refs=[event["id"]], mode=event_mode,
                observation_dimension=(payload.get("observation", {}).get("dimension")
                                       if isinstance(payload.get("observation"), dict) else None))
        for event in self.grounding_history(request.user_id, request.project_id):
            if event["task_scope"] and event["task_scope"] != facts.get("task_scope"):
                continue
            content = f"{event['concept']}: {event['status']}\n{event['content']}"
            if event["gap"]:
                content += "\nSpecific gap: " + event["gap"]
            if event["application_content"]:
                content += "\nUser application: " + event["application_content"]
            add(event["evidence_id"], "grounding", content, "grounding", event["created_at"],
                evidence_refs=[event["evidence_id"]], concept=event["concept"], concept_id=event["concept_id"],
                status=event["status"], task_scope=event["task_scope"], turn_id=event["turn_id"])
        for experience in self.experience_history(request.user_id, request.project_id):
            refs = experience["evidence_refs"]
            if refs:
                add(refs[-1], "experience", json.dumps(experience, ensure_ascii=False), "experience", "",
                    evidence_refs=refs, mode=experience["mode"], version=experience["version"])
        query = request.message + (" " + " ".join(request.concepts) if request.concepts else "")
        return self.retriever.rank(query, mode, candidates, limit,
                                   tokenize=self._tokens, similarity=self._similarity, snippet=self._snippet)

    def get_feedback(self, user_id: str, feedback_id: str, request_json: str) -> FeedbackDiagnosis | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM feedback WHERE id=?", (feedback_id,)).fetchone()
        if row is None:
            return None
        if row["user_id"] != user_id or row["request"] != request_json:
            raise ValueError("Feedback ID already belongs to a different request")
        return FeedbackDiagnosis.model_validate_json(row["diagnosis"])

    def save_feedback(self, user_id: str, request_json: str, diagnosis: FeedbackDiagnosis) -> None:
        with self.transaction():
            if self.get_record(user_id, diagnosis.record_id) is None:
                raise ValueError("Unknown interaction for this user")
            previous = self.get_feedback(user_id, diagnosis.feedback_id, request_json)
            if previous is not None:
                if previous != diagnosis:
                    raise ValueError("A feedback diagnosis is immutable")
                return
            self._db.execute("INSERT INTO feedback VALUES (?,?,?,?,?)", (
                diagnosis.feedback_id, user_id, diagnosis.record_id, request_json, diagnosis.model_dump_json(),
            ))

    def update_policy(self, user_id: str, mode: str, structure: str, success: bool) -> None:
        with self.transaction():
            self._db.execute("""
                INSERT INTO policy_effects VALUES (?,?,?,?,?)
                ON CONFLICT(user_id,mode,structure) DO UPDATE SET
                successes=successes+excluded.successes, failures=failures+excluded.failures
            """, (user_id, mode, structure, int(success), int(not success)))

    def policy_scores(self, user_id: str, mode: str) -> dict[str, float]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM policy_effects WHERE user_id=? AND mode=?", (user_id, mode)).fetchall()
        return {r["structure"]: (r["successes"] + 1) / (r["successes"] + r["failures"] + 2) for r in rows}


Store = EvidenceMemory
