"""Durable execution checkpoints independent of immutable interaction records."""

from __future__ import annotations

import json
from typing import Any

from pa_harness.models import now
from pa_harness.store import EvidenceMemory


class Ledger:
    def __init__(self, store: EvidenceMemory) -> None:
        self.store = store
        with store.transaction():
            store._db.execute("""
                CREATE TABLE IF NOT EXISTS personalization_runs (
                    request_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    project_id TEXT NOT NULL, session_id TEXT NOT NULL,
                    payload TEXT NOT NULL, updated_at TEXT NOT NULL
                )
            """)
            store._db.execute("""
                CREATE TABLE IF NOT EXISTS personalization_continuations (
                    user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                    session_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(user_id, project_id, session_id)
                )
            """)

    def begin(self, request_id: str, user_id: str, project_id: str,
              session_id: str, payload: dict[str, Any]) -> bool:
        """Claim a request once. False means recover it, never execute it again."""
        with self.store.transaction():
            existing = self.store._db.execute(
                "SELECT * FROM personalization_runs WHERE request_id=?", (request_id,),
            ).fetchone()
            if existing is not None:
                if (existing["user_id"], existing["project_id"], existing["session_id"]) != (
                    user_id, project_id, session_id,
                ):
                    raise ValueError("Request identity belongs to a different scope")
                old = json.loads(existing["payload"])
                if old.get("request") != payload.get("request"):
                    raise ValueError("Request identity was already used for a different input")
                return False
            body = {
                "planning": "pending", "host_status": "not_started",
                "correction_status": "not_needed", "record_status": "pending",
                "delivery_status": "unknown", "outcome_status": "pending",
                **payload,
            }
            self.store._db.execute("INSERT INTO personalization_runs VALUES (?,?,?,?,?,?)", (
                request_id, user_id, project_id, session_id, json.dumps(body, ensure_ascii=False), now(),
            ))
        return True

    def get(self, request_id: str, user_id: str, project_id: str) -> dict[str, Any] | None:
        with self.store._lock:
            row = self.store._db.execute(
                "SELECT * FROM personalization_runs WHERE request_id=? AND user_id=? AND project_id=?",
                (request_id, user_id, project_id),
            ).fetchone()
        if row is None:
            return None
        return {**json.loads(row["payload"]), "request_id": request_id,
                "user_id": user_id, "project_id": project_id,
                "session_id": row["session_id"], "updated_at": row["updated_at"]}

    def update(self, request_id: str, user_id: str, project_id: str, **changes: Any) -> dict[str, Any]:
        if {"request_id", "user_id", "project_id", "session_id", "request"}.intersection(changes):
            raise ValueError("Ledger identity is immutable")
        with self.store.transaction():
            entry = self.get(request_id, user_id, project_id)
            if entry is None:
                raise ValueError("Unknown request for this scope")
            body = {k: v for k, v in entry.items()
                    if k not in {"request_id", "user_id", "project_id", "session_id", "updated_at"}}
            body.update(changes)
            self.store._db.execute(
                "UPDATE personalization_runs SET payload=?, updated_at=? WHERE request_id=?",
                (json.dumps(body, ensure_ascii=False), now(), request_id),
            )
            return self.get(request_id, user_id, project_id)

    def pending(self, user_id: str, project_id: str, session_id: str | None = None) -> list[dict[str, Any]]:
        with self.store._lock:
            rows = self.store._db.execute(
                "SELECT request_id FROM personalization_runs WHERE user_id=? AND project_id=? "
                "AND (? IS NULL OR session_id=?) ORDER BY rowid",
                (user_id, project_id, session_id, session_id),
            ).fetchall()
        result = [self.get(row["request_id"], user_id, project_id) for row in rows]
        return [row for row in result if row is not None and (
            row["record_status"] not in {"saved", "not_needed"} or row["correction_status"] == "pending"
            or (row["record_status"] == "saved" and row["outcome_status"] != "saved")
        )]

    def continuation(self, user_id: str, project_id: str, session_id: str) -> dict[str, Any] | None:
        with self.store._lock:
            row = self.store._db.execute(
                "SELECT payload FROM personalization_continuations "
                "WHERE user_id=? AND project_id=? AND session_id=?", (user_id, project_id, session_id),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def arm(self, user_id: str, project_id: str, session_id: str, payload: dict[str, Any]) -> None:
        with self.store.transaction():
            self.store._db.execute("INSERT OR REPLACE INTO personalization_continuations VALUES (?,?,?,?)", (
                user_id, project_id, session_id, json.dumps(payload, ensure_ascii=False),
            ))

    def consume(self, user_id: str, project_id: str, session_id: str, contract_id: str, request_id: str) -> bool:
        with self.store.transaction():
            entry = self.continuation(user_id, project_id, session_id)
            if (entry is None or entry.get("contract_id") != contract_id
                    or entry.get("consumed_by") or entry.get("invalidated_by")):
                return False
            entry["consumed_by"] = request_id
            self.arm(user_id, project_id, session_id, entry)
            return True

    def invalidate(self, user_id: str, project_id: str, session_id: str, request_id: str, reason: str) -> None:
        with self.store.transaction():
            entry = self.continuation(user_id, project_id, session_id)
            if entry is None or entry.get("consumed_by") or entry.get("invalidated_by"):
                return
            entry.update(invalidated_by=request_id, invalidation_reason=reason)
            self.arm(user_id, project_id, session_id, entry)
