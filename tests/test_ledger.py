"""Exercise durable retry boundaries without a host or network."""

import pytest

from pa_harness import EvidenceMemory
from pa_harness.ledger import Ledger


def test_checkpoints_survive_reopening_without_reclaiming_a_request(tmp_path):
    database = tmp_path / "state.sqlite3"
    identity = ("pilot-1", "reader", "pilot")
    payload = {"request": {"message": "Review the proposal."}}
    with EvidenceMemory(database) as memory:
        ledger = Ledger(memory)
        assert ledger.begin(*identity, "main", payload)
        ledger.update(*identity, host_status="completed", record_status="saved")

    with EvidenceMemory(database) as memory:
        ledger = Ledger(memory)
        assert not ledger.begin(*identity, "main", payload)
        assert ledger.pending("reader", "pilot", "other-session") == []
        assert ledger.get("pilot-1", "other-user", "pilot") is None
        assert ledger.pending("reader", "pilot")[0]["host_status"] == "completed"
        with pytest.raises(ValueError, match="different input"):
            ledger.begin(*identity, "main", {"request": {"message": "Another task"}})
        with pytest.raises(ValueError, match="different scope"):
            ledger.begin(*identity, "other-session", payload)
        with pytest.raises(ValueError, match="immutable"):
            ledger.update(*identity, request={})
        ledger.update(*identity, outcome_status="saved")
        assert ledger.pending("reader", "pilot") == []


def test_follow_up_is_bound_to_a_session_and_can_only_be_consumed_once():
    with EvidenceMemory(":memory:") as memory:
        ledger = Ledger(memory)
        scope = ("reader", "project", "session")
        ledger.arm(*scope, {"contract_id": "review"})
        assert not ledger.consume("reader", "project", "other-session", "review", "one")
        assert not ledger.consume(*scope, "unknown", "one")
        assert ledger.consume(*scope, "review", "one")
        assert not ledger.consume(*scope, "review", "two")
        ledger.arm(*scope, {"contract_id": "edit"})
        ledger.invalidate(*scope, "three", "The task changed.")
        assert not ledger.consume(*scope, "edit", "four")
