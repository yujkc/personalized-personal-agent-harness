"""Exercise both public entry points and inspect the data the CLI leaves behind."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import pa_harness
from pa_harness import EvidenceMemory, Harness, TurnRequest
from pa_harness.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def call(*args, error=None):
        monkeypatch.setattr(sys, "argv", ["pa-harness", *args])
        if error:
            with pytest.raises(SystemExit) as stop:
                main()
            output = capsys.readouterr()
            assert error in f"{output.err} {stop.value}"
            assert not output.out
            return None
        main()
        return json.loads(capsys.readouterr().out)

    return call


def run_python(cwd, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(pa_harness.__file__).resolve().parents[1])
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, text=True, capture_output=True, timeout=30, check=True,
    ).stdout


def test_demo_uses_real_plans_without_persisting_user_data(tmp_path):
    result = run_python(tmp_path, "-m", "pa_harness", "demo")
    choices = [line.strip().split(" | ")[0] for line in result.splitlines() if "violations" in line]
    assert choices == ["evidence_first", "conclusion_first", "evidence_first"]
    assert result.count("0 violations") == 3
    assert "Saved structure=evidence_first (persistent, review)" in result
    assert not list(tmp_path.iterdir())


def test_example_uses_two_different_repairs_for_the_same_correction(tmp_path):
    output = run_python(tmp_path, str(ROOT / "examples" / "offline.py"))
    assert output.count("This is too complicated.") == 2
    assert "learning | example_first" in output
    assert "execution | steps" in output
    assert output.count("user outcome unknown") == 2
    assert not list(tmp_path.iterdir())


def test_user_can_revise_and_withdraw_a_scoped_preference(cli):
    scope = ("--scope", "persistent", "--condition", "review")
    cli("remember", "structure", "conclusion_first", *scope)
    assert cli("plan", "Review the proposal.")["plan"]["structure"] == "conclusion_first"
    assert cli("history") == []
    assert cli("state", "--user", "someone-else")["entries"] == []
    cli("remember", "structure", "evidence_first", *scope)
    cli("retract", "structure", error="No active memory")
    assert cli("retract", "structure", *scope)["lifecycle"] == "retracted"
    assert cli("state")["entries"] == []
    history = cli("memory", "--key", "structure")["revisions"]
    assert [e["version"] for e in history] == [1, 2, 3]
    assert [e["lifecycle"] for e in history] == ["superseded", "superseded", "retracted"]


def test_plan_accepts_context_as_a_file_or_object(cli, tmp_path):
    context = '{"audience":"board"}'
    path = tmp_path / "context.json"
    path.write_text(context)
    cli("remember", "structure", "conclusion_first", "--condition-context", context)
    for source in (str(path), context):
        result = cli("plan", "Review this proposal.", "--context", source)
        assert result["plan"]["structure"] == "conclusion_first"
    assert cli("plan", "Review this proposal.")["plan"]["structure"] == "evidence_first"
    cli("plan", "Review this proposal.", "--context", '{"audience":1}', error="string keys and string values")


def test_feedback_is_idempotent_and_scoped_to_the_selected_project(cli, tmp_path):
    database = tmp_path / "example.sqlite3"
    with EvidenceMemory(database) as store:
        harness = Harness(store)
        turn = harness.prepare(TurnRequest(user_id="local", project_id="report", message="Review this plan."))
        record = harness.finish(turn, "Evidence supports a trial.")
    args = ("feedback", record.record_id, "Too verbose.", "--db", str(database), "--feedback-id", "correction")
    cli(*args, error="Unknown interaction")
    first = cli(*args, "--project", "report")
    assert first == cli(*args, "--project", "report")


def test_host_commands_explain_the_optional_dependency(monkeypatch, cli):
    monkeypatch.delitem(sys.modules, "pa_harness.adapter", raising=False)
    monkeypatch.setitem(sys.modules, "nanobot", None)
    for command in ("chat", "recover"):
        cli(command, error=".[nanobot]")
