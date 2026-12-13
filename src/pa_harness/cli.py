"""Local command line entry point for the personalization harness."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path

from pa_harness.engine import Harness
from pa_harness.models import FeedbackRequest, ProjectUpdate, StateUpdate, TurnRequest
from pa_harness.store import EvidenceMemory


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--user", default="local", help="Stable personal identity")
    common.add_argument("--project", default="default", help="Project scope")
    common.add_argument("--session", default="main", help="Conversation within the project")
    common.add_argument("--db", type=Path, default=Path(".personalization/harness.sqlite3"),
                        help="SQLite file (default: %(default)s). Use :memory: for a single command.")
    main = argparse.ArgumentParser(prog="pa-harness", description="Plan, check and learn from personal agent interactions.")
    commands = main.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("plan", "Prepare a local plan and record the request in memory"),
        ("chat", "Send a message or start a session with the optional nanobot host"),
    ):
        cmd = commands.add_parser(name, parents=[common], help=help_text)
        cmd.add_argument("message", nargs="?" if name == "chat" else None)
        cmd.add_argument("--mode", choices=["decision", "learning", "execution", "review", "support"])
        cmd.add_argument("--max-chars", type=int)
        cmd.add_argument("--concept", action="append", default=[])
        cmd.add_argument("--project-state", type=Path, help="JSON ProjectUpdate with observed progress")
        cmd.add_argument("--context", help="JSON object or file with string values, e.g. stakes or task_scope")
        if name == "chat":
            cmd.add_argument("--config", type=Path, help="Existing nanobot model configuration")
            cmd.add_argument("--workspace", type=Path, default=Path(".personalization/workspaces"))
            cmd.add_argument("--no-repair", action="store_true", help="Disable the optional text-only model revision")
            cmd.add_argument("--planner", choices=["semantic", "local"], default="semantic")
            cmd.add_argument("--planning-timeout", type=float, default=12.0)
            cmd.add_argument("--request-id", help="Stable identity for one-shot retries and recovery")
            cmd.add_argument("--stream", action="store_true", help="Show text as it is emitted")
            cmd.add_argument("--delivery-mode", choices=["stream_final", "buffer_final"],
                             help="Stream original text or buffer final text until checks finish")
    recover = commands.add_parser("recover", parents=[common], help="Recover completed host work without repeating tools")
    recover.add_argument("request_id", nargs="?", help="Recover this request; omitted recovers all pending requests")
    recover.add_argument("--config", type=Path)
    recover.add_argument("--workspace", type=Path, default=Path(".personalization/workspaces"))
    feedback = commands.add_parser("feedback", parents=[common], help="Add feedback to a completed interaction")
    feedback.add_argument("record_id")
    feedback.add_argument("text")
    feedback.add_argument("--feedback-id", help="Stable ID for idempotent retries")
    feedback.add_argument("--scope", choices=["turn", "project", "persistent"], default=None)
    feedback.add_argument("--target", choices=["understanding", "preference", "task_content", "execution", "policy_effect", "ambiguous"])
    feedback.add_argument("--concept")
    feedback.add_argument("--value")
    feedback.add_argument("--success", choices=["yes", "no"])
    commands.add_parser("state", parents=[common], help="Show active beliefs")
    commands.add_parser("history", parents=[common], help="Show recorded interactions for this project")
    memory = commands.add_parser("memory", parents=[common], help="Inspect current state, revisions and project progress")
    memory.add_argument("--key", help="Limit revision history to this key")
    memory.add_argument("--concept", help="Limit grounding history to this concept")
    memory.add_argument("--task-scope", help="Limit grounding history to this task")
    for name, help_text in (
        ("remember", "Record or revise an explicit memory"),
        ("retract", "Deactivate a memory and keep its history"),
    ):
        command = commands.add_parser(name, parents=[common], help=help_text)
        command.add_argument("key")
        if name == "remember":
            command.add_argument("value")
        command.add_argument("--category", choices=["preference", "understanding", "goal", "constraint", "background", "belief", "appraisal", "resource", "habit"], default="preference")
        command.add_argument("--scope", choices=["project", "persistent"], default="project")
        command.add_argument("--condition", choices=["decision", "learning", "execution", "review", "support"])
        command.add_argument("--reason", default="User edited the current memory")
        command.add_argument("--condition-context", help="JSON object or JSON file with applicable context conditions")
        command.add_argument("--task-scope", default="", help="Task in which the concept was observed")
    commands.add_parser("demo", help="Run three turns with fixed replies and in-memory SQLite")
    return main


def demo() -> None:
    """Show a temporary override while retaining the underlying preference."""
    messages = (
        "From now on, show me the evidence first when reviewing proposals.",
        "Review this proposal. I'm in a hurry this time. Just give me the conclusion.",
        "Review the revised proposal.",
    )
    replies = {
        "evidence_first": "Evidence from both pilot teams supports a wider trial. I recommend expanding it.",
        "conclusion_first": "I recommend expanding the trial.",
    }
    print("Offline demo with fixed replies and a fresh in-memory database.")
    with EvidenceMemory(":memory:") as store:
        harness = Harness(store)
        for index, message in enumerate(messages, 1):
            turn = harness.prepare(TurnRequest(user_id="demo", project_id="pilot", message=message))
            record = harness.finish(turn, replies[turn.plan.structure])
            print(f"{index}. {message}")
            print(f"   {turn.plan.structure} | {turn.plan.detail_budget} | {len(record.check.violations)} violations")
            print(f"   {record.reply}")
        for entry in store.load_belief(TurnRequest(user_id="demo", project_id="pilot", message="inspect")).entries:
            print(f"Saved {entry.key}={entry.value} ({entry.timescale}, {entry.condition})")


async def chat(args: argparse.Namespace) -> None:
    from pa_harness.adapter import (
        PersonalNanobot,
        PersonalRecoveryRequiredError,
        PersonalRunError,
    )

    pending_project_update = _project_update(args.project_state)
    context = _string_context(args.context)
    if args.request_id and args.message is None:
        raise SystemExit("--request-id requires a single chat message; interactive turns each receive their own identity")
    async with PersonalNanobot.from_config(
        args.config, workspace=args.workspace, user_id=args.user,
        project_id=args.project, db_path=args.db, repair=not args.no_repair,
        planner=args.planner, planning_timeout=args.planning_timeout,
    ) as agent:
        async def answer(message: str) -> None:
            nonlocal pending_project_update
            imported = pending_project_update
            pending_project_update = None
            try:
                options = {"session_id": args.session, "mode": args.mode, "max_chars": args.max_chars,
                           "concepts": args.concept, "project_update": imported}
                if args.request_id:
                    options["request_id"] = args.request_id
                if context:
                    options["context"] = context
                if args.stream or args.delivery_mode:
                    record = None
                    printed = False
                    async for event in agent.stream(message, delivery_mode=args.delivery_mode or "stream_final", **options):
                        if event.type == "text.delta" and event.delta:
                            print(event.delta, end="", flush=True)
                            printed = True
                        elif event.type == "run.completed":
                            record = event.record
                    if record is None:
                        raise RuntimeError("Delivery stream ended without a persisted interaction")
                    if printed:
                        print()
                    else:
                        print(record.reply)
                else:
                    record = await agent.run(message, **options)
                    print(record.reply)
            except (PersonalRunError, PersonalRecoveryRequiredError) as exc:
                print(str(exc), file=sys.stderr)
                if args.message is not None:
                    raise SystemExit(1) from None
                return
            print(f"[record: {record.record_id}]", file=sys.stderr)
            if record.check.violations:
                print(f"[remaining checks: {', '.join(record.check.violations)}]", file=sys.stderr)
        if args.message is not None:
            await answer(args.message)
            return
        print("Enter a message or correction, or type /quit to exit.")
        while True:
            try:
                message = await asyncio.to_thread(input, "You> ")
            except EOFError:
                break
            if message.strip() == "/quit":
                break
            if message.strip():
                await answer(message)


async def recover(args: argparse.Namespace) -> None:
    from pa_harness.adapter import PersonalNanobot

    async with PersonalNanobot.from_config(args.config, workspace=args.workspace, user_id=args.user,
                                           project_id=args.project, db_path=args.db) as agent:
        records = ([await agent.recover(args.request_id)] if args.request_id else await agent.recover_pending())
        _print([record.model_dump() for record in records])


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "demo":
            demo()
        elif args.command in {"chat", "recover"}:
            try:
                asyncio.run(chat(args) if args.command == "chat" else recover(args))
            except ModuleNotFoundError as exc:
                if exc.name != "nanobot":
                    raise
                cli.error("This command requires nanobot. Run python -m pip install '.[nanobot]' from the repository.")
        else:
            local_command(args)
    except (ValueError, OSError, sqlite3.Error) as exc:
        cli.error(str(exc))


def local_command(args: argparse.Namespace) -> None:
    with EvidenceMemory(args.db) as store:
        harness = Harness(store)
        if args.command == "plan":
            request = TurnRequest(user_id=args.user, project_id=args.project, session_id=args.session,
                                  message=args.message, mode=args.mode, max_chars=args.max_chars,
                                  concepts=args.concept, project_update=_project_update(args.project_state),
                                  context=_string_context(args.context))
            _print(harness.prepare(request).model_dump())
        elif args.command == "state":
            request = TurnRequest(user_id=args.user, project_id=args.project, message="inspect")
            _print(store.load_belief(request).model_dump())
        elif args.command == "history":
            _print([r.model_dump() for r in store.records(args.user, args.project)])
        elif args.command == "memory":
            request = TurnRequest(user_id=args.user, project_id=args.project, message="inspect")
            _print({
                "current": store.load_belief(request).model_dump(),
                "revisions": [e.model_dump() for e in store.state_history(request, args.key)],
                "grounding": store.grounding_history(args.user, args.project, args.concept, task_scope=args.task_scope),
                "project": store.load_project(args.user, args.project).model_dump(),
                "retrieval_status": store.retrieval_status,
                "experience": store.experience_history(args.user, args.project),
            })
        elif args.command in {"remember", "retract"}:
            request = TurnRequest(user_id=args.user, project_id=args.project, session_id=args.session,
                                  message=args.reason)
            conditions = _string_context(args.condition_context)
            current = next((e for e in store.load_belief(request).entries
                            if (e.key == args.key or (args.category == "understanding" and e.concept_id ==
                                store.canonical_concept(args.user, args.project, args.key))) and e.category == args.category
                            and e.timescale == args.scope and e.condition == args.condition
                            and e.conditions == conditions and e.task_scope == args.task_scope), None)
            if args.command == "retract" and current is None:
                raise SystemExit("No active memory matches that key, category, scope and condition")
            update = StateUpdate(category=args.category, key=args.key,
                                 value=args.value if args.command == "remember" else current.value,
                                 timescale=args.scope, condition=args.condition,
                                 conditions=conditions, task_scope=args.task_scope,
                                 base_version=current.version if current else None,
                                 lifecycle="retracted" if args.command == "retract" else "active")
            with store.transaction():
                event = store.record_event(args.user, args.project, "memory_edit", {
                    "reason": args.reason, "update": update.model_dump(),
                })
                entry = store.upsert_state(request, update, event)
                if update.category == "understanding" and update.lifecycle == "active":
                    store.record_grounding(request, update.key, update.value, event, args.reason,
                                           task_scope=update.task_scope)
            _print(entry.model_dump())
        elif args.command == "feedback":
            record = store.get_record(args.user, args.record_id)
            if record is None or record.prepared.request.project_id != args.project:
                raise ValueError("Unknown interaction for this user and project")
            values = {"user_id": args.user, "record_id": args.record_id, "text": args.text,
                      "target": args.target, "concept": args.concept, "value": args.value}
            if args.scope is not None:
                values["timescale"] = args.scope
            if args.success is not None:
                values["success"] = args.success == "yes"
            if args.feedback_id is not None:
                values["feedback_id"] = args.feedback_id
            _print(harness.feedback(FeedbackRequest(**values)).model_dump())


def _string_context(value: Path | str | None) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, Path) or not str(value).lstrip().startswith("{"):
        parsed = json.loads(Path(value).read_text(encoding="utf-8"))
    else:
        parsed = json.loads(value)
    if not isinstance(parsed, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in parsed.items()):
        raise ValueError("Context must be a JSON object with string keys and string values")
    return parsed


def _project_update(path: Path | None) -> ProjectUpdate | None:
    return ProjectUpdate.model_validate_json(path.read_text(encoding="utf-8")) if path else None


if __name__ == "__main__":
    main()
