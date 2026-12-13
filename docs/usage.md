[← PA Harness](../README.md) · Usage · [Design](design.md) · [Dynamic memory](memory.md)

# Run PA Harness

## Start offline

Create a virtual environment with Python 3.11 or newer in the repository root. The core requires Pydantic and uses Python’s SQLite module.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pa_harness demo
python examples/offline.py
```

In PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. After installation, `pa-harness` and `python -m pa_harness` run the same commands.

The demo shows a temporary exception to a review preference. The [Python example](../examples/offline.py) puts the same correction into two independent conversations. In learning mode, the plan calls for an example that explains a missing step. In execution mode, it calls for a usable deliverable. The examples supply fixed text for the host’s reply. The harness records and checks each reply, leaving the user outcome unknown.

## Inspect a plan

```bash
pa-harness plan "Explain why we divide by 80 in two sentences." --mode learning --concept denominator --db :memory:
```

Inspect `situation` for the interpretation of the request, `needs` for the support the user may need, and `plan` for the proposed response. The local planner uses English rules. For predictable behavior, pass `--mode`, `--concept`, `--max-chars` or structured context explicitly. For example, `--context '{"task_scope":"weekly-report"}'` identifies the task for concept tracking. A JSON file with string keys and values also works.

`plan` writes the request and applicable state updates to the selected database. It stops before generating a reply or saving a completed interaction. Use `--db :memory:` for a disposable inspection.

## Change a preference

Run these commands in the same directory. They use `.personalization/harness.sqlite3` and the default user and project.

```bash
pa-harness remember structure conclusion_first --scope persistent --condition review
pa-harness plan "Review the proposal."
pa-harness remember structure evidence_first --scope persistent --condition review
pa-harness memory --key structure
pa-harness retract structure --scope persistent --condition review
pa-harness state
```

`--condition review` applies to all reviews. To narrow a rule further, add `--condition-context '{"audience":"board"}'` when editing it and pass matching `--context` when planning. To withdraw a rule, repeat the key, category, scope and conditions with `retract`. This preserves a revision history. See [how memory changes](memory.md).

Choose stable `--user`, `--project` and `--session` values. Project state is shared between sessions in the same project. Persistent preferences can follow the user across projects. `history` shows the last 50 recorded interactions for the current user and project.

**Local data** includes request and reply text, evidence, feedback and possibly tool results. The SQLite file is unencrypted. Protect the database, its journal files and the host workspace. Retraction changes what the agent uses and retains the old evidence. Keep private data out of version control.

## Use the Python API

```python
from pa_harness import EvidenceMemory, FeedbackRequest, Harness, TurnRequest

with EvidenceMemory(":memory:") as memory:
    agent = Harness(memory)
    turn = agent.prepare(TurnRequest(
        user_id="reader",
        project_id="report",
        message="Explain the overdue rate in one sentence.",
        mode="learning",
    ))
    print(turn.plan.structure, turn.plan.constraints.max_sentences)
    reply = "For example, 12 overdue tickets out of 80 due this week give an overdue rate of 15%."
    record = agent.finish(turn, reply)
    print(record.check.violations)
    diagnosis = agent.feedback(FeedbackRequest(
        user_id="reader",
        record_id=record.record_id,
        text="I still don't understand the denominator.",
        target="understanding",
        concept="denominator",
    ))
    print(diagnosis.target)
```

Your host can use `turn.plan` to guide generation. Call `finish` with the original draft and, if revised, the delivered `reply`. A check can verify a sentence budget or parse JSON. Whether a person understood the explanation remains a separate question.

## Connect nanobot

The optional [adapter](../src/pa_harness/adapter.py) targets [HKUDS/nanobot v0.5.0](https://github.com/HKUDS/nanobot/tree/v0.5.0). Use a working nanobot configuration and a model you have access to. A live chat can call the configured provider and execute permitted tools. Review that configuration before running it.

```bash
python -m pip install -e '.[nanobot]'
pa-harness chat "Review the pilot plan." --config "$HOME/.nanobot/config.json" --planner local --request-id pilot-1
pa-harness history
pa-harness feedback pilot-1 "This is too complicated."
```

- `--planner local` plans offline. The host still uses the configured model for the answer. The default `semantic` planner can also call the model for L1 and L2. If validation fails, the harness can use the local plan.
- By default the host buffers its final reply so the harness can request one text-only repair. `--no-repair` disables that revision. `--stream` sends text as it arrives and checks it without rewriting already delivered text.
- The host stores separate workspaces beneath `.personalization/workspaces` for each user and project. Use a fresh request ID for each new input. The CLI prints the interaction ID to standard error.
- If a completed host turn needs persistence recovery, use `pa-harness recover pilot-1 --config "$HOME/.nanobot/config.json"` with the same database and scope. Recovery uses existing checkpoints. When a tool’s outcome is uncertain, check its external effects before starting another request.

## Enable local semantic retrieval

The core can retrieve lexical matches and applicable state without a model. This is independent of the chat planner. For semantic search, supply a compatible mean-pooled MiniLM encoder locally.

```bash
python -m pip install -e '.[semantic]'
export PA_HARNESS_ENCODER_DIR="$HOME/models/encoder"
pa-harness memory
```

Provide `model.onnx` and `tokenizer.json` in that directory. The [encoder](../src/pa_harness/retrieval.py) can also read `sentence_bert_config.json`, `pooling_config.json` and an optional `manifest.json` with a SHA-256 checksum at `files.model.onnx.sha256`. Alternatively, set `memory_encoder_dir` in `settings.json` next to the database. Paths in that file are relative to its directory. Check `retrieval_status` to see whether the model loaded or retrieval fell back to lexical matching. The harness never downloads weights.

## Test the package

```bash
python -m pip install -e '.[test]'
python -m pytest -q
ruff check .
```

For the optional host tests, use `python -m pip install -e '.[test,nanobot]'` and rerun pytest. [Host tests](../tests/test_nanobot.py) use a scripted provider and temporary workspace. They skip when nanobot is absent. No live provider, user history or evaluation dataset is required.

## Build a local preview

From the repository root, run the following commands.

```bash
python -m pip install -e '.[preview]'
python tools/build_preview.py
```

Open `build/preview.html` in a browser. This standalone file includes the documentation, diagrams, license texts and syntax-highlighted source code. Use **Find a file** or press **F** to jump to a file. Rebuild after editing the repository.

The [preview builder](../tools/build_preview.py) includes all Python files under `src/pa_harness` and `tests`, including local changes. Check the file list before sharing a rebuilt preview.
