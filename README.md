![PA Harness · Personalized Personal Agent Harness](assets/cover.svg)

[Quickstart](docs/usage.md) · [Three-layer design](docs/design.md) · [Dynamic memory](docs/memory.md) · [Python example](examples/offline.py) · [Licenses](NOTICE.md)

# Personalized Personal Agent Harness

**A personalization layer for agents that can remember a preference, recognize an exception, and learn from a correction.**

**PA Harness** turns a request and its supporting evidence into a response plan. It records what the agent delivered and which outcomes still need confirmation. Run the core locally with Python and SQLite, or use the [nanobot adapter](src/pa_harness/adapter.py) for model calls and tools.

## Quickstart

Use Python 3.11 or later. If you already have the source, start in the repository root and skip the first two commands.

```bash
git clone https://github.com/yujkc/personalized-personal-agent-harness.git
cd personalized-personal-agent-harness
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
pa-harness demo
python examples/offline.py
```

The demo runs three proposal reviews. The user asks to see the evidence first, needs a quick decision once, then returns to a normal review.

```text
   evidence_first | normal | 0 violations
   conclusion_first | compact | 0 violations
   evidence_first | normal | 0 violations
Saved structure=evidence_first (persistent, review)
```

Both examples use fixed replies and a fresh in-memory database. Planning, memory updates and checks run locally. After installation you need no network connection, API key or model weights.

## Same words, two ways to help

Of the 80 tickets due this week, 12 are overdue. The same person reads an explanation of the overdue rate in two situations. Both times, they say “This is too complicated.”

| | Learning how the rate works | Preparing for a weekly meeting |
| --- | --- | --- |
| What the user said earlier | “I don’t get why we divide by 80.” | “The meeting starts in two minutes. Give me one sentence I can read aloud.” |
| L1 · Understand the user | The user needs to know what the denominator represents. | The user needs an accurate one-sentence update. |
| L2 · Plan the response | Explain the denominator using these tickets, then show the calculation. | Keep the time frame, scope, and figures. Skip the calculation. |
| L3 · Deliver and check | “We divide by 80 because that’s the total number of tickets due this week. The 12 overdue tickets are part of that group. 12 ÷ 80 = 15%.” | “Of the 80 tickets due this week, 12 are overdue, or 15% of the total.” |

The deadline applies only to the meeting update. A step-by-step explanation may still help next time.

## How the three layers work together

![The agent interprets the request in context, plans a response, and delivers it. Dynamic memory supplies evidence and uses feedback to revise future judgments.](assets/architecture.svg)

| Layer | Key question | Output |
| --- | --- | --- |
| **L1 · Understand the user** | What is the user doing? What evidence do we have of their understanding? | `UserBelief` and `UserSituation` capture the current goal, gaps in understanding, preferences that apply here, available resources, and sources. |
| **L2 · Plan the response** | What would move the task forward? | `InteractionNeeds` and `ResponsePlan` specify what to cover, how to explain it, when to take initiative, and which delivery constraints apply. |
| **L3 · Deliver and check** | What did the agent do? What did the user receive? | `InteractionRecord` captures the delivered reply, tool results, checks, and outcomes that still need evidence. |

The offline planner uses English rules. With nanobot, a model can handle L1 and L2 in a shared planning call. The harness validates its evidence references and keeps a local plan available if validation fails. The host manages tools, permissions and sessions.

## How the user model takes shape

The first layer draws on psychology and human–computer interaction research. For each judgment about the user, the agent asks, **“What evidence supports it? When does it apply?”**

- **CAPS** connects behavior to context. A preference for seeing evidence first in proposal reviews may have little bearing on writing a weekly report.
- **Grounding** distinguishes between what the agent has explained, what the user has acknowledged, and what the user has applied independently. A new task can reveal a new gap.
- **Cognitive load and appraisal** help the agent identify obstacles by considering time pressure, prior knowledge, blocked goals, and feelings the user has expressed.
- **Mixed initiative** guides when to ask a question. The agent asks if the answer would change the next step. Otherwise, it proceeds with the work it can do now.

These ideas guide the choice of action. The agent keeps inferences tentative and avoids diagnosing personality.

## How memory changes

| What the user says | What changes now | What carries forward |
| --- | --- | --- |
| “From now on, show me the evidence first when reviewing proposals.” | Save a personal preference scoped to review mode. | Apply it only during reviews. |
| “Review this proposal. I’m in a hurry this time. Just give me the conclusion.” | Override the preference for this turn. | Start the next review with the evidence. |
| “From now on, lead with the conclusion in reviews too.” | Replace the previous preference with a new version. | Start future reviews with the conclusion. |
| The user withdraws the review rule via `retract`. | Deactivate the preference. | Earlier versions stay inactive. |

When the user withdraws a preference, the agent stops applying it and keeps the revision history. When no relevant evidence is available, the agent can answer the current request directly.

## Explore the implementation

| Start here | What to look for |
| --- | --- |
| [Usage guide](docs/usage.md) · [CLI](src/pa_harness/cli.py) | Run a local plan, inspect memory, connect nanobot or enable local semantic retrieval. |
| [Design](docs/design.md) · [Contracts](src/pa_harness/models.py) · [Policy](src/pa_harness/analysis.py) | Follow evidence from an observation about the user to a response plan. |
| [Memory](docs/memory.md) · [Store](src/pa_harness/store.py) · [Retrieval](src/pa_harness/retrieval.py) | See how scope, corrections, evidence and revisions determine which memories apply. |
| [Turn lifecycle](src/pa_harness/engine.py) · [Delivery](src/pa_harness/delivery.py) · [Outcomes](src/pa_harness/outcomes.py) | Inspect what actually reached the user and how later feedback changes future decisions. |

## Run the tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
ruff check .
```

The core tests use synthetic inputs. With the optional nanobot dependency installed, the suite also exercises the host tool loop, a failed evidence check and recovery using a scripted provider. The [usage guide](docs/usage.md) also explains how to build a searchable, offline preview of the documentation and source.

## Licenses

Code, examples and tests are available under the [MIT License](LICENSE). Original documentation and diagrams are available under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [attribution and third-party notices](NOTICE.md).
