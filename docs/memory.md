[← PA Harness](../README.md) · [Design](design.md) · Dynamic memory

# How memory handles corrections

“Just give me the conclusion this time” affects one reply. “From now on, lead with the conclusion when reviewing proposals” affects future reviews. To honor both requests, the agent needs to know when a preference applies and what to stop doing if the user withdraws it.

## From evidence to a working belief

Each belief the agent uses has a source and a scope. Consider this fictional request, recorded as event E1.

> “From now on, show me the evidence first when reviewing proposals. Then give me your recommendation.”

This example omits user and project identifiers and timestamps.

| Field | Example value | Meaning |
| --- | --- | --- |
| `category` | `preference` | Distinguishes preferences from facts, constraints, and evidence of understanding. |
| `key` / `value` | `structure` / `evidence_first` | The key stays the same when the user changes the order. |
| `timescale` | `persistent` | The preference carries over to later turns. |
| `condition` | `review` | It applies only during reviews. |
| `basis` / `support` | `declared` / `explicit` | The user stated the preference directly. |
| `evidence_refs` / `evidence_root_refs` | `[E1]` / `[E1]` | The first field cites the evidence used. The second traces it back to independent sources. |
| `version` / `lifecycle` | `1` / `active` | Version 1 is in effect. |

Three summaries of E1 still trace back to one source. The original observation keeps its date, and the summaries add no independent support for an inference. The agent records counterexamples and the effects of its actions separately.

## One preference over five turns

| Event | What the agent does | Preference history |
| --- | --- | --- |
| **E1** “From now on, show me the evidence first when reviewing proposals.” | Starts the review with evidence. | v1 becomes active. |
| **E2** “Review this proposal. I’m in a hurry this time. Just give me the conclusion.” | Gives only the conclusion. | A one-turn override leaves v1 in place. |
| **E3** “Review another proposal for me.” | Starts with evidence again. | v1 still applies. |
| **E4** “From now on, lead with the conclusion in reviews too.” | Starts with the conclusion. | v2 becomes active and supersedes v1. |
| **E5** The user withdraws the rule with `retract`. | Chooses the order that fits the current task. | v3 records the withdrawal. Both earlier versions stay inactive. |

The offline planner applies E1 to all reviews. To narrow the rule to a specific audience or task, supply a matching context. For E5, use `pa-harness retract structure --scope persistent --condition review` against the database that holds the rule. The [usage guide](usage.md) shows how to inspect the revision history.

**Withdrawal changes future behavior.** The latest revision has `lifecycle` set to `retracted`. Search can still find the original words, but the preference stays inactive. The original events and version history remain on record. Full deletion requires separate handling of the original records, derived data, and indexes.

## Which preference applies?

The agent first filters out inactive records and those whose conditions don’t match. If several records cover the same preference, the following order applies.

1. **Current turn** (`turn`). “Just give me the conclusion this time.” The override expires at the end of the turn.
2. **Project** (`project`). “In this project, order every review by risk.” The instruction applies only within that project.
3. **Personal** (`persistent`). “Show me the evidence first when reviewing proposals.” The preference can carry across projects when the activity and any other conditions match.

Within a scope, explicit support takes priority, followed by recency. When a new statement conflicts with an earlier one, the agent checks the version of each affected record. It sets uncertain updates aside for review so a stale snapshot cannot overwrite the whole user model.

## How retrieval shapes the reply

1. **Set the search scope.** Limit the context by user, project, and task. A matching personal preference can carry over from another project. Conversations from that project stay out of the current input by default.
2. **Find relevant events.** The reference implementation combines keyword matching with optional local semantic search within the project. If the semantic encoder is unavailable, keyword matching still works. Storing the evidence and revision history separately lets the agent rebuild the vector cache.
3. **Check each match.** A similar passage might contain a withdrawn request or belong to a different activity. Check the task, conditions, active version, gaps in understanding, and verifiable outcomes. If the conditions are unclear, keep the preference specific to the circumstances the evidence supports.
4. **Keep only what helps.** Include just the evidence needed to explain this turn’s decisions, along with its sources. An empty result is valid. If the user asks “What’s 15% of 80?” the agent can simply answer “12.” Review preferences have no bearing on that calculation.

For a candidate with no keyword overlap and no applicable state, the [retriever](../src/pa_harness/retrieval.py) requires a semantic score of at least `0.38`. This heuristic can miss paraphrases. For important preferences, store a scoped rule explicitly so retrieval does not depend on wording alone.

## What the three layers share

The reference implementation uses SQLite. Each kind of record answers a different question, so the three layers can update one without drawing conclusions about the others.

| Record | Question | How to update it |
| --- | --- | --- |
| Evidence and interactions | What did each participant say or do? | Keep user statements, agent replies, tool results, and interpretations of those events separate. |
| Current beliefs and versions | Which beliefs apply now, and under what conditions? | Each update, replacement, and withdrawal retains its source. |
| Understanding by concept and task | What has the user demonstrated in this task? | Track exposure, acknowledgment, application, and confusion separately. They can overlap. |
| Project progress | What is complete? What remains open? | A plan to create a file stays pending until the file exists. |
| Feedback and outcomes | What happened after the agent helped? | Link feedback to what the user received. Preserve counterexamples and mark unknown outcomes explicitly. |

A user might choose the right denominator independently in a weekly ticket report and still need help calculating a refund rate. The agent keeps a separate history for each task. The next explanation starts with the difficulty the user is facing now.

## Questions for testing the design

- **Scope.** After a rushed meeting update, can the user still get a full explanation when they want to learn?
- **Withdrawal.** If semantic search finds the original wording of v1 after the user withdraws v2, do both versions stay inactive?
- **Duplicate evidence.** After three summaries of the same statement, does the count of independent sources still equal one?
- **Feedback.** Can the agent confirm that it saved a file while leaving the user’s understanding unknown?
- **Personalization.** Can the agent answer directly when no relevant preference applies?

[Back to the three layers](design.md) · [PA Harness](../README.md)
