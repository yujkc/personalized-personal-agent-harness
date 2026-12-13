[← PA Harness](../README.md) · Design · [Dynamic memory](memory.md)

# One request through the three layers

> “This is too complicated. I still don’t get why we divide by 80 to find this week’s overdue rate.”

The weekly report lists 200 tickets. Of the 80 due this week, 12 are overdue. The agent has already shown the formula. The user’s follow-up pinpoints the missing step. **Why do only 80 of the 200 tickets count?**

![L1 interprets the request, L2 plans the response, and L3 delivers and checks it. All three layers share evidence, preferences, progress, and outcomes.](../assets/architecture.svg)

## L1 · Understand the user

L1 builds a working model of the user for this turn. It considers the user’s goal, what they understand about the task, and what resources they have. That context determines which past interactions matter now.

### How psychology informs the user model

| Principle | What L1 records | How it shapes this reply |
| --- | --- | --- |
| Behavior in context (CAPS) | `conditional_patterns` links a behavior or preference to an activity and its conditions. | “Keep meeting updates to one sentence” applies to meetings. Here the user is learning. |
| Grounding | `knowledge` tracks evidence of understanding for each concept and task. | The user has seen the formula and still has a question about the denominator. |
| Prior knowledge and cognitive load | `task_representation` and `resources` capture the user’s current understanding and cues about available time and attention. | Use the familiar ticket example and save other ways of measuring delays for later. |
| Appraisal | `appraisal` records the event, the blocked goal, feelings the user has expressed, what they can control, and opportunities to act. | The obstacle is clear. How the user feels and how much time they have are unknown. |

L1 grounds its judgments in the user’s words, observable actions, and project facts. “This is too complicated” alone says little about the user’s ability or whether they generally prefer short replies.

### What L1 passes to L2

`UserBelief` brings together relevant information about the user, the project, and the current turn. Within it, `UserSituation` describes the immediate circumstances. Here are a few simplified fields.

| Field | Example value | Basis |
| --- | --- | --- |
| `goal` | Understand why the denominator is 80. | The user asks directly. |
| `task_representation` | Distinguish all tickets from those due this week. | The question and the report’s definition of the rate. |
| `knowledge` | The user has seen the formula and is still asking about the denominator. | The previous reply and the user’s follow-up. |
| `hypotheses` | The user may be counting all 200 tickets. | A tentative explanation that needs testing. |
| `hypothesis_observations` | Can the user identify which tickets count in a different week? | A future observation that could support or challenge the hypothesis. |
| `evidence_refs` | References to the question, the report’s definition, and the previous reply. | Each reference leads back to the original evidence. |

The user might be counting all 200 tickets, or they might understand the scope and still wonder how to turn it into a fraction. Identifying the group first helps either way, so the agent can proceed without another question.

## L2 · Plan the response

`InteractionNeeds` describes what progress would look like this turn. `ResponsePlan` specifies how the agent will help the user get there.

| Decision | Plan for this turn |
| --- | --- |
| Desired progress | The user can identify which tickets belong in the denominator. |
| Essential facts | Of the 80 tickets due this week, 12 are overdue. |
| Order | Identify the group first, then show the division. |
| Scope | Keep the same example and focus on the step the user asked about. |
| Initiative | Answer directly. The report defines which tickets count. |
| Evidence to look for later | The user picks the right denominator in another example or explains what still feels unclear. |

### When to ask a question

The guiding question for mixed initiative is **“Would the answer change the next step?”** The agent can compare up to three options, weighing the benefits, the effort each asks of the user, and the evidence for each choice.

| Situation | Action | What the agent can say |
| --- | --- | --- |
| The report defines the group as tickets due this week. | `proceed` | “We divide by 80 because that’s how many tickets are due this week. Of those, 12 are overdue, so the rate is 15%.” |
| The user is preparing an editable draft and has yet to choose a definition. | `state_assumption` | “If we count the 80 tickets due this week, the overdue rate is 15%.” |
| Two departments use different definitions and the user is about to publish an official figure. | `clarify` | “Should the weekly report count tickets due this week or all open tickets?” |

While waiting for clarification, the agent can organize the confirmed counts and explain how the definitions differ. The agent can explain the trade-offs without assigning the user a psychological score.

## L3 · Deliver and check

The host receives the plan, the context it needs, and excerpts from the evidence. It generates the reply or calls tools under its existing permissions. A preference for proactive help grants no additional permissions.

> Start by circling the 80 tickets due this week. We want to know what fraction of that group is overdue, so we divide by 80. Inside the circle, 12 tickets are overdue. That gives us 12 ÷ 80 = 15%. The other 120 tickets are due at other times, so we leave them out.

L3 checks three things separately.

1. **Explicit constraints.** Check the sentence count, required sections, format, and other requirements that can be verified directly.
2. **Help with the user’s goal.** Read the actual reply. Does it explain why we divide by 80? Giving the figure “15%” alone would leave the original question open.
3. **Execution results.** If the user also requested a file, check the tool result and the file itself. A claim in the reply cannot establish that the write succeeded.

With `buffer_final`, the agent can revise the text once before sending it, without making further tool calls. With `stream_final`, the agent leaves the streamed text intact and records checks afterward. Both modes record the reply the user actually received.

## How feedback changes the next interaction

`InteractionRecord` keeps the plan, draft, delivered reply, check results, and tool status separate. Each new observation updates only what it supports.

| Observation | What changes | What remains unknown |
| --- | --- | --- |
| “Got it.” | Record the user’s acknowledgment. | Can they apply the idea independently in a new task? |
| A week later, “Of the 50 tickets due this week, 5 are overdue, so the rate is 10%.” | Record evidence that the user applied the concept to new data. | How well do they understand other metrics? |
| “Our weekly report only counts tickets from enterprise customers.” | Correct the project definition and recheck the figures. | Have any personal preferences changed? |
| “From now on, just give me the conclusion when I’m presenting.” | Save a preference that applies to presentations. | Would the user also want to skip explanations when learning? |
| No follow-up | Keep the delivery record. The user’s understanding remains unknown. | Was the user satisfied? Did they finish the task? |

## How PA Harness works with the host

- **Before planning**, associate the request with the user, project, session, and current version. Select relevant memories and keep the evidence for this turn fixed. A new request can proceed with no prior memory.
- **During planning**, L1 and L2 usually share a single call. Check the evidence and versions. If the plan is invalid, preserve the trusted state and use the existing local plan. An agreed next step can resume once if its dependencies are unchanged.
- **During execution**, [nanobot](https://github.com/HKUDS/nanobot) manages the model, tools, permissions, and sessions. If an action’s status is uncertain, check existing receipts before retrying to avoid repeating an external action.
- **After delivery**, track task quality, completion, user understanding, effort required of the user, fit with personal preferences, and the effects of the action separately. Evidence for one can leave the others unresolved.

## Design references

These studies inform how PA Harness organizes evidence and chooses how to help. The fields and decision rules are specific to PA Harness.

- [Mischel & Shoda, 1995](https://pubmed.ncbi.nlm.nih.gov/7740090/) · Patterns of behavior across situations
- [Clark & Brennan, 1991](https://web.stanford.edu/~clark/1990s/Clark,%20H.H.%20_%20Brennan,%20S.E.%20_Grounding%20in%20communication_%201991.pdf) · How people establish common ground
- [Kalyuga, Chandler & Sweller, 1998](https://doi.org/10.1518/001872098779480587) · How prior knowledge affects the usefulness of an explanation
- [Scherer, 2009](https://www.cl.cam.ac.uk/~pr10/rs/scherer.pdf) · How people appraise events in relation to their goals
- [Horvitz, 1999](https://erichorvitz.com/chi99horvitz.pdf) · When to take initiative and when to ask for clarification
- [Amershi et al., 2019](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/01/Guidelines-for-Human-AI-Interaction-camera-ready.pdf) · Correction and feedback in human–AI interaction

[Next · Dynamic memory](memory.md)
