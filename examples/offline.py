"""Apply the same correction in two contexts. All replies are fixed examples."""

from pa_harness import EvidenceMemory, Harness, TurnRequest


def demonstrate(mode: str, goal: str) -> None:
    # Use independent histories so one example cannot influence the other.
    with EvidenceMemory(":memory:") as memory:
        harness = Harness(memory)
        initial = TurnRequest(user_id="reader", project_id="report", mode=mode, message=goal)
        turn = harness.prepare(initial)
        harness.finish(turn, "Compute the ratio of overdue items to all items due this week.")

        # Reuse the session, but give the follow-up its own turn ID.
        correction = TurnRequest(
            user_id=initial.user_id,
            project_id=initial.project_id,
            session_id=initial.session_id,
            message="This is too complicated.",
        )
        follow_up = harness.prepare(correction)
        plan = follow_up.plan
        print(f"\n{goal}\n{correction.message}")
        print(f"Plan | {plan.support_mode} | {plan.structure} | {plan.information_density} density")
        print(f"Guidance | {plan.must_cover[-1]}")

        # A real host would generate a reply from the request and plan here.
        replies = {
            "learning": (
                "For example, only 80 tickets are due this week, so 80 is the denominator. "
                "Of those, 12 are overdue. Dividing 12 by 80 gives 15%."
            ),
            "execution": "Of the 80 tickets due this week, 12 are overdue, or 15% of the total.",
        }
        record = harness.finish(follow_up, replies[plan.support_mode])
        print(f"Fixed reply | {record.reply}")
        print(f"Checks | {len(record.check.violations)} violations | user outcome {record.user_outcome}")


if __name__ == "__main__":
    demonstrate("learning", "Explain the overdue rate. I don't understand the denominator.")
    demonstrate("execution", "Write a one-sentence update for the weekly meeting.")
