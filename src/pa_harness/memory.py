"""Small deterministic memory operations; no unsupported psychological inference."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

# Explicit terminology equivalences, not claims that distributional similarity
# proves conceptual identity. New/domain-specific aliases require source evidence.
CONCEPT_ALIASES = {
    "random allocation": "randomization",
    "random assignment": "randomization",
    "randomisation": "randomization",
    "confounding variable": "confounder",
}


def normalize_concept(value: str) -> str:
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).strip().casefold())
    return CONCEPT_ALIASES.get(normalized, normalized)


def referenced_ids(value: Any) -> list[str]:
    """Only explicit provenance fields are causal source links, not arbitrary IDs."""
    refs = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"evidence_refs", "source_evidence_refs", "source_refs"} and isinstance(child, list):
                refs.extend(ref for ref in child if isinstance(ref, str))
            elif key == "source_evidence" and isinstance(child, str):
                refs.append(child)
            elif isinstance(child, (dict, list)):
                refs.extend(referenced_ids(child))
    elif isinstance(value, list):
        for child in value:
            refs.extend(referenced_ids(child))
    return list(dict.fromkeys(refs))


def experience_observation(event: dict[str, Any]) -> dict[str, Any]:
    payload = event["payload"]
    observation = payload.get("observation", {})
    if not isinstance(observation, dict):
        observation = {"value": observation}
    outcome = payload.get("outcome", {})
    # Keep separately reported dimensions and unknown attribution; no success
    # reward is inferred from a delivered plan, a tool success or absent feedback.
    return {
        "kind": event["kind"], "observation": observation,
        "outcome": outcome, "user_reported_success": payload.get("user_reported_success"),
        "actual_reply": payload.get("delivered_reply", payload.get("actual_reply", "")),
        "observed_strategy": payload.get("observed_strategy", "unknown"),
        "mode": payload.get("mode"), "interpretation": payload.get("interpretation"),
        "text": payload.get("text", ""),
    }
