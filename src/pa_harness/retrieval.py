"""Offline semantic candidate recall followed by explainable purpose selection.

The encoder is a real sentence embedding model, not token overlap. It never
fetches files. Lexical matching is an explicitly labelled degraded alternative.
Purpose weights are engineering heuristics, not learned user-benefit estimates.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol


class SemanticEncoder(Protocol):
    model_id: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class LocalONNXEncoder:
    """Mean-pool the locally pinned multilingual MiniLM token embeddings on CPU."""

    def __init__(self, directory: str | Path, *, threads: int = 2) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        self._np = np
        directory = Path(directory).expanduser().resolve()
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        model_path = directory / "model.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(f"No local ONNX encoder at {model_path}")
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        expected = manifest.get("files", {}).get("model.onnx", {}).get("sha256")
        if expected and expected != digest:
            raise ValueError("Local encoder model checksum differs from its manifest")
        self.model_id = str(manifest.get("model", "local-onnx")) + ":" + digest
        config_path = directory / "sentence_bert_config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.max_tokens = int(config.get("max_seq_length", 128))
        pooling_path = directory / "pooling_config.json"
        if pooling_path.exists():
            pooling = json.loads(pooling_path.read_text())
            if not pooling.get("pooling_mode_mean_tokens"):
                raise ValueError("LocalONNXEncoder requires mean-token pooling")
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=self.max_tokens)
        pad_id = self._tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = self._tokenizer.token_to_id("[PAD]")
        self._tokenizer.enable_padding(pad_id=pad_id or 0)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(model_path), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._inputs = {item.name for item in self._session.get_inputs()}
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        with self._lock:
            for start in range(0, len(texts), 32):
                encoded = self._tokenizer.encode_batch(texts[start:start + 32])
                np = self._np
                inputs = {
                    "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                    "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
                    "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
                }
                outputs = self._session.run(None, {k: v for k, v in inputs.items() if k in self._inputs})
                hidden = outputs[0]
                if hidden.ndim == 3:
                    mask = inputs["attention_mask"][..., None]
                    pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
                elif hidden.ndim == 2:
                    pooled = hidden
                else:
                    raise ValueError("Encoder did not return token or sentence embeddings")
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                vectors.extend(pooled.tolist())
        return vectors


def conditions_match(condition: str | None, conditions: dict[str, str], mode: str | None,
                     context: dict[str, str] | None = None) -> bool:
    facts = {"activity": mode or "", "mode": mode or "", **(context or {})}
    return (condition is None or condition == mode) and all(facts.get(k) == v for k, v in conditions.items())


def chunks(text: str, width: int = 480) -> list[str]:
    """Search all source text in overlapping windows, not just the first tokens."""
    if len(text) <= width:
        return [text]
    return [text[start:start + width] for start in range(0, len(text), width - 100)]


class PurposeRetriever:
    def __init__(self, encoder: SemanticEncoder | None = None, *, degraded_reason: str = "") -> None:
        self.encoder = encoder
        self.status = {"status": "semantic" if encoder else "degraded", "model": encoder.model_id if encoder else None,
                       "reason": degraded_reason or ("" if encoder else "No local semantic encoder configured; lexical recall only")}
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.RLock()

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self.encoder is None:
            return []
        with self._lock:
            missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
            if missing:
                encoded = self.encoder.encode(missing)
                if len(encoded) != len(missing):
                    raise ValueError("Encoder returned the wrong number of vectors")
                for text, vector in zip(missing, encoded, strict=True):
                    norm = math.sqrt(sum(value * value for value in vector))
                    if not norm or not all(math.isfinite(value) for value in vector):
                        raise ValueError("Encoder returned an invalid vector")
                    self._cache[text] = [value / norm for value in vector]
            result = [self._cache[text] for text in texts]
            while len(self._cache) > 20000:
                self._cache.popitem(last=False)
            return result

    def rank(self, query: str, mode: str, candidates: list[dict[str, Any]], limit: int,
             *, tokenize: Any, similarity: Any, snippet: Any) -> list[dict[str, Any]]:
        if not candidates or limit <= 0:
            return []
        tokens = tokenize(query)
        passages = [chunks(item["content"]) for item in candidates]
        semantic_scores: list[tuple[float, str]] = [(0.0, "")] * len(candidates)
        semantic_available = self.encoder is not None
        if semantic_available:
            try:
                vectors = self._encode([query, *(part for group in passages for part in group)])
                self.status = {"status": "semantic", "model": self.encoder.model_id, "reason": ""}
                query_vector, cursor = vectors[0], 1
                for index, group in enumerate(passages):
                    scored = []
                    for part in group:
                        vector = vectors[cursor]
                        if len(vector) != len(query_vector):
                            raise ValueError("Encoder vector dimensions differ")
                        scored.append((sum(a * b for a, b in zip(query_vector, vector, strict=True)), part))
                        cursor += 1
                    semantic_scores[index] = max(scored, key=lambda pair: pair[0])
            except Exception as exc:  # noqa: BLE001 — keep local recall available on encoder failure
                # Native runtime failures and pluggable encoder exceptions use
                # different exception hierarchies. Never label fallback semantic.
                semantic_available = False
                self.status = {"status": "degraded", "model": self.encoder.model_id,
                               "reason": f"Semantic encode failed: {type(exc).__name__}: {exc}"}
        ranked = []
        for item, (semantic, passage) in zip(candidates, semantic_scores, strict=True):
            lexical = similarity(tokens, item["content"])
            applicable = bool(item.get("applicable"))
            # This is a relevance threshold, not a calibrated confidence or reward.
            if lexical <= 0 and not applicable and (not semantic_available or semantic < 0.38):
                continue
            reasons = []
            relevance = max(lexical, semantic if semantic_available and semantic >= 0.38 else 0, 0.25 if applicable else 0)
            purpose = 0.0
            if item.get("mode") == mode:
                purpose += 0.10
                reasons.append("same activity")
            elif item.get("mode") and item["mode"] != mode:
                purpose -= 0.12
                reasons.append("different activity")
            kind = item["kind"]
            if kind == "project" and re.match(r"^(continue\b|what next\b|status\b)", query.strip(), re.IGNORECASE):
                purpose += 0.35
                reasons.append("resume unfinished project")
            if kind == "state":
                purpose += 0.13
                reasons.append("applicable current claim")
                if item.get("counterevidence_refs"):
                    purpose -= 0.04
                    reasons.append("retain counterevidence")
            if kind == "grounding" and mode == "learning":
                purpose += 0.15
                reasons.append("adjust explanation starting point")
            if kind in {"experience", "support_outcome", "feedback", "feedback_interpretation"}:
                purpose += 0.12
                reasons.append("observe delivered support and outcome; unknown is not success")
            score = relevance + purpose
            excerpt = (passage if semantic_available and semantic > lexical and len(item["content"]) > 2400
                       else snippet(item["content"], tokens))
            ranked.append({**item, "content": excerpt, "score": round(score, 6),
                           "semantic_score": round(semantic, 6) if semantic_available else None,
                           "lexical_score": round(lexical, 6),
                           "retrieval_method": "semantic+lexical+purpose" if semantic_available else "lexical+purpose (degraded)",
                           "selection_reason": reasons})
        ranked.sort(key=lambda item: (item["score"], item.get("created_at", "")), reverse=True)
        selected, seen = [], set()
        # Exact derivations share roots and purpose: keep one useful representative.
        for item in ranked:
            roots = tuple(sorted(item.get("evidence_root_refs") or item.get("evidence_refs", [])))
            purpose_group = "outcome" if item["kind"] in {"experience", "support_outcome", "feedback_interpretation"} else item["kind"]
            identity = (roots, purpose_group, item.get("entry_id"), item.get("task_scope", ""),
                        item.get("concept_id"), item.get("observation_dimension"))
            if identity in seen:
                continue
            seen.add(identity)
            selected.append({k: v for k, v in item.items() if k not in {"applicable", "created_at"}})
            if len(selected) >= min(limit, 100):
                break
        return selected
