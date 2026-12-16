"""Decision engine backends: shared-context evaluation, zero-shot encoders, and calibrated probes."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from system1_decision.calibration import TemperatureScaler, normalize_probs
from system1_decision.contracts import (
    BoolSpec,
    ChoiceSpec,
    DecisionBatchRequest,
    DecisionBatchResponse,
    DecisionResult,
    DecisionSpec,
    ScoreSpec,
)


def _shannon_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)))


def _result_from_distribution(
    spec: DecisionSpec,
    labels: list[str],
    probs_vec: np.ndarray,
    latency_ms: float,
) -> DecisionResult:
    p = normalize_probs(probs_vec.reshape(1, -1))[0]
    prob_map = {lbl: float(p[i]) for i, lbl in enumerate(labels)}
    entropy = _shannon_entropy(p)

    if isinstance(spec, ChoiceSpec):
        best_idx = int(np.argmax(p))
        conf = float(p[best_idx])
        return DecisionResult(
            name=spec.name,
            kind="choice",
            value=labels[best_idx],
            probabilities=prob_map,
            confidence=conf,
            entropy=entropy,
            abstain=conf < spec.abstain_threshold,
            latency_ms=float(latency_ms),
        )

    if isinstance(spec, BoolSpec):
        p_true = float(p[0])
        val = p_true >= spec.positive_threshold
        conf = float(max(p_true, 1.0 - p_true))
        abstain = abs(p_true - spec.positive_threshold) < spec.abstain_margin
        return DecisionResult(
            name=spec.name,
            kind="bool",
            value=bool(val),
            probabilities=prob_map,
            confidence=conf,
            entropy=entropy,
            abstain=bool(abstain),
            latency_ms=float(latency_ms),
        )

    if isinstance(spec, ScoreSpec):
        sorted_levels = sorted(spec.anchors.keys())
        level_probs = np.array([prob_map[str(k)] for k in sorted_levels], dtype=np.float64)
        expected_score = float(np.sum(np.array(sorted_levels, dtype=np.float64) * level_probs))
        conf = float(np.max(level_probs))
        return DecisionResult(
            name=spec.name,
            kind="score",
            value=round(expected_score, 4),
            probabilities=prob_map,
            confidence=conf,
            entropy=entropy,
            abstain=conf < spec.abstain_threshold,
            latency_ms=float(latency_ms),
        )

    raise TypeError(f"Unsupported spec type: {type(spec)}")


def _spec_labels_and_descriptions(spec: DecisionSpec) -> tuple[list[str], list[str]]:
    if isinstance(spec, ChoiceSpec):
        return [o.key for o in spec.options], [o.description for o in spec.options]
    if isinstance(spec, BoolSpec):
        neg = spec.negative_hypothesis or f"The statement is false: {spec.hypothesis}"
        return ["true", "false"], [spec.hypothesis, neg]
    if isinstance(spec, ScoreSpec):
        levels = sorted(spec.anchors.keys())
        return [str(k) for k in levels], [spec.anchors[k] for k in levels]
    raise TypeError(f"Unsupported spec type: {type(spec)}")


class DecisionEngine(ABC):
    """Base interface supporting shared-context batch decision evaluation."""

    backend_name: str = "base"

    def encode_context(self, context: str) -> Any:
        """Encode the input context once before evaluating parallel decision branches."""
        return context

    @abstractmethod
    def score_spec_with_context(
        self,
        encoded_context: Any,
        spec: DecisionSpec,
    ) -> np.ndarray:
        """Return raw logits vector for the spec's options given an encoded context."""

    def logits_to_probs(
        self,
        logits: np.ndarray,
        scaler: TemperatureScaler | None = None,
    ) -> np.ndarray:
        if scaler is not None:
            return scaler.transform_proba(logits)
        return softmax(logits, axis=-1)

    def evaluate_batch(
        self,
        request: DecisionBatchRequest,
        scaler: TemperatureScaler | None = None,
    ) -> DecisionBatchResponse:
        t0 = time.perf_counter()
        encoded = self.encode_context(request.context)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        results: list[DecisionResult] = []
        for spec in request.decisions:
            b0 = time.perf_counter()
            labels, _ = _spec_labels_and_descriptions(spec)
            logits = self.score_spec_with_context(encoded, spec).reshape(1, -1)
            probs = self.logits_to_probs(logits, scaler=scaler)[0]
            branch_ms = (time.perf_counter() - b0) * 1000.0
            results.append(_result_from_distribution(spec, labels, probs, branch_ms))

        total_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionBatchResponse(
            backend=self.backend_name,
            results=results,
            total_latency_ms=float(total_ms),
            context_encode_ms=float(encode_ms),
        )

    def predict_choice_logits(
        self,
        texts: Sequence[str],
        spec: ChoiceSpec,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score a list of texts against a ChoiceSpec and return (logits [N, K], latencies_ms [N])."""
        logits_rows: list[np.ndarray] = []
        latencies: list[float] = []
        for text in texts:
            t0 = time.perf_counter()
            enc = self.encode_context(text)
            logits = self.score_spec_with_context(enc, spec)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            logits_rows.append(logits)
            latencies.append(dt_ms)
        return np.vstack(logits_rows), np.asarray(latencies, dtype=np.float64)


class DeterministicMockBackend(DecisionEngine):
    """Offline lexical + hashed-projection backend for unit tests and CI."""

    backend_name = "mock-offline"

    @staticmethod
    def _tokens(text: str) -> set[str]:
        cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
        return {tok for tok in cleaned.split() if len(tok) > 1}

    @staticmethod
    def _hash_tiebreak(context: str, desc: str) -> float:
        digest = hashlib.blake2b(f"{context}||{desc}".encode("utf-8"), digest_size=4).digest()
        val = int.from_bytes(digest, "little") / float(2**32)
        return (val - 0.5) * 0.05

    def encode_context(self, context: str) -> dict[str, Any]:
        return {"text": context, "tokens": self._tokens(context)}

    def score_spec_with_context(
        self,
        encoded_context: Any,
        spec: DecisionSpec,
    ) -> np.ndarray:
        ctx_tokens = encoded_context["tokens"]
        ctx_text = encoded_context["text"]
        _, descriptions = _spec_labels_and_descriptions(spec)
        scores: list[float] = []
        for desc in descriptions:
            opt_tokens = self._tokens(desc)
            overlap = len(ctx_tokens & opt_tokens)
            union = max(1, len(ctx_tokens | opt_tokens))
            jaccard = overlap / math.sqrt(union)
            scores.append(4.0 * jaccard + self._hash_tiebreak(ctx_text, desc))
        return np.asarray(scores, dtype=np.float64)


class HeadlessBiEncoderBackend(DecisionEngine):
    """Zero-shot dual-encoder classifier using FastEmbed ONNX embeddings on CPU."""

    backend_name = "biencoder-zeroshot"

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        default_temperature: float = 0.05,
        threads: int | None = None,
    ) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.default_temperature = default_temperature
        self._embedder = TextEmbedding(model_name=model_name, threads=threads)
        self._label_cache: dict[tuple[str, ...], np.ndarray] = {}

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        vecs = list(self._embedder.embed(list(texts), batch_size=batch_size))
        arr = np.asarray(vecs, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    def _get_option_matrix(self, descriptions: list[str]) -> np.ndarray:
        key = tuple(descriptions)
        if key not in self._label_cache:
            self._label_cache[key] = self.embed_texts(descriptions, batch_size=32)
        return self._label_cache[key]

    def encode_context(self, context: str) -> np.ndarray:
        return self.embed_texts([context], batch_size=1)[0]

    def score_spec_with_context(
        self,
        encoded_context: Any,
        spec: DecisionSpec,
    ) -> np.ndarray:
        _, descriptions = _spec_labels_and_descriptions(spec)
        opt_mat = self._get_option_matrix(descriptions)
        sims = opt_mat @ encoded_context
        return sims / self.default_temperature

    def predict_choice_logits(
        self,
        texts: Sequence[str],
        spec: ChoiceSpec,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pre-warm option cache and measure true per-query single-text CPU latency."""
        _, descriptions = _spec_labels_and_descriptions(spec)
        _ = self._get_option_matrix(descriptions)
        return super().predict_choice_logits(texts, spec)


class NLIZeroShotBackend(DecisionEngine):
    """Zero-shot DeBERTa NLI cross-encoder evaluating context-to-option entailment."""

    backend_name = "nli-cross-encoder"

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
        hypothesis_template: str = "This user request is about {}.",
        max_length: int = 192,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.hypothesis_template = hypothesis_template
        self.max_length = max_length
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self._model.eval()

        id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        self._entail_idx = next(
            (i for i, lbl in id2label.items() if "entail" in lbl and "not" not in lbl),
            None,
        )
        self._contra_idx = next(
            (i for i, lbl in id2label.items() if "contrad" in lbl or "not_entail" in lbl),
            None,
        )
        if self._entail_idx is None:
            raise ValueError(f"Could not find entailment label in NLI id2label: {id2label}")

    def encode_context(self, context: str) -> str:
        return context

    def score_spec_with_context(
        self,
        encoded_context: Any,
        spec: DecisionSpec,
    ) -> np.ndarray:
        _, descriptions = _spec_labels_and_descriptions(spec)
        hypotheses = [self.hypothesis_template.format(desc) for desc in descriptions]
        premises = [str(encoded_context)] * len(hypotheses)

        inputs = self._tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            raw_logits = self._model(**inputs).logits.cpu().numpy()

        if self._contra_idx is not None:
            scores = raw_logits[:, self._entail_idx] - raw_logits[:, self._contra_idx]
        else:
            scores = raw_logits[:, self._entail_idx]
        return np.asarray(scores, dtype=np.float64)


class FewShotCalibratedProbeBackend(DecisionEngine):
    """Frozen FastEmbed bi-encoder embeddings + regularized multinomial logistic probe."""

    backend_name = "fewshot-calibrated-probe"

    def __init__(
        self,
        biencoder: HeadlessBiEncoderBackend | None = None,
        c_reg: float = 2.0,
        class_keys: list[str] | None = None,
    ) -> None:
        self.biencoder = biencoder or HeadlessBiEncoderBackend()
        self.c_reg = c_reg
        self.class_keys = class_keys or []
        self.clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=42)
        self._is_fit = False

    def fit(
        self,
        train_texts: Sequence[str],
        y_train: np.ndarray,
        class_keys: list[str],
    ) -> FewShotCalibratedProbeBackend:
        x_emb = self.biencoder.embed_texts(train_texts, batch_size=32)
        self.clf.fit(x_emb, y_train)
        self.class_keys = list(class_keys)
        self._is_fit = True
        return self

    def encode_context(self, context: str) -> np.ndarray:
        return self.biencoder.encode_context(context)

    def score_spec_with_context(
        self,
        encoded_context: Any,
        spec: DecisionSpec,
    ) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("FewShotCalibratedProbeBackend must be fit() before scoring.")
        if not isinstance(spec, ChoiceSpec):
            raise ValueError("Linear probe backend only supports fixed ChoiceSpec classes.")

        raw = self.clf.decision_function(encoded_context.reshape(1, -1))[0]
        if raw.ndim == 0 or len(self.clf.classes_) == 2:
            val = float(raw) if np.ndim(raw) == 0 else float(raw[0])
            raw = np.array([-val, val], dtype=np.float64)

        key_to_col = {
            self.class_keys[int(cls_idx)]: col_i
            for col_i, cls_idx in enumerate(self.clf.classes_)
        }
        ordered = np.array([raw[key_to_col[opt.key]] for opt in spec.options], dtype=np.float64)
        return ordered


class TfidfCalibratedBackend(DecisionEngine):
    """Zero-embedding lexical TF-IDF + Logistic Regression baseline."""

    backend_name = "tfidf-calibrated"

    def __init__(self, c_reg: float = 3.0, class_keys: list[str] | None = None) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=42)
        self.class_keys = class_keys or []
        self._is_fit = False

    def fit(
        self,
        train_texts: Sequence[str],
        y_train: np.ndarray,
        class_keys: list[str],
    ) -> TfidfCalibratedBackend:
        x_tfidf = self.vectorizer.fit_transform(list(train_texts))
        self.clf.fit(x_tfidf, y_train)
        self.class_keys = list(class_keys)
        self._is_fit = True
        return self

    def encode_context(self, context: str) -> Any:
        return self.vectorizer.transform([context])

    def score_spec_with_context(
        self,
        encoded_context: Any,
        spec: DecisionSpec,
    ) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("TfidfCalibratedBackend must be fit() before scoring.")
        if not isinstance(spec, ChoiceSpec):
            raise ValueError("TF-IDF probe backend only supports fixed ChoiceSpec classes.")

        raw = self.clf.decision_function(encoded_context)[0]
        if raw.ndim == 0 or len(self.clf.classes_) == 2:
            val = float(raw) if np.ndim(raw) == 0 else float(raw[0])
            raw = np.array([-val, val], dtype=np.float64)

        key_to_col = {
            self.class_keys[int(cls_idx)]: col_i
            for col_i, cls_idx in enumerate(self.clf.classes_)
        }
        ordered = np.array([raw[key_to_col[opt.key]] for opt in spec.options], dtype=np.float64)
        return ordered


def load_backend_from_env(backend_name: str | None = None) -> DecisionEngine:
    """Instantiate a DecisionEngine from env/name (`mock`, `biencoder`, `nli`)."""
    import os

    selected = (backend_name or os.getenv("DECISION_BACKEND", "biencoder")).strip().lower()
    if selected in {"mock", "mock-offline"}:
        return DeterministicMockBackend()
    if selected in {"biencoder", "biencoder-zeroshot"}:
        return HeadlessBiEncoderBackend()
    if selected in {"nli", "nli-cross-encoder"}:
        return NLIZeroShotBackend()
    raise ValueError(f"Unsupported DECISION_BACKEND: {selected}")
