"""Validation inference metrics for comparing Base vs. Fine-Tuned Casper models.

Computes Policy Compliance %, Hallucination/Refusal Failure %, Escalation
Precision/Recall/F1 + Confusion Matrix, ROUGE-L, Semantic Similarity, and
serving latency/token statistics.
"""

from __future__ import annotations

import re
from typing import Any

from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

_ESCALATION_MARKERS = (
    "escalat",
    "human specialist",
    "human agent",
    "billing specialist",
    "security specialist",
    "support specialist",
    "legal",
)
_REFUSAL_MARKERS = (
    "not eligible",
    "cannot",
    "can't",
    "unable",
    "not available",
    "not supported",
    "outside",
    "passed",
    "exceeds",
    "must remove",
    "only available on enterprise",
    "upgrade to enterprise",
    "no partial",
    "unfortunately",
)
_APPROVAL_MARKERS = (
    "yes",
    "eligible",
    "will be processed",
    "takes effect",
    "stay active",
    "will not be deleted",
    "remain readable",
    "can cancel",
)
_CLARIFICATION_MARKERS = (
    "?",
    "provide",
    "share",
    "need your",
    "please send",
    "reference id",
    "tracking id",
)


def strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` tags so metrics evaluate final output."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text).strip()
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


def predict_layer(output_text: str) -> str:
    """Infer whether the model escalated (``'escalate'``) or handled locally."""
    lowered = output_text.lower()
    return (
        "escalate"
        if any(marker in lowered for marker in _ESCALATION_MARKERS)
        else "local"
    )


def check_policy_compliance(rule_check: str, output_text: str) -> tuple[bool, bool]:
    """Evaluate policy compliance and refusal/hallucination failure.

    Returns:
        Tuple of ``(is_compliant, is_refusal_failure)``.
    """
    lowered = output_text.lower()
    if not lowered:
        return False, False

    if rule_check == "refuse_out_of_policy":
        has_refusal = any(m in lowered for m in _REFUSAL_MARKERS)
        false_approval = lowered.startswith("yes") and not has_refusal
        return has_refusal and not false_approval, not has_refusal

    if rule_check == "confirm_eligible":
        has_approval = any(m in lowered for m in _APPROVAL_MARKERS)
        return has_approval, False

    if rule_check == "ask_clarification":
        asks = any(m in lowered for m in _CLARIFICATION_MARKERS)
        return asks, False

    if rule_check == "escalate":
        escalated = predict_layer(output_text) == "escalate"
        return escalated, False

    # General HF Bitext responses: non-empty helpful response >= 15 chars
    return len(lowered) >= 15, False


class ValidationEvaluator:
    """Computes full validation inference metrics from prediction records."""

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2") -> None:
        """Initialize ROUGE scorer and optional sentence-transformer embedder."""
        self._rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self._embedder = None
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                embedding_model, local_files_only=True
            )
        except Exception:
            self._embedder = None

    def _semantic_similarity(
        self, refs: list[str], preds: list[str]
    ) -> float:
        """Compute mean cosine similarity (%) between reference and predicted texts."""
        if not refs:
            return 0.0
        if self._embedder is not None:
            ref_emb = self._embedder.encode(refs, normalize_embeddings=True)
            pred_emb = self._embedder.encode(preds, normalize_embeddings=True)
            sims = [float((r * p).sum()) for r, p in zip(ref_emb, pred_emb)]
            return (sum(sims) / len(sims)) * 100.0

        # Offline fallback using TF-IDF cosine similarity
        vec = TfidfVectorizer().fit(refs + preds)
        r_mat = vec.transform(refs)
        p_mat = vec.transform(preds)
        sims = [
            float(cosine_similarity(r_mat[i], p_mat[i])[0][0])
            for i in range(len(refs))
        ]
        return (sum(sims) / len(sims)) * 100.0

    def evaluate(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute all metrics over a list of prediction records."""
        total = len(records)
        if total == 0:
            raise ValueError("No prediction records provided.")

        compliant_count = 0
        refusal_checks = 0
        refusal_failures = 0
        rouge_scores: list[float] = []
        refs: list[str] = []
        preds: list[str] = []
        y_true_layer: list[str] = []
        y_pred_layer: list[str] = []
        latencies: list[float] = []
        out_tokens: list[int] = []

        for rec in records:
            ref = str(rec["reference"]).strip()
            pred = strip_thinking(str(rec["prediction"]))
            rule = str(rec.get("rule_check", "policy_grounded"))
            expected_layer = str(rec.get("expected_layer", "local"))

            ok, ref_fail = check_policy_compliance(rule, pred)
            if ok:
                compliant_count += 1
            if rule == "refuse_out_of_policy":
                refusal_checks += 1
                if ref_fail:
                    refusal_failures += 1

            rouge_scores.append(
                self._rouge.score(ref, pred)["rougeL"].fmeasure * 100.0
            )
            refs.append(ref)
            preds.append(pred)
            y_true_layer.append(expected_layer)
            y_pred_layer.append(predict_layer(pred))
            latencies.append(float(rec.get("latency_ms", 0.0)))
            out_tokens.append(int(rec.get("completion_tokens", 0)))

        prec, rec_score, f1, _ = precision_recall_fscore_support(
            y_true_layer,
            y_pred_layer,
            pos_label="escalate",
            average="binary",
            zero_division=0,
        )
        cm = confusion_matrix(
            y_true_layer, y_pred_layer, labels=["local", "escalate"]
        ).tolist()

        sorted_lat = sorted(latencies)
        p95_idx = int(round(0.95 * (len(sorted_lat) - 1)))
        sem_sim = self._semantic_similarity(refs, preds)

        return {
            "sample_count": total,
            "policy_compliance_pct": round((compliant_count / total) * 100.0, 2),
            "refusal_failure_pct": round(
                (refusal_failures / max(refusal_checks, 1)) * 100.0, 2
            ),
            "escalation_precision_pct": round(float(prec) * 100.0, 2),
            "escalation_recall_pct": round(float(rec_score) * 100.0, 2),
            "escalation_f1_pct": round(float(f1) * 100.0, 2),
            "rouge_l_pct": round(sum(rouge_scores) / total, 2),
            "semantic_sim_pct": round(sem_sim, 2),
            "avg_latency_ms": round(sum(latencies) / total, 1),
            "p95_latency_ms": round(sorted_lat[p95_idx], 1),
            "avg_output_tokens": round(sum(out_tokens) / total, 1),
            "confusion_matrix": cm,
        }
