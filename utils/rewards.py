from collections import Counter
import math
from typing import List, Sequence

import bleu


def _tokenize(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    return bleu.normalize(text)


def sentence_bleu4(pred: str, gold: str, max_n: int = 4) -> float:
    """
    Sentence-level smoothed BLEU-4 (add-1 smoothing for n >= 2, Lin & Och 2004).
    Returns a float in [0.0, 1.0].
    """
    hyp = _tokenize(pred)
    ref = _tokenize(gold)
    if not hyp or not ref:
        return 0.0

    log_prec_sum = 0.0
    for n in range(1, max_n + 1):
        hyp_ngrams = Counter(tuple(hyp[i:i + n]) for i in range(max(0, len(hyp) - n + 1)))
        ref_ngrams = Counter(tuple(ref[i:i + n]) for i in range(max(0, len(ref) - n + 1)))

        matches = sum(min(cnt, ref_ngrams[ng]) for ng, cnt in hyp_ngrams.items())
        total = sum(hyp_ngrams.values())

        if n == 1:
            if matches == 0 or total == 0:
                return 0.0
            prec = matches / total
        else:
            prec = (matches + 1.0) / (total + 1.0)

        log_prec_sum += math.log(prec)

    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1.0 - len(ref) / len(hyp))
    return float(bp * math.exp(log_prec_sum / max_n))


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for token_a in a:
        curr = [0] * (n + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def sentence_rouge_l(pred: str, gold: str, beta: float = 1.2) -> float:
    """
    Sentence-level ROUGE-L F-score in [0.0, 1.0].
    """
    hyp = _tokenize(pred)
    ref = _tokenize(gold)
    if not hyp or not ref:
        return 0.0

    lcs = _lcs_length(hyp, ref)
    if lcs == 0:
        return 0.0

    prec = lcs / len(hyp)
    rec = lcs / len(ref)
    beta_sq = beta * beta
    return float((1.0 + beta_sq) * prec * rec / (rec + beta_sq * prec))


def compute_metric_rewards(
    preds: Sequence[str],
    golds: Sequence[str],
    metric: str = "hybrid",
    bleu_weight: float = 0.5,
) -> List[float]:
    """
    Compute per-sentence evaluation metric rewards for SCST.

    Args:
        preds: decoded candidate comments
        golds: decoded reference comments
        metric: one of 'bleu4', 'rouge_l', 'hybrid'
        bleu_weight: weight of BLEU-4 when metric == 'hybrid'
    """
    rewards: List[float] = []
    for pred, gold in zip(preds, golds):
        if metric == "bleu4":
            r = sentence_bleu4(pred, gold)
        elif metric == "rouge_l":
            r = sentence_rouge_l(pred, gold)
        elif metric == "hybrid":
            r = bleu_weight * sentence_bleu4(pred, gold) + (1.0 - bleu_weight) * sentence_rouge_l(pred, gold)
        else:
            raise ValueError(f"Unsupported metric: {metric!r}. Choose from 'bleu4', 'rouge_l', 'hybrid'.")
        rewards.append(r)
    return rewards
