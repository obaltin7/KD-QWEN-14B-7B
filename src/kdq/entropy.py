"""Predictive entropy and NLL at scored token positions (revision analysis, not pre-registered).

Entropy is computed in fp32 at temperature 1 over the real vocabulary (the first vocab_cut logits,
the support used by the training losses). Two NLLs are returned: over the same truncated support
(the CE of the training code) and over the model's full output vocabulary (the convention of the
WikiText-2 perplexity in eval_general.py, so that the perplexity is comparable with results/general).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

from .distill import forward_selected, prediction_positions

CHUNK = 512   # rows per fp32 softmax (bounds the transient memory at V = 152064)


def token_stats(logits: torch.Tensor, targets: torch.Tensor, vocab_cut: int) -> dict[str, torch.Tensor]:
    """Per-position entropy (nats, truncated support) and NLLs. logits (N, V) any dtype, targets (N,)."""
    if targets.numel() and int(targets.max()) >= vocab_cut:
        raise ValueError(f"target id {int(targets.max())} outside the real vocabulary ({vocab_cut})")
    ent, nll_cut, nll_full = [], [], []
    for i in range(0, logits.shape[0], CHUNK):
        x = logits[i:i + CHUNK].float()
        t = targets[i:i + CHUNK, None]
        lp = F.log_softmax(x[:, :vocab_cut], dim=-1)
        ent.append(torch.special.entr(lp.exp()).sum(-1))
        nll_cut.append(-lp.gather(1, t)[:, 0])
        nll_full.append(-F.log_softmax(x, dim=-1).gather(1, t)[:, 0])
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0)   # noqa: E731
    return {"entropy": cat(ent), "nll_cut": cat(nll_cut), "nll_full": cat(nll_full)}


def sums(stats: Mapping[str, torch.Tensor]) -> dict:
    """Python-float sums of token_stats plus the token count."""
    n = int(stats["entropy"].numel())
    return {"n_tokens": n, "entropy_sum": float(stats["entropy"].double().sum()),
            "nll_cut_sum": float(stats["nll_cut"].double().sum()),
            "nll_sum": float(stats["nll_full"].double().sum())}


def with_means(rec: dict) -> dict:
    n = rec["n_tokens"]
    rec.update({"entropy_mean": rec["entropy_sum"] / n if n else None,
                "nll_cut_mean": rec["nll_cut_sum"] / n if n else None,
                "nll_mean": rec["nll_sum"] / n if n else None})
    return rec


def gsm8k_batch_stats(model, batch: Mapping[str, torch.Tensor], vocab_cut: int) -> list[dict]:
    """Teacher-forced statistics per example at the answer positions (those predicting answer + eos
    tokens, exactly the CE/KL positions of training). batch: distill.collate output on the model device."""
    b, t, targets = prediction_positions(batch["labels"])
    with torch.inference_mode():
        logits, _ = forward_selected(model, batch, b, t, False)
        st = token_stats(logits, targets, vocab_cut)
    out = []
    for i in range(batch["labels"].shape[0]):
        m = b == i
        out.append(with_means(sums({k: v[m] for k, v in st.items()})))
    return out


def aggregate(records: Sequence[Mapping]) -> dict:
    """Token-weighted totals over window/example records (records with an error are excluded)."""
    ok = [r for r in records if not r.get("error")]
    n = sum(r["n_tokens"] for r in ok)
    tot = {k: sum(r[k] for r in ok) for k in ("entropy_sum", "nll_cut_sum", "nll_sum")}
    per = [r["entropy_mean"] for r in ok if r.get("entropy_mean") is not None]
    return {
        "n_records": len(records), "n_errors": len(records) - len(ok), "n_tokens": n,
        "entropy_mean": tot["entropy_sum"] / n if n else None,              # token-weighted, nats
        "entropy_mean_per_record": sum(per) / len(per) if per else None,    # unweighted mean of record means
        "nll_cut_mean": tot["nll_cut_sum"] / n if n else None,
        "ppl_cut": math.exp(tot["nll_cut_sum"] / n) if n else None,
        "nll_mean": tot["nll_sum"] / n if n else None,                      # full output vocabulary
        "ppl": math.exp(tot["nll_sum"] / n) if n else None,
        **tot,
    }
