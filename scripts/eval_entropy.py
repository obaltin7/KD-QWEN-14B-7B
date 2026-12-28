"""Predictive entropy of a model on WikiText-2 and on GSM8K test (revision analysis, not pre-registered).

HF transformers, bf16 forward pass, no chat template; entropy and NLL are computed in fp32.
  (a) WikiText-2 test: the windows and scored tokens of eval_general.py (window 2048, stride 512).
      Mean entropy (nats, temperature 1, real vocabulary = first train.kd.vocab_cut logits), mean NLL and
      perplexity over the full output vocabulary (same method as results/general, hence comparable) and
      over the truncated support.
  (b) GSM8K test, teacher-forced: prompt "Question: ...\nAnswer:" and target " solution" + eos, tokenised
      exactly as in training; mean entropy and NLL at the answer positions only.

Outputs in <out>/: wikitext2_entropy.jsonl (per window), gsm8k_entropy.jsonl (per example), summary.json
(written last; its presence marks the run as complete).

Example:
  python scripts/eval_entropy.py --model student_instruct --out results/revision/entropy/student_instruct
  python scripts/eval_entropy.py --model student_instruct --adapter $WORKSPACE/runs/S2_seed42_rev/adapter \
      --out results/revision/entropy/S2_seed42_rev
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kdq.config import load_config, repo_path  # noqa: E402
from kdq.data import load_gsm8k, save_json  # noqa: E402
from kdq.evaluation import write_jsonl  # noqa: E402
from kdq.general import ItemError, load_task_dataset, plan_windows, run_batched  # noqa: E402
from kdq.utils import adapter_tag, run_metadata, set_seed  # noqa: E402

PARTS = ("wikitext2", "gsm8k")


def run_wikitext(lm, texts, window: int, stride: int, bs: int, limit: int | None, vocab_cut: int):
    """Mirrors eval_general.run_wikitext: same text, windows, inputs and scored tokens."""
    from kdq.entropy import sums, token_stats, with_means

    torch = lm.torch
    text = "\n\n".join(texts)
    ids = lm.encode(text)
    wins = plan_windows(len(ids), window, stride)
    if limit:
        wins = wins[:limit]
    items = [(w_i, ids[b:e], e - s, (b, e, s)) for w_i, (b, e, s) in enumerate(wins)]

    def fn(batch):
        k = max(n for _, _, n, _ in batch)
        logits = lm.forward_last([seq[:-1] for _, seq, _, _ in batch], k)
        out = []
        for r, (_, seq, n, _) in enumerate(batch):
            t = torch.tensor(seq[-n:], device=logits.device)
            out.append(sums(token_stats(logits[r, k - n:, :], t, vocab_cut)))
        return out

    res, bs = run_batched(items, fn, bs, on_oom=lm.empty_cache)
    recs = []
    for (w_i, _, n, (b, e, s)), r in zip(items, res):
        rec = {"window": w_i, "begin": b, "end": e, "score_from": s}
        if isinstance(r, ItemError):
            rec.update({"n_tokens": n, "error": r.msg})
        else:
            rec.update({**with_means(r), "error": None})
        recs.append(rec)
    info = {"text_chars": len(text), "text_tokens": len(ids), "window": window, "stride": stride}
    return recs, info, bs


def run_gsm8k(lm, rows, max_len: int, eos_id: int, pad_id: int, bs: int, vocab_cut: int):
    from kdq.distill import collate, tokenize_example
    from kdq.entropy import gsm8k_batch_stats

    exs = [tokenize_example(lm.tok, r["question"], r["answer"], max_len, eos_id) for r in rows]
    items = sorted(enumerate(exs), key=lambda x: -len(x[1]["input_ids"]))

    def fn(batch):
        dev = next(lm.model.parameters()).device
        tens = {k: v.to(dev) for k, v in collate([e for _, e in batch], pad_id).items()}
        return gsm8k_batch_stats(lm.model, tens, vocab_cut)

    res, bs = run_batched(items, fn, bs, on_oom=lm.empty_cache)
    recs = []
    for (i, e), r in zip(items, res):
        rec = {"idx": i, "n_prompt_tokens": e["n_prompt"], "truncated": e["truncated"]}
        if isinstance(r, ItemError):
            rec.update({"n_tokens": 0, "error": r.msg})
        else:
            rec.update({**r, "error": None})
        recs.append(rec)
    recs.sort(key=lambda r: r["idx"])
    return recs, bs


def main() -> int:
    ap = argparse.ArgumentParser(description="Predictive entropy on WikiText-2 and GSM8K test (revision analysis)")
    ap.add_argument("--model", required=True, help="config key: teacher | student_instruct | student_base")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (peft)")
    ap.add_argument("--out", default=None, help="output directory (default results/revision/entropy/<name>)")
    ap.add_argument("--parts", default="all", help="comma-separated: wikitext2,gsm8k or all")
    ap.add_argument("--limit-windows", type=int, default=None, help="rehearsal: first N WikiText-2 windows")
    ap.add_argument("--limit-examples", type=int, default=None, help="rehearsal: first N GSM8K test examples")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    g, tcfg = cfg["general"], cfg["train"]
    parts = list(PARTS) if a.parts == "all" else [p.strip() for p in a.parts.split(",")]
    if [p for p in parts if p not in PARTS]:
        sys.exit(f"[ERROR] unknown part(s) in {parts}; choices: {PARTS}")
    repo = cfg["models"][a.model]
    name = adapter_tag(a.adapter) if a.adapter else a.model
    out_dir = Path(a.out) if a.out else repo_path(cfg["revision"]["out_dir"]) / "entropy" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists() and not a.overwrite:
        print(f"[entropy] SKIP {out_dir} (summary.json exists)")
        return 0

    from eval_general import LM   # same model wrapper, tokenisation and batching as the perplexity run

    set_seed(g["seed"])
    vocab_cut = int(tcfg["kd"]["vocab_cut"])
    t0 = time.perf_counter()
    lm = LM(repo, a.adapter, g["max_length"])
    load_s = time.perf_counter() - t0
    if len(lm.tok) != vocab_cut:
        sys.exit(f"[ERROR] len(tokenizer)={len(lm.tok)} != train.kd.vocab_cut={vocab_cut}")
    print(f"[entropy] {a.model} ({repo}){' + ' + a.adapter if a.adapter else ''} loaded: {load_s:.0f} s", flush=True)

    from kdq.entropy import aggregate

    summary = {"model_key": a.model, "repo_id": repo, "adapter": a.adapter, "chat_template": False,
               "dtype": "bfloat16", "entropy_dtype": "float32", "temperature": 1.0, "vocab_cut": vocab_cut,
               "units": "nats", "load_s": round(load_s, 1),
               "limit_windows": a.limit_windows, "limit_examples": a.limit_examples}
    if "wikitext2" in parts:
        t1 = time.perf_counter()
        w = g["wikitext"]
        ds = load_task_dataset(cfg, "wikitext2")
        recs, info, bs = run_wikitext(lm, list(ds["text"]), w["window"], w["stride"], w.get("batch_size", 4),
                                      a.limit_windows, vocab_cut)
        write_jsonl(recs, out_dir / "wikitext2_entropy.jsonl")
        s = {**info, **aggregate(recs), "final_batch_size": bs, "time_s": round(time.perf_counter() - t1, 1),
             "note": "ppl / nll_mean: full output vocabulary (method of results/general); *_cut: first vocab_cut logits"}
        ref = repo_path(g["out_dir"]) / a.model / "wikitext2.summary.json"
        if not a.adapter and not a.limit_windows and ref.exists():   # untrained models: compare with the earlier run
            s["ppl_results_general"] = json.loads(ref.read_text(encoding="utf-8")).get("ppl")
            if s["ppl"] is not None and s["ppl_results_general"] is not None:
                s["ppl_minus_results_general"] = s["ppl"] - s["ppl_results_general"]
        summary["wikitext2"] = s
        print(f"[entropy] wikitext2: entropy={s['entropy_mean']:.4f} nats ppl={s['ppl']:.4f} "
              f"({s['n_tokens']} tokens, {s['n_records']} windows, errors={s['n_errors']}) | {s['time_s']:.0f} s", flush=True)
    if "gsm8k" in parts:
        t1 = time.perf_counter()
        rows = list(load_gsm8k(cfg)[cfg["eval"]["split"]])
        if a.limit_examples:
            rows = rows[: a.limit_examples]
        eos_id = lm.tok.convert_tokens_to_ids(tcfg["eos_token"])
        bs0 = int(cfg["revision"]["entropy"]["gsm8k_batch_size"])
        recs, bs = run_gsm8k(lm, rows, int(tcfg["max_seq_len"]), eos_id, lm.pad_id, bs0, vocab_cut)
        write_jsonl(recs, out_dir / "gsm8k_entropy.jsonl")
        s = {"split": cfg["eval"]["split"], "eos_token": tcfg["eos_token"], "max_seq_len": int(tcfg["max_seq_len"]),
             "n_truncated": sum(r["truncated"] for r in recs), **aggregate(recs), "final_batch_size": bs,
             "time_s": round(time.perf_counter() - t1, 1),
             "note": "teacher-forced; positions predicting the answer and eos tokens (training CE/KL positions)"}
        summary["gsm8k"] = s
        print(f"[entropy] gsm8k: entropy={s['entropy_mean']:.4f} nats nll={s['nll_cut_mean']:.4f} "
              f"({s['n_tokens']} tokens, {s['n_records']} examples, errors={s['n_errors']}) | {s['time_s']:.0f} s", flush=True)
    summary["meta"] = run_metadata(cfg, script="eval_entropy.py", argv=sys.argv[1:])
    save_json(summary, out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
