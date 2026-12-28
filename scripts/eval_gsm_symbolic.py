"""GSM-Symbolic evaluation (revision analysis, not pre-registered).

Dataset: apple/GSM-Symbolic, config "main", split "test" (5000 questions = 100 templates x 50
instances; fields id = template, instance, question, answer, original_id = GSM8K test index).
Prompt, engine settings (greedy, 512 new tokens, stop sequences/tokens) and scoring are those of
eval_gsm8k.py; the generation code is imported from it. Both flexible rules are stored
(pre-registered flexible and the exploratory flexible_v2). Question texts are not written to the
outputs (the dataset is CC BY-NC-ND 4.0 and carries a canary string).

Outputs: <out>.raw.jsonl + <out>.raw.meta.json (before scoring), <out>.jsonl, <out>.summary.json (last).

Example:
  python scripts/eval_gsm_symbolic.py --model student_instruct --out results/revision/gsm_symbolic/student_instruct
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_gsm8k import fmt_ci, gen_hf, gen_vllm, stop_token_ids  # noqa: E402
from kdq.answer import extract_gold  # noqa: E402
from kdq.config import load_config, repo_path  # noqa: E402
from kdq.data import load_gsm8k, load_split, save_json  # noqa: E402
from kdq.evaluation import write_jsonl, write_scored  # noqa: E402
from kdq.prompts import build_prompt, truncate_at_stop  # noqa: E402
from kdq.utils import adapter_tag, run_metadata, set_seed  # noqa: E402

MODES = ("strict", "flexible", "flexible_v2")


def group_stats(records: list[dict], key: str) -> dict:
    """Accuracy per group (template or instance set) and its spread across groups, per scoring mode."""
    groups: dict = {}
    for r in records:
        groups.setdefault(r[key], []).append(r)
    out: dict = {"n_groups": len(groups)}
    for mode in MODES:
        accs = [sum(bool(r[f"correct_{mode}"]) for r in g) / len(g) for g in groups.values()]
        out[mode] = {"mean": statistics.fmean(accs), "std": statistics.pstdev(accs) if len(accs) > 1 else 0.0,
                     "min": min(accs), "max": max(accs)}
    out["per_group"] = {str(k): {"n": len(g), **{mode: sum(bool(r[f"correct_{mode}"]) for r in g) / len(g)
                                                  for mode in MODES}}
                        for k, g in sorted(groups.items(), key=lambda kv: kv[0])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="GSM-Symbolic evaluation (revision analysis)")
    ap.add_argument("--model", required=True, help="config key: teacher | student_instruct | student_base")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N questions")
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (optional)")
    ap.add_argument("--out", default=None, help="output prefix")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    e, d = cfg["eval"], cfg["revision"]["gsm_symbolic"]
    repo = cfg["models"][a.model]
    if a.out:
        out = Path(a.out)
    else:
        name = a.model + (f"_{adapter_tag(a.adapter)}" if a.adapter else "") + (f"_n{a.limit}" if a.limit else "")
        out = repo_path(cfg["revision"]["out_dir"]) / "gsm_symbolic" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    set_seed(e["seed"])

    from datasets import load_dataset

    rows = list(load_dataset(d["path"], d["name"], split=d["split"]))
    n_total = len(rows)
    if a.limit:
        rows = rows[: a.limit]
    shots = []
    if a.shots:
        k = cfg["split"]["fewshot_k"]
        if a.shots > k:
            sys.exit(f"[ERROR] --shots {a.shots} > fewshot_k {k}")
        train = load_gsm8k(cfg)["train"]
        shots = [train[i] for i in load_split(repo_path(cfg["paths"]["splits_dir"]), f"fewshot_{k}shot")[: a.shots]]
    prompts = [build_prompt(r["question"], shots) for r in rows]
    golds = [extract_gold(r["answer"]) for r in rows]

    stop_ids = stop_token_ids(repo, e["stop_tokens"])
    print(f"[gsm-symbolic] {a.model} ({repo}) | {d['path']}/{d['name']}/{d['split']} n={len(rows)} | "
          f"{a.shots}-shot | {a.engine}{' | adapter=' + a.adapter if a.adapter else ''}", flush=True)
    gen = gen_vllm if a.engine == "vllm" else gen_hf
    gens, load_s, gen_s = gen(repo, prompts, cfg, a.adapter, stop_ids)

    raw = [{"idx": i, "template_id": r["id"], "instance": r["instance"], "original_id": r["original_id"],
            "gold": gold, "generation": truncate_at_stop(g["text"], e["stop_sequences"]),
            "n_gen_tokens": g["n_gen_tokens"], "finish_reason": g["finish_reason"]}
           for i, (r, g, gold) in enumerate(zip(rows, gens, golds))]
    total_tok = sum(r["n_gen_tokens"] for r in raw)
    base = {
        "dataset": {"path": d["path"], "name": d["name"], "split": d["split"], "n_total": n_total},
        "model_key": a.model, "repo_id": repo, "engine": a.engine, "shots": a.shots,
        "limit": a.limit, "adapter": a.adapter,
        "load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
        "tokens_per_s": round(total_tok / gen_s, 1) if gen_s > 0 else None,
        "decoding": {"greedy": True, "max_new_tokens": e["max_new_tokens"],
                     "stop_sequences": e["stop_sequences"], "stop_token_ids": stop_ids,
                     "repetition_penalty": 1.0, "chat_template": False},
        "example_prompt_format": build_prompt("{question}", shots[:0]),
        "records": out.name + ".jsonl",
        "raw_records": out.name + ".raw.jsonl",
        "meta": run_metadata(cfg, script="eval_gsm_symbolic.py", argv=sys.argv[1:],
                             cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")),
    }
    write_jsonl(raw, out.with_name(out.name + ".raw.jsonl"))
    save_json(base, out.with_name(out.name + ".raw.meta.json"))
    print(f"[gsm-symbolic] raw generations written: {out.name}.raw.jsonl", flush=True)

    # Group statistics need the scored records: score once to compute them, then write with the summary.
    from kdq.evaluation import score_records

    recs = score_records(raw, flex_v2=True)
    base["by_template"] = group_stats(recs, "template_id")
    base["by_instance_set"] = group_stats(recs, "instance")
    s = write_scored(out, raw, base, flex_v2=True)
    print(f"[gsm-symbolic] flexible {s['accuracy_flexible']:.4f} {fmt_ci(s['ci95_flexible'])} | "
          f"flexible_v2 {s['accuracy_flexible_v2']:.4f} {fmt_ci(s['ci95_flexible_v2'])} | "
          f"strict {s['accuracy_strict']:.4f} | n={s['n']} | "
          f"instance sets: mean {s['by_instance_set']['flexible']['mean']:.4f} "
          f"std {s['by_instance_set']['flexible']['std']:.4f} | {gen_s:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
