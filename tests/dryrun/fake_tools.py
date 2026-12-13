"""Fake GPU tools for the dry run of night_revision.sh: same command lines and output files as the real
scripts, tiny synthetic content. Scoring, summaries and group statistics use the real code."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kdq.evaluation import score_records, write_jsonl, write_scored  # noqa: E402

FLAGS = {"--chat-template", "--flex-v2", "--resume", "--overwrite"}


def parse(argv):
    opts, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a in FLAGS:
            opts[a] = True
            i += 1
        elif a.startswith("--"):
            opts[a] = argv[i + 1]
            i += 2
        else:
            i += 1
    return opts


def dump(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def fake_raw(n, chat):
    raw = []
    for i in range(n):
        gold = str(10 + i)
        said = gold if i % 4 else str(999)                      # every fourth answer is wrong
        gen = (rf" Thus \boxed{{{said}}} Question: A school has 77 pupils" if chat else f" The answer is {said}.")
        raw.append({"idx": i, "gold": gold, "generation": gen, "n_gen_tokens": 12, "finish_reason": "stop"})
    return raw


def train(o):
    out, res = Path(o["--out"]), Path(o["--results-dir"])
    steps = int(o.get("--max-steps", 898))
    spe = 5 if "--limit-train" in o else 449
    summary = {"steps_done": steps, "total_steps": steps, "steps_per_epoch": spe, "epochs": 2, "completed": True,
               "lr": float(o.get("--lr", 1e-4)), "seed": int(o["--seed"]), "final": {"loss": 1.0, "ce": 1.0, "kl": None, "feat": None},
               "wall_time_s": 1.0, "any_nonfinite": False, "data_order_sha256": "fake"}
    for d in (out / "adapter", out / "checkpoints" / f"step{spe}" / "adapter", out / "checkpoints" / f"step{2 * spe}" / "adapter"):
        dump({"peft_type": "LORA", "fake": True}, d / "adapter_config.json")
        (d / "adapter_model.safetensors").write_bytes(b"fake-weights")
    for d in (out, res):
        dump(summary, d / "summary.json")
        dump({"run_name": o["--cfg"] + "_seed" + o["--seed"] + o.get("--name-suffix", "")}, d / "run_meta.json")
        (d / "train_log.jsonl").write_text('{"step": 1, "loss": 1.0}\n', encoding="utf-8")
    (res / "stray_weights.pt").write_bytes(b"must never be committed")     # the push must leave this out
    print(f"[fake train] {out}")


def gsm8k(o, symbolic=False):
    out = Path(o["--out"])
    n = int(o.get("--limit", 30))
    raw = fake_raw(n, bool(o.get("--chat-template")))
    base = {"model_key": o["--model"], "split": o.get("--split", "test"), "shots": int(o.get("--shots", 0)),
            "adapter": o.get("--adapter"), "limit": o.get("--limit"),
            "decoding": {"chat_template": bool(o.get("--chat-template"))}, "example_prompt": "fake"}
    if symbolic:
        import eval_gsm_symbolic as sym

        for r in raw:
            r.update({"template_id": r["idx"] // 5, "instance": r["idx"] % 5, "original_id": 100 + r["idx"] // 5})
        recs = score_records(raw, flex_v2=True)
        base["by_template"] = sym.group_stats(recs, "template_id")
        base["by_instance_set"] = sym.group_stats(recs, "instance")
    write_jsonl(raw, out.with_name(out.name + ".raw.jsonl"))
    s = write_scored(out, raw, base, flex_v2=symbolic or bool(o.get("--flex-v2")))
    print(f"[fake eval] {out} flexible {s['accuracy_flexible']:.3f}")


def general(o):
    out = Path(o["--out"])
    for task, body in (("mmlu", {"acc": 0.7, "acc_norm": 0.7}), ("hellaswag", {"acc": 0.6, "acc_norm": 0.8}),
                       ("arc_c", {"acc": 0.5, "acc_norm": 0.55}), ("wikitext2", {"ppl": 6.5, "n_tokens": 1000})):
        dump({"task": task, "adapter": o.get("--adapter"), **body}, out / f"{task}.summary.json")
    print(f"[fake general] {out}")


def entropy(o):
    out = Path(o["--out"])
    dump({"model_key": o["--model"], "adapter": o.get("--adapter"),
          "wikitext2": {"entropy_mean": 1.9, "nll_mean": 1.87, "ppl": 6.5, "ppl_cut": 6.5, "n_tokens": 1000, "n_records": 5},
          "gsm8k": {"entropy_mean": 0.4, "nll_cut_mean": 0.5, "nll_mean": 0.5, "n_tokens": 900, "n_records": 20}},
         out / "summary.json")
    print(f"[fake entropy] {out}")


def main():
    script, o = Path(sys.argv[1]).name, parse(sys.argv[2:])
    {"train.py": train, "eval_gsm8k.py": gsm8k, "eval_gsm_symbolic.py": lambda x: gsm8k(x, True),
     "eval_general.py": general, "eval_entropy.py": entropy}[script](o)


if __name__ == "__main__":
    main()
