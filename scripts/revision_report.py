"""Collects the outputs of the revision run into revision_report.md / revision_report.json (no GPU).

Descriptive only: step status and durations, accuracies with Wilson intervals (strict, pre-registered
flexible, exploratory flexible_v2), entropies, agreement rates, and the differences between the new
S1/S2(/S3) runs and the original ones. No statistical test is performed here.

Example:
  python scripts/revision_report.py --out-dir results/revision
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SKIP_DONE = "skipped (output exists)"


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def read_steps(p: Path) -> list[dict]:
    """Latest informative record per step (a later 'output exists' skip does not hide an earlier result)."""
    best: dict = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            key = (r["phase"], r["step"])
            if key not in best or r["status"] != SKIP_DONE:
                best[key] = r
    return list(best.values())


def acc_entry(p: Path) -> dict | None:
    s = load(p)
    if not s or "accuracy_flexible" not in s:
        return None
    e = {"name": p.name.removesuffix(".summary.json"), "file": rel(p), "n": s.get("n"),
         "split": s.get("split"), "shots": s.get("shots"), "adapter": s.get("adapter"),
         "chat_template": (s.get("decoding") or {}).get("chat_template"),
         "format_error_rate": s.get("format_error_rate"), "truncated_rate": s.get("truncated_rate"),
         "mean_gen_tokens": s.get("mean_gen_tokens")}
    for mode in ("strict", "flexible", "flexible_v2"):
        e[f"accuracy_{mode}"] = s.get(f"accuracy_{mode}")
        e[f"ci95_{mode}"] = s.get(f"ci95_{mode}")
    if "by_instance_set" in s:
        e["instance_sets"] = {m: {k: s["by_instance_set"][m][k] for k in ("mean", "std", "min", "max")}
                              for m in ("flexible", "flexible_v2")}
        e["n_templates"] = s["by_template"]["n_groups"]
    return e


def general_entry(d: Path) -> dict:
    out = {"name": d.name, "dir": rel(d)}
    for task, key in (("mmlu", "acc"), ("hellaswag", "acc_norm"), ("arc_c", "acc_norm"), ("wikitext2", "ppl")):
        s = load(d / f"{task}.summary.json")
        out[task] = s.get(key) if s else None
    return out


def pts(a, b):
    return None if a is None or b is None else 100 * (a - b)


def build(out_dir: Path) -> dict:
    rep: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "out_dir": rel(out_dir), "rehearsal": out_dir.name.endswith("rehearsal"),
                 "note": "Exploratory revision analyses (not pre-registered). Numbers only; no statistical tests."}
    steps = read_steps(out_dir / "steps.jsonl")
    rep["steps"] = steps
    phases: dict = {}
    for r in steps:
        ph = phases.setdefault(r["phase"], {"n_steps": 0, "seconds": 0, "done": 0, "skipped": 0, "failed": 0})
        ph["n_steps"] += 1
        ph["seconds"] += r.get("seconds") or 0
        ph["done" if r["status"] == "done" else "skipped" if r["status"] == SKIP_DONE else "failed"] += 1
    for ph in phases.values():
        ph["status"] = "failed" if ph["failed"] else ("done" if ph["done"] or ph["skipped"] else "skipped")
    rep["phases"] = phases

    rep["gsm8k"] = [e for p in sorted((out_dir / "eval").glob("*.summary.json")) if (e := acc_entry(p))]
    rep["gsm8k_trained"] = []
    for p in sorted((out_dir / "train").glob("*/gsm8k_*.summary.json")):
        if (e := acc_entry(p)):
            e["run"] = p.parent.name
            rep["gsm8k_trained"].append(e)
    rep["gsm_symbolic"] = [e for p in sorted((out_dir / "gsm_symbolic").glob("*.summary.json")) if (e := acc_entry(p))]

    rep["entropy"] = []
    for p in sorted((out_dir / "entropy").glob("*/summary.json")):
        s = load(p) or {}
        w, g = s.get("wikitext2") or {}, s.get("gsm8k") or {}
        rep["entropy"].append({
            "name": p.parent.name, "file": rel(p),
            "wikitext2_entropy_mean": w.get("entropy_mean"), "wikitext2_nll_mean": w.get("nll_mean"),
            "wikitext2_ppl": w.get("ppl"), "wikitext2_ppl_cut": w.get("ppl_cut"),
            "wikitext2_ppl_results_general": w.get("ppl_results_general"), "wikitext2_n_tokens": w.get("n_tokens"),
            "gsm8k_entropy_mean": g.get("entropy_mean"), "gsm8k_nll_mean": g.get("nll_cut_mean"),
            "gsm8k_nll_full_mean": g.get("nll_mean"), "gsm8k_n_tokens": g.get("n_tokens"), "gsm8k_n_examples": g.get("n_records")})

    rep["general"] = [general_entry(d) for d in sorted((out_dir / "general").glob("*")) if d.is_dir()]
    rep["compare"] = [{"name": p.stem, **(load(p) or {})} for p in sorted((out_dir / "compare").glob("*.json"))]

    rep["training"] = []
    for p in sorted((out_dir / "train").glob("*/summary.json")):
        s = load(p) or {}
        rep["training"].append({"run": p.parent.name, "steps_done": s.get("steps_done"), "total_steps": s.get("total_steps"),
                                "steps_per_epoch": s.get("steps_per_epoch"), "completed": s.get("completed"),
                                "lr": s.get("lr"), "final": s.get("final"), "wall_time_s": s.get("wall_time_s"),
                                "any_nonfinite": s.get("any_nonfinite"), "data_order_sha256": s.get("data_order_sha256")})

    # New runs with the frozen settings vs. the original runs (same configuration and seed).
    rep["replication"] = []
    for e in rep["gsm8k_trained"]:
        run = e["run"]
        if not run.endswith("_rev") or "_lr" in run or run.startswith("S1h") or e["name"] not in ("gsm8k_test_0shot", "gsm8k_test_4shot"):
            continue
        orig = load(ROOT / "results/train" / run.removesuffix("_rev") / f"{e['name']}.summary.json")
        if not orig:
            continue
        rep["replication"].append({
            "run": run, "original": run.removesuffix("_rev"), "eval": e["name"], "n_new": e["n"], "n_original": orig.get("n"),
            **{f"{m}_{k}": v for m in ("strict", "flexible") for k, v in (
                ("new", e[f"accuracy_{m}"]), ("original", orig.get(f"accuracy_{m}")),
                ("diff_points", pts(e[f"accuracy_{m}"], orig.get(f"accuracy_{m}"))))}})
    rep["replication_general"] = []
    for g in rep["general"]:
        base = g["name"].removesuffix("_rev")
        od = ROOT / "results/general" / base
        if g["name"].endswith("_rev") and od.is_dir():
            o = general_entry(od)
            rep["replication_general"].append({"run": g["name"], "original": base, **{
                f"{t}_{k}": v for t in ("mmlu", "hellaswag", "arc_c", "wikitext2") for k, v in (
                    ("new", g[t]), ("original", o[t]),
                    ("diff", None if g[t] is None or o[t] is None else g[t] - o[t]))}})

    rs = load(out_dir / "rescore_v2.json")
    rep["rescore_v2"] = [{k: v for k, v in f.items() if k != "changed"} for f in rs["files"]] if rs else []
    return rep


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def f4(x):
    return "–" if x is None else f"{x:.4f}"


def pct(x, ci=None):
    if x is None:
        return "–"
    return f"{100 * x:.2f}" + (f" [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]" if ci else "")


def table(header: list[str], rows: list[list]) -> list[str]:
    if not rows:
        return ["_(no output)_", ""]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def acc_rows(entries, first):
    return [[first(e), e["n"], pct(e["accuracy_strict"], e["ci95_strict"]), pct(e["accuracy_flexible"], e["ci95_flexible"]),
             pct(e["accuracy_flexible_v2"], e["ci95_flexible_v2"]), f4(e["format_error_rate"]), f4(e["truncated_rate"])]
            for e in entries]


ACC_HEAD = ["n", "strict % [95% Wilson]", "flexible (pre-registered) %", "flexible_v2 (exploratory) %", "format error", "truncated at 512"]


def to_markdown(rep: dict) -> str:
    L = [f"# Revision run report{' (REHEARSAL)' if rep['rehearsal'] else ''}", "",
         f"Generated: {rep['generated_utc']} · directory `{rep['out_dir']}`", "",
         "These analyses are not pre-registered (exploratory). The report gives numbers only; it contains no statistical tests.", ""]
    if rep["rehearsal"]:
        L += ["**Rehearsal:** run at a very small size (20 questions, 10 training steps); the numbers are not results.", ""]
    L += ["## Phases", ""]
    L += table(["phase", "steps", "done", "skipped (output exists)", "failed / not run", "time (min)"],
               [[k, v["n_steps"], v["done"], v["skipped"], v["failed"], f"{v['seconds'] / 60:.1f}"] for k, v in sorted(rep["phases"].items())])
    L += ["### Steps", ""]
    L += table(["phase", "step", "status", "time (s)", "UTC"],
               [[s["phase"], s["step"], s["status"], s.get("seconds"), s.get("utc")] for s in rep["steps"]])
    L += ["## GSM8K — S0 and T controls (A1–A3)", ""]
    L += table(["output", "split", "chat template"] + ACC_HEAD,
               [[r[0], e["split"], "yes" if e["chat_template"] else "no"] + r[1:]
                for e, r in zip(rep["gsm8k"], acc_rows(rep["gsm8k"], lambda e: e["name"]))])
    L += ["## GSM8K — trained models (B, C, D)", ""]
    L += table(["run", "evaluation"] + ACC_HEAD,
               [[e["run"]] + r for e, r in zip(rep["gsm8k_trained"], acc_rows(rep["gsm8k_trained"], lambda e: e["name"]))])
    L += ["## New runs vs. original runs (same configuration and seed)", ""]
    L += table(["new run", "evaluation", "strict new %", "strict original %", "difference (points)",
                "flexible new %", "flexible original %", "difference (points)"],
               [[r["run"], r["eval"], pct(r["strict_new"]), pct(r["strict_original"]),
                 "–" if r["strict_diff_points"] is None else f"{r['strict_diff_points']:+.2f}",
                 pct(r["flexible_new"]), pct(r["flexible_original"]),
                 "–" if r["flexible_diff_points"] is None else f"{r['flexible_diff_points']:+.2f}"] for r in rep["replication"]])
    L += table(["new run (general benchmarks)", "MMLU new / original", "HellaSwag new / original", "ARC-C new / original", "WikiText-2 PPL new / original"],
               [[r["run"]] + [f"{f4(r[t + '_new'])} / {f4(r[t + '_original'])}" for t in ("mmlu", "hellaswag", "arc_c", "wikitext2")]
                for r in rep["replication_general"]])
    L += ["## Agreement of repeated evaluations", ""]
    rows = []
    for c in rep["compare"]:
        for mode in ("strict", "flexible", "flexible_v2"):
            if mode in c:
                m = c[mode]
                rows.append([c["name"], mode, c.get("n_paired"), f4(m["correct_agreement"]), f4(m["pred_agreement"]),
                             f4(c.get("text_exact_match")), f"{m['accuracy_diff_points']:+.2f}"])
    L += table(["comparison (a − b)", "rule", "n", "correct/wrong agreement", "prediction agreement", "identical text", "accuracy difference (points)"], rows)
    L += ["## Entropy (nats, τ = 1, V′ = 151,665, fp32)", ""]
    L += table(["model", "WikiText-2 entropy", "WikiText-2 NLL", "WikiText-2 PPL", "PPL (results/general)", "GSM8K entropy", "GSM8K NLL", "GSM8K tokens"],
               [[e["name"], f4(e["wikitext2_entropy_mean"]), f4(e["wikitext2_nll_mean"]), f4(e["wikitext2_ppl"]),
                 f4(e["wikitext2_ppl_results_general"]), f4(e["gsm8k_entropy_mean"]), f4(e["gsm8k_nll_mean"]), e["gsm8k_n_tokens"]]
                for e in rep["entropy"]])
    L += ["## GSM-Symbolic (apple/GSM-Symbolic, main)", ""]
    L += table(["model"] + ACC_HEAD + ["instance sets: mean ± SD (flexible)", "(flexible_v2)"],
               [r + [f"{100 * e['instance_sets']['flexible']['mean']:.2f} ± {100 * e['instance_sets']['flexible']['std']:.2f}",
                     f"{100 * e['instance_sets']['flexible_v2']['mean']:.2f} ± {100 * e['instance_sets']['flexible_v2']['std']:.2f}"]
                for e, r in zip(rep["gsm_symbolic"], acc_rows(rep["gsm_symbolic"], lambda e: e["name"])) if "instance_sets" in e])
    L += ["## General benchmarks", ""]
    L += table(["model", "MMLU acc", "HellaSwag acc_norm", "ARC-C acc_norm", "WikiText-2 PPL"],
               [[g["name"], f4(g["mmlu"]), f4(g["hellaswag"]), f4(g["arc_c"]), f4(g["wikitext2"])] for g in rep["general"]])
    L += ["## Training summary", ""]
    L += table(["run", "steps", "completed", "lr", "final loss", "final CE", "time (min)"],
               [[t["run"], f"{t['steps_done']}/{t['total_steps']}", t["completed"], t["lr"], f4((t["final"] or {}).get("loss")),
                 f4((t["final"] or {}).get("ce")), "–" if t["wall_time_s"] is None else f"{t['wall_time_s'] / 60:.1f}"] for t in rep["training"]])
    L += ["## Earlier 0-shot outputs re-scored with flexible_v2", ""]
    L += table(["file", "n", "flexible %", "flexible_v2 %", "difference (points)", "changed predictions", "wrong→correct", "correct→wrong"],
               [[r["file"], r["n"], pct(r["accuracy_flexible"]), pct(r["accuracy_flexible_v2"]), f"{r['accuracy_diff_points']:+.2f}",
                 r["n_pred_changed"], r["n_wrong_to_correct"], r["n_correct_to_wrong"]] for r in rep["rescore_v2"]])
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Revision run report")
    ap.add_argument("--out-dir", default="results/revision")
    a = ap.parse_args()
    out_dir = Path(a.out_dir) if Path(a.out_dir).is_absolute() else ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = build(out_dir)
    (out_dir / "revision_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "revision_report.md").write_text(to_markdown(rep) + "\n", encoding="utf-8", newline="\n")
    print(f"[report] {rel(out_dir / 'revision_report.md')}: {len(rep['steps'])} steps, "
          f"{sum(s['status'].startswith('failed') for s in rep['steps'])} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
