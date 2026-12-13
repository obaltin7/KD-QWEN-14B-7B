"""Re-scores the existing 0-shot GSM8K outputs with the revision rule flexible_v2 (no GPU, read-only).

Reads results/day1/eval/*_0shot_*.jsonl and results/train/**/gsm8k_*_0shot.jsonl (never modified) and
writes one report, results/revision/rescore_v2.json: per file, the stored pre-registered flexible
accuracy next to the flexible_v2 accuracy, and the questions whose prediction changes.
(scripts/rescore.py is the earlier, pre-registered re-scoring step and is unrelated to this script.)

Example:
  python scripts/rescore_v2.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kdq.answer import extract_flexible_v2, is_correct  # noqa: E402
from kdq.data import save_json  # noqa: E402
from kdq.stats import wilson_ci  # noqa: E402

PATTERNS = ("results/day1/eval/*_0shot_*.jsonl", "results/train/**/gsm8k_*_0shot.jsonl")


def rescore_file(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    n = len(recs)
    k_old = sum(bool(r.get("correct_flexible")) for r in recs)
    k_new, changed = 0, []
    for r in recs:
        try:
            pred = extract_flexible_v2(r["generation"])[0]
        except Exception:  # noqa: BLE001
            pred = None
        ok = is_correct(pred, r["gold"])
        k_new += ok
        if pred != r.get("pred_flexible"):
            changed.append({"idx": r["idx"], "gold": r["gold"], "pred_flexible": r.get("pred_flexible"),
                            "pred_flexible_v2": pred, "correct_flexible": bool(r.get("correct_flexible")),
                            "correct_flexible_v2": ok})
    return {
        "file": p.relative_to(ROOT).as_posix(), "n": n,
        "n_correct_flexible": k_old, "accuracy_flexible": k_old / n if n else None,
        "ci95_flexible": list(wilson_ci(k_old, n)),
        "n_correct_flexible_v2": k_new, "accuracy_flexible_v2": k_new / n if n else None,
        "ci95_flexible_v2": list(wilson_ci(k_new, n)),
        "accuracy_diff_points": 100 * (k_new - k_old) / n if n else None,
        "n_pred_changed": len(changed),
        "n_wrong_to_correct": sum(c["correct_flexible_v2"] and not c["correct_flexible"] for c in changed),
        "n_correct_to_wrong": sum(c["correct_flexible"] and not c["correct_flexible_v2"] for c in changed),
        "changed": changed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/revision/rescore_v2.json")
    a = ap.parse_args()
    files = sorted({p for pat in PATTERNS for p in ROOT.glob(pat) if not p.name.endswith(".raw.jsonl")})
    reports = [rescore_file(p) for p in files]
    for r in reports:
        print(f"{r['file']:64s} n={r['n']:5d} flexible={r['accuracy_flexible']:.4f} -> "
              f"flexible_v2={r['accuracy_flexible_v2']:.4f} ({r['accuracy_diff_points']:+.2f} points; "
              f"changed {r['n_pred_changed']}, +{r['n_wrong_to_correct']} / -{r['n_correct_to_wrong']})")
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    save_json({"rule": "extract_flexible_v2 (exploratory, not pre-registered)", "sources": list(PATTERNS),
               "note": "source files are read only; accuracy_flexible is the stored pre-registered value",
               "files": reports}, out)
    print(f"[rescore_v2] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
