"""Agreement between two eval_gsm8k.py outputs, paired on idx (no GPU; revision analysis).

Reports, per scoring mode (strict, flexible and flexible_v2 if both files carry it): agreement of
the correct/incorrect decisions, agreement of the extracted predictions, and the accuracy difference
(a − b, points); plus the share of character-identical generations.

Example:
  python scripts/compare_eval_runs.py results/day1/eval/student_instruct_0shot_vllm.jsonl \
      results/revision/eval/student_instruct_0shot_rep1.jsonl --out results/revision/compare/S0_orig_vs_rep1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kdq.data import save_json  # noqa: E402
from kdq.evaluation import compare_runs  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare two eval_gsm8k JSONL outputs")
    ap.add_argument("a", help="first <prefix>.jsonl")
    ap.add_argument("b", help="second <prefix>.jsonl")
    ap.add_argument("--out", default=None, help="write the report to this JSON file")
    a = ap.parse_args()

    rep = {"a": Path(a.a).as_posix(), "b": Path(a.b).as_posix(), **compare_runs(read_jsonl(Path(a.a)), read_jsonl(Path(a.b)))}
    if not rep["n_paired"]:
        print(f"[compare] no common idx between {a.a} and {a.b}", file=sys.stderr)
        return 1
    print(f"[compare] a={a.a}\n[compare] b={a.b}\n[compare] paired n={rep['n_paired']} (a {rep['n_a']}, b {rep['n_b']})")
    for mode in ("strict", "flexible", "flexible_v2"):
        if mode in rep:
            m = rep[mode]
            print(f"[compare] {mode:11s} correct agreement {m['correct_agreement']:.4f} | pred agreement "
                  f"{m['pred_agreement']:.4f} | accuracy a {m['accuracy_a']:.4f} b {m['accuracy_b']:.4f} "
                  f"diff {m['accuracy_diff_points']:+.2f} points")
    print(f"[compare] identical generations {rep['text_exact_match']:.4f} ({rep['n_text_differs']} differ)")
    if a.out:
        save_json(rep, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
