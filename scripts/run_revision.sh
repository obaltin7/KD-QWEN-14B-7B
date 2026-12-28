#!/usr/bin/env bash
# REVISION RUN (not pre-registered, exploratory; docs/decisions.md "Exploratory control and robustness analyses").
# Phases: A (S0 / T controls) -> B (S1, S2 replications) -> C (S1h, S1 lr 5e-5) -> D (S3, only if RUN_S3=1)
# -> report. Every step is skipped if its output exists; a failing step is logged and the run CONTINUES.
# Outputs: results/revision/ (rehearsal: results/revision_rehearsal/); adapters stay in $WORKSPACE/runs.
#
#   REHEARSAL=1 bash scripts/run_revision.sh           tiny end-to-end run
#   bash scripts/run_revision.sh                       full run
# Environment: RUN_S3 (0), REHEARSAL (0), STEP_MAX_S (time limit of a single step in seconds).
# The unattended-run wrapper of the original run (cloud-instance shutdown, pushing of results) is not
# included on this branch (it is preserved under the tag rev-v1.0); the experiment commands below are unchanged.
set -uo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONIOENCODING=utf-8
WORKSPACE="${WORKSPACE:-/workspace}"
export WORKSPACE
export HF_HOME="${HF_HOME:-$WORKSPACE/hf_cache}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR" || exit 1
VENV="${VENV:-$WORKSPACE/venv}"
export VENV
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
else
  echo "[ERROR] venv not found: $VENV (run scripts/setup_pod.sh first)" >&2; exit 1
fi
PY="${PY:-python}"
REHEARSAL="${REHEARSAL:-0}"
RUN_S3="${RUN_S3:-0}"

if [ "$REHEARSAL" = "1" ]; then
  OUT=results/revision_rehearsal
  RUNS="${RUNS_REHEARSAL:-$WORKSPACE/runs_rehearsal}"
  STEP_MAX_S="${STEP_MAX_S:-1200}"
  EVAL_LIMIT=(--limit 20); SYM_LIMIT=(--limit 20); GEN_LIMIT=(--limit 20)
  ENT_LIMIT=(--limit-windows 5 --limit-examples 20)
  TRAIN_EXTRA=(--max-steps 10 --limit-train 80)      # 80 examples / 16 = 5 steps per epoch, 2 epochs = 10 steps
else
  OUT=results/revision
  RUNS="${RUNS:-$WORKSPACE/runs}"
  STEP_MAX_S="${STEP_MAX_S:-5400}"                   # longest normal step: S3 training, about 32 min
  EVAL_LIMIT=(); SYM_LIMIT=(); GEN_LIMIT=(); ENT_LIMIT=(); TRAIN_EXTRA=()
fi
LOG=$OUT/run_revision.log
STEPS=$OUT/steps.jsonl
mkdir -p "$OUT" "$RUNS"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
FAILS=0
ORIG_S0=results/day1/eval/student_instruct_0shot_vllm.jsonl

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

record() {   # record <phase> <step> <status> <seconds> <rc>
  printf '{"run_id": "%s", "phase": "%s", "step": "%s", "status": "%s", "seconds": %s, "rc": %s, "utc": "%s"}\n' \
    "$RUN_ID" "$1" "$2" "$3" "$4" "$5" "$(ts)" >> "$STEPS"
}

# step <phase> <name> <marker> <command...>
step() {
  local phase=$1 name=$2 marker=$3; shift 3
  if [ -n "$marker" ] && [ -e "$marker" ]; then
    log "SKIP   $name ($marker exists)"; record "$phase" "$name" "skipped (output exists)" 0 0; return 0
  fi
  log "START  $name"; local t0=$SECONDS rc
  timeout -k 60 "$STEP_MAX_S" "$@" 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
  local dt=$((SECONDS - t0))
  if [ "$rc" = 0 ]; then log "DONE   $name ($dt s)"; record "$phase" "$name" "done" "$dt" 0
  elif [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    log "TIMEOUT $name (step limit $STEP_MAX_S s; step stopped after $dt s)"
    record "$phase" "$name" "failed (step time limit)" "$dt" "$rc"; FAILS=$((FAILS + 1))
  else
    log "ERROR  $name (exit $rc, $dt s) - continuing with the next step"
    record "$phase" "$name" "failed" "$dt" "$rc"; FAILS=$((FAILS + 1))
  fi
  return 0
}
skip_missing() { log "SKIP   $2 ($3)"; record "$1" "$2" "skipped ($3)" 0 0; FAILS=$((FAILS + 1)); }

phase_begin() { log "Phase $1 started"; }
phase_end() { log "Phase $1 finished"; }

gsm() {      # gsm <phase> <name> <out-prefix> <eval_gsm8k args...>
  local phase=$1 name=$2 out=$3; shift 3
  step "$phase" "$name" "$out.summary.json" \
    "$PY" scripts/eval_gsm8k.py --engine vllm --flex-v2 --out "$out" "${EVAL_LIMIT[@]}" "$@"
}
compare() {  # compare <phase> <name> <a.jsonl> <b.jsonl> <out.json>
  if [ ! -f "$3" ] || [ ! -f "$4" ]; then skip_missing "$1" "$2" "input missing"; return 0; fi
  step "$1" "$2" "$5" "$PY" scripts/compare_eval_runs.py "$3" "$4" --out "$5"
}

# train_and_eval <phase> <cfg> <seed> <lr|""> <full: 1 = also epoch-1 checkpoint, entropy, GSM-Symbolic>
train_and_eval() {
  local phase=$1 cfg=$2 seed=$3 lr=$4 full=$5
  local name="${cfg}_seed${seed}${lr:+_lr$lr}_rev"
  local run="$RUNS/$name" res="$OUT/train/$name" lr_args=()
  [ -n "$lr" ] && lr_args=(--lr "$lr")
  step "$phase" "train $name" "$run/summary.json" \
    "$PY" scripts/train.py --cfg "$cfg" --seed "$seed" "${lr_args[@]}" --name-suffix _rev \
      --out "$run" --results-dir "$res" "${TRAIN_EXTRA[@]}"
  if [ ! -f "$run/adapter/adapter_config.json" ] || [ ! -f "$run/summary.json" ]; then
    skip_missing "$phase" "evaluations $name" "adapter missing"; return 0
  fi
  local shots
  for shots in 0 4; do
    gsm "$phase" "gsm8k test ${shots}-shot $name" "$res/gsm8k_test_${shots}shot" \
      --model student_instruct --split test --shots "$shots" --adapter "$run/adapter"
  done
  if [ "$full" = 1 ]; then
    local spe ck
    spe="$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["steps_per_epoch"])' "$run/summary.json" 2>/dev/null)"
    ck="$run/checkpoints/step${spe}/adapter"
    if [ -n "$spe" ] && [ -f "$ck/adapter_config.json" ]; then
      gsm "$phase" "gsm8k test 0-shot epoch-1 checkpoint (step $spe) $name" "$res/gsm8k_test_0shot_epoch1" \
        --model student_instruct --split test --shots 0 --adapter "$ck"
    else
      skip_missing "$phase" "gsm8k test 0-shot epoch-1 checkpoint $name" "checkpoint missing: $ck"
    fi
    step "$phase" "entropy $name" "$OUT/entropy/$name/summary.json" \
      "$PY" scripts/eval_entropy.py --model student_instruct --adapter "$run/adapter" --out "$OUT/entropy/$name" "${ENT_LIMIT[@]}"
    step "$phase" "gsm-symbolic $name" "$OUT/gsm_symbolic/$name.summary.json" \
      "$PY" scripts/eval_gsm_symbolic.py --model student_instruct --adapter "$run/adapter" \
        --out "$OUT/gsm_symbolic/$name" "${SYM_LIMIT[@]}"
  fi
  step "$phase" "general benchmarks $name" "$OUT/general/student_instruct_$name/wikitext2.summary.json" \
    "$PY" scripts/eval_general.py --model student_instruct --tasks all --adapter "$run/adapter" \
      --out "$OUT/general/student_instruct_$name" "${GEN_LIMIT[@]}"
}

log "=== run_revision started (REHEARSAL=$REHEARSAL, RUN_S3=$RUN_S3) ==="

# ---- Phase A: controls on the untrained student (S0) and the teacher (T) -------------------------
phase_begin A
step A "rescore existing 0-shot outputs with flexible_v2" "$OUT/rescore_v2.json" \
  "$PY" scripts/rescore_v2.py --out "$OUT/rescore_v2.json"
# A1: S0 on the validation split, 0-shot
gsm A "A1 gsm8k val 0-shot S0" "$OUT/eval/student_instruct_0shot_val" --model student_instruct --split val --shots 0
# A2: chat-template prompt, test 0-shot
for m in student_instruct teacher; do
  gsm A "A2 gsm8k test 0-shot chat template $m" "$OUT/eval/${m}_0shot_chat" --model "$m" --split test --shots 0 --chat-template
done
# A3: repeated evaluation of S0 (run-to-run variation of the engine)
for r in 1 2; do
  gsm A "A3 gsm8k test 0-shot S0 repeat $r" "$OUT/eval/student_instruct_0shot_rep$r" --model student_instruct --split test --shots 0
done
compare A "A3 compare original vs repeat 1" "$ORIG_S0" "$OUT/eval/student_instruct_0shot_rep1.jsonl" "$OUT/compare/S0_original_vs_rep1.json"
compare A "A3 compare original vs repeat 2" "$ORIG_S0" "$OUT/eval/student_instruct_0shot_rep2.jsonl" "$OUT/compare/S0_original_vs_rep2.json"
compare A "A3 compare repeat 1 vs repeat 2" "$OUT/eval/student_instruct_0shot_rep1.jsonl" "$OUT/eval/student_instruct_0shot_rep2.jsonl" "$OUT/compare/S0_rep1_vs_rep2.json"
# A4: entropy, A5: GSM-Symbolic
for m in student_instruct teacher; do
  step A "A4 entropy $m" "$OUT/entropy/$m/summary.json" \
    "$PY" scripts/eval_entropy.py --model "$m" --out "$OUT/entropy/$m" "${ENT_LIMIT[@]}"
done
for m in student_instruct teacher; do
  step A "A5 gsm-symbolic $m" "$OUT/gsm_symbolic/$m.summary.json" \
    "$PY" scripts/eval_gsm_symbolic.py --model "$m" --out "$OUT/gsm_symbolic/$m" "${SYM_LIMIT[@]}"
done
phase_end A

# ---- Phase B: S1 and S2 replications with the frozen settings -------------------------------------
phase_begin B
for seed in 42 1234; do
  for c in S1 S2; do
    train_and_eval B "$c" "$seed" "" 1
    if [ "$c" = S2 ] && [ "$seed" = 42 ] && [ -f "$RUNS/S2_seed42_rev/adapter/adapter_config.json" ]; then
      res="$OUT/train/S2_seed42_rev"
      gsm B "gsm8k test 0-shot repeat S2_seed42_rev" "$res/gsm8k_test_0shot_rep1" \
        --model student_instruct --split test --shots 0 --adapter "$RUNS/S2_seed42_rev/adapter"
      compare B "compare S2_seed42_rev run vs repeat" "$res/gsm8k_test_0shot.jsonl" "$res/gsm8k_test_0shot_rep1.jsonl" \
        "$OUT/compare/S2_seed42_rev_run_vs_rep1.json"
    fi
  done
done
phase_end B

# ---- Phase C: 0.5·CE control (S1h) and S1 at lr 5e-5 ---------------------------------------------
phase_begin C
for seed in 42 1234; do
  train_and_eval C S1h "$seed" "" 0
  train_and_eval C S1 "$seed" "5e-5" 0
done
phase_end C

# ---- Phase D: S3 (optional) ------------------------------------------------------------------------
if [ "$RUN_S3" = "1" ]; then
  phase_begin D
  for seed in 42 1234; do train_and_eval D S3 "$seed" "" 1; done
  phase_end D
else
  log "Phase D skipped (RUN_S3=$RUN_S3)"
fi

log "Writing the report"
"$PY" scripts/revision_report.py --out-dir "$OUT" 2>&1 | tee -a "$LOG"
log "=== run_revision finished (failed / skipped steps: $FAILS) ==="
[ "$FAILS" = 0 ] || exit 3
exit 0
