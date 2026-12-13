#!/usr/bin/env bash
# REVISION RUN (not pre-registered, exploratory; docs/decisions.md "Revizyon analizleri").
# Phases: A (S0 / T controls) -> B (S1, S2 replications) -> C (S1h, S1 lr 5e-5) -> D (S3, only if RUN_S3=1)
# -> report. Every step is skipped if its output exists; a failing step is logged and the run CONTINUES.
# Everything is written under results/revision/ (rehearsal: results/revision_rehearsal/); adapters stay in
# $WORKSPACE/runs. Results are committed and pushed to the "results-revision" branch after every phase.
#
#   bash scripts/run_revision.sh --preflight-only      checks only
#   REHEARSAL=1 bash scripts/run_revision.sh           tiny end-to-end run (never stops the pod)
#   bash scripts/run_revision.sh                       full run; stops the pod at the end unless NO_STOP=1
# Environment: MAX_HOURS (13), RUN_S3 (0), NO_STOP (0), REHEARSAL (0). Normally started by night_revision.sh.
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
CHILD="${REVISION_CHILD:-0}"          # 1 when started by night_revision.sh (which owns preflight and pod stop)
MAX_HOURS="${MAX_HOURS:-13}"
export MAX_HOURS
PREFLIGHT_ONLY=0
[ "${1:-}" = "--preflight-only" ] && PREFLIGHT_ONLY=1

if [ "$REHEARSAL" = "1" ] && [ "$PREFLIGHT_ONLY" = "0" ]; then
  OUT=results/revision_rehearsal
  RUNS="${RUNS_REHEARSAL:-$WORKSPACE/runs_rehearsal}"
  EVAL_LIMIT=(--limit 20); SYM_LIMIT=(--limit 20); GEN_LIMIT=(--limit 20)
  ENT_LIMIT=(--limit-windows 5 --limit-examples 20)
  TRAIN_EXTRA=(--max-steps 10 --limit-train 80)      # 80 examples / 16 = 5 steps per epoch, 2 epochs = 10 steps
else
  OUT=results/revision
  RUNS="${RUNS:-$WORKSPACE/runs}"
  EVAL_LIMIT=(); SYM_LIMIT=(); GEN_LIMIT=(); ENT_LIMIT=(); TRAIN_EXTRA=()
fi
MSG_TAG=""; [ "$OUT" = results/revision_rehearsal ] && MSG_TAG=" (rehearsal)"
LOG=$OUT/run_revision.log
STEPS=$OUT/steps.jsonl
PUSH_PATHS="${PUSH_PATHS:-$OUT}"
mkdir -p "$OUT" "$RUNS"
# shellcheck disable=SC1091
source scripts/revision_lib.sh
load_pod_env
if [ -z "${DEADLINE_EPOCH:-}" ]; then
  DEADLINE_EPOCH="$(awk -v t="$(now_s)" -v h="$MAX_HOURS" 'BEGIN { printf "%d", t + h * 3600 }')"
fi
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
FAILS=0
# A single step may never take the whole night (longest normal step: S3 training, about 32 min).
if [ "$OUT" = results/revision_rehearsal ]; then STEP_MAX_S="${STEP_MAX_S:-1200}"; else STEP_MAX_S="${STEP_MAX_S:-5400}"; fi
[ "$CHILD" = "1" ] || rm -f "$STATE_DIR/watchdog_took_over"      # stale flag of an earlier night
ORIG_S0=results/day1/eval/student_instruct_0shot_vllm.jsonl

record() {   # record <phase> <step> <status> <seconds> <rc>
  printf '{"run_id": "%s", "phase": "%s", "step": "%s", "status": "%s", "seconds": %s, "rc": %s, "utc": "%s"}\n' \
    "$RUN_ID" "$1" "$2" "$3" "$4" "$5" "$(ts)" >> "$STEPS"
}

# step <phase> <name> <marker> <command...>
step() {
  local phase=$1 name=$2 marker=$3; shift 3
  if takeover_active; then return 0; fi
  if [ -n "$marker" ] && [ -e "$marker" ]; then
    log "SKIP   $name ($marker var)"; record "$phase" "$name" "atlandı (çıktı var)" 0 0; return 0
  fi
  local rem; rem=$(remaining_s)
  if [ "$rem" -le "${MIN_STEP_S:-120}" ]; then
    log "SKIP   $name (süre doldu, MAX_HOURS=$MAX_HOURS)"; record "$phase" "$name" "atlandı (süre doldu)" 0 0
    FAILS=$((FAILS + 1)); return 0
  fi
  local limit=$rem why="MAX_HOURS doldu"
  if [ "$limit" -gt "$STEP_MAX_S" ]; then limit=$STEP_MAX_S; why="adım süre sınırı $STEP_MAX_S s"; fi
  log "START  $name"; local t0=$SECONDS rc
  timeout -k 60 "$limit" "$@" 2>&1 | stamp; rc=${PIPESTATUS[0]}
  local dt=$((SECONDS - t0))
  if [ "$rc" = 0 ]; then log "DONE   $name ($dt s)"; record "$phase" "$name" "bitti" "$dt" 0
  elif [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    log "TIMEOUT $name ($why; adım durduruldu, $dt s)"; record "$phase" "$name" "hata ($why; durduruldu)" "$dt" "$rc"
    FAILS=$((FAILS + 1)); gpu_cleanup
  else
    log "ERROR  $name (exit $rc, $dt s) — sıradaki adıma geçiliyor"; record "$phase" "$name" "hata" "$dt" "$rc"
    FAILS=$((FAILS + 1)); gpu_cleanup
  fi
  return 0
}
skip_missing() { log "SKIP   $2 ($3)"; record "$1" "$2" "atlandı ($3)" 0 0; FAILS=$((FAILS + 1)); }

phase_begin() { log "Aşama $1 başladı"; }
phase_end() {
  log "Aşama $1 bitti"
  git_push_results "revision$MSG_TAG: phase $1 results" || FAILS=$((FAILS + 1))
}

gsm() {      # gsm <phase> <name> <out-prefix> <eval_gsm8k args...>
  local phase=$1 name=$2 out=$3; shift 3
  step "$phase" "$name" "$out.summary.json" \
    "$PY" scripts/eval_gsm8k.py --engine vllm --flex-v2 --out "$out" "${EVAL_LIMIT[@]}" "$@"
}
compare() {  # compare <phase> <name> <a.jsonl> <b.jsonl> <out.json>
  if [ ! -f "$3" ] || [ ! -f "$4" ]; then skip_missing "$1" "$2" "girdi yok"; return 0; fi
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
    skip_missing "$phase" "evaluations $name" "bağdaştırıcı yok"; return 0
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
      skip_missing "$phase" "gsm8k test 0-shot epoch-1 checkpoint $name" "kontrol noktası yok: $ck"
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

preflight() {
  local rc=0
  log "Preflight başladı"
  "$PY" scripts/preflight.py --json results/revision/preflight.json 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || rc=1
  git_setup
  git_push_check || rc=1
  git_tag_check || rc=1
  if [ "$rc" = 0 ]; then log "Preflight bitti: GEÇTİ"; else log "Preflight bitti: KALDI (koşu başlatılmaz)"; fi
  return "$rc"
}

FINALIZED=0
finalize() {
  [ "$FINALIZED" = 1 ] && return 0
  FINALIZED=1
  if takeover_active; then return 0; fi
  log "Rapor yazılıyor"
  "$PY" scripts/revision_report.py --out-dir "$OUT" 2>&1 | stamp
  git_push_results "revision$MSG_TAG: report and final results" || FAILS=$((FAILS + 1))
  log "=== run_revision bitti (başarısız/atlanan adım: $FAILS) ==="
  if [ "$CHILD" != "1" ] && [ "$REHEARSAL" != "1" ]; then stop_pod; fi
}

# -----------------------------------------------------------------------------------------------
if [ "$PREFLIGHT_ONLY" = 1 ]; then preflight; exit $?; fi

log "=== run_revision başladı (git $(git rev-parse --short HEAD 2>/dev/null || echo '?'), REHEARSAL=$REHEARSAL, RUN_S3=$RUN_S3, MAX_HOURS=$MAX_HOURS, kalan $(remaining_s) s) ==="
if [ "$CHILD" != "1" ]; then
  if ! preflight; then exit 1; fi
else
  git_setup
fi
trap finalize EXIT
trap 'exit 143' TERM INT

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
  log "Aşama D atlandı (RUN_S3=$RUN_S3)"
fi

finalize
[ "$FAILS" = 0 ] || exit 3
exit 0
