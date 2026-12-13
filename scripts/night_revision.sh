#!/usr/bin/env bash
# ONE COMMAND for the revision night (after setup_pod.sh); nothing else has to be typed afterwards:
#   cd /workspace/KD-QWEN-14B-7B && nohup bash scripts/night_revision.sh > /workspace/revision_night.log 2>&1 &
#
# Order: (1) watchdog (separate background process, started first)  (2) preflight  (3) rehearsal
# (4) GATE: preflight or rehearsal failed -> the main run does NOT start; logs are pushed, the reason is
# written to revision_report.md and the pod is stopped  (5) tag rev-v1.0 on the code commit, push, verify
# (6) main run A -> B -> C (-> D if RUN_S3=1), commit + push after every phase  (7) closing: report ->
# commit -> push (3 attempts) -> verification -> stop_pod.py.
# Environment: MAX_HOURS (13; whole night, watchdog limit), RUN_S3 (0), NO_STOP (0), SKIP_REHEARSAL (0).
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
# shellcheck disable=SC1091
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
PY="${PY:-python}"
export PY
MAX_HOURS="${MAX_HOURS:-13}"
export MAX_HOURS
OUT=results/revision
LOG=$OUT/night_revision.log
GATES=$OUT/gates.json
PUSH_PATHS="results/revision results/revision_rehearsal"
export PUSH_PATHS
mkdir -p "$OUT"
# shellcheck disable=SC1091
source scripts/revision_lib.sh
mkdir -p "$STATE_DIR"
load_pod_env

# ---------------------------------------------------------------------------------------------------
# Watchdog mode: night_revision.sh --watchdog <main pid> <deadline epoch>
# ---------------------------------------------------------------------------------------------------
if [ "${1:-}" = "--watchdog" ]; then
  IS_WATCHDOG=1
  MAIN_PID=$2; DEADLINE=$3; reason=""
  log "Bekçi başladı (ana süreç $MAIN_PID, son an: epoch $DEADLINE, $(( (DEADLINE - $(now_s)) / 60 )) dk sonra)"
  while :; do
    sleep "${WATCHDOG_POLL_S:-20}"
    if [ -e "$STATE_DIR/closing_done" ]; then
      # The main script finished its closing. Backstop: if the pod is somehow still running, stop it again.
      if [ "${NO_STOP:-0}" = "1" ]; then log "Bekçi: ana betik kapanışı tamamladı; çıkılıyor"; exit 0; fi
      for _ in 1 2 3 4 5; do
        sleep "${STOP_BACKSTOP_WAIT_S:-180}"
        log "Bekçi: pod hâlâ çalışıyor; durdurma yineleniyor"
        stop_pod && exit 0
      done
      exit 1
    fi
    if [ "$(now_s)" -ge "$DEADLINE" ]; then reason="MAX_HOURS=$MAX_HOURS doldu"; break; fi
    if ! kill -0 "$MAIN_PID" 2>/dev/null; then
      sleep "${WATCHDOG_CRASH_WAIT_S:-30}"
      [ -e "$STATE_DIR/closing_done" ] && continue
      reason="ana betik kapanışı tamamlamadan sonlandı"; break
    fi
  done
  log "Bekçi devreye girdi: $reason"
  touch "$STATE_DIR/watchdog_took_over"
  kill -0 "$MAIN_PID" 2>/dev/null && kill_tree "$MAIN_PID"
  CHILD_PID="$(cat "$STATE_DIR/child_pid" 2>/dev/null || true)"     # run_revision.sh may outlive a killed parent
  [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null && kill_tree "$CHILD_PID"
  gpu_cleanup
  git_setup
  add_gate "$GATES" "bekçi" "KALDI" "$reason; çalışan iş durduruldu, o ana kadarki sonuçlar push edildi"
  "$PY" scripts/revision_report.py --out-dir "$OUT" 2>&1 | stamp
  git_push_results "revision: watchdog closing ($reason)" || log "Bekçi: push doğrulanamadı"
  log "Bekçi: kapanış bitti"
  git_push_results "revision: watchdog log" >/dev/null 2>&1
  stop_pod
  exit $?
fi

# ---------------------------------------------------------------------------------------------------
# Main mode
# ---------------------------------------------------------------------------------------------------
rm -f "$STATE_DIR/closing_done" "$STATE_DIR/watchdog_took_over" "$STATE_DIR/child_pid"
# run_child <env assignments...> -- runs run_revision.sh in the background and waits, so that the
# watchdog knows its pid even if this script dies.
run_child() {
  env "$@" bash scripts/run_revision.sh &
  local pid=$!
  echo "$pid" > "$STATE_DIR/child_pid"
  wait "$pid"
}
T0=$(now_s)
DEADLINE="$(awk -v t="$T0" -v h="$MAX_HOURS" 'BEGIN { printf "%d", t + h * 3600 }')"
CLOSE_MARGIN_S="${CLOSE_MARGIN_S:-1200}"     # the main run stops this long before the watchdog limit
log "=== night_revision başladı (git $(git rev-parse --short HEAD 2>/dev/null || echo '?'), MAX_HOURS=$MAX_HOURS, RUN_S3=${RUN_S3:-0}, NO_STOP=${NO_STOP:-0}) ==="

# (1) Watchdog first, detached from this process
if command -v setsid >/dev/null 2>&1; then
  setsid nohup bash scripts/night_revision.sh --watchdog $$ "$DEADLINE" >> "${WATCHDOG_OUT:-$WORKSPACE/revision_watchdog.out}" 2>&1 < /dev/null &
else
  nohup bash scripts/night_revision.sh --watchdog $$ "$DEADLINE" >> "${WATCHDOG_OUT:-$WORKSPACE/revision_watchdog.out}" 2>&1 < /dev/null &
fi
WATCHDOG_PID=$!
disown "$WATCHDOG_PID" 2>/dev/null || true
log "Bekçi başlatıldı (pid $WATCHDOG_PID)"

CLOSED=0
closing() {
  [ "$CLOSED" = 1 ] && return 0
  CLOSED=1
  if takeover_active; then return 0; fi
  log "Kapanış başladı"
  "$PY" scripts/revision_report.py --out-dir "$OUT" 2>&1 | stamp
  local push_ok=1
  git_push_results "revision: night closing (report, logs)" || push_ok=0
  if [ "$push_ok" = 1 ]; then log "Kapanış: push ve doğrulama GEÇTİ"; else log "Kapanış: push doğrulaması KALDI (sonuçlar pod diskinde: $REPO_DIR/$OUT)"; fi
  log "Kapanış bitti; pod durdurulacak"
  git_push_results "revision: night closing log" >/dev/null 2>&1
  touch "$STATE_DIR/closing_done"
  stop_pod || log "HATA: stop_pod başarısız; bekçi yeniden deneyecek"
}
trap closing EXIT
trap 'exit 143' TERM INT

gate() {   # gate <name> <rc> <reason if failed>
  if [ "$2" = 0 ]; then log "KAPI $1: GEÇTİ"; add_gate "$GATES" "$1" "GEÇTİ" "-"; return 0; fi
  log "KAPI $1: KALDI — $3"; add_gate "$GATES" "$1" "KALDI" "$3"; return 1
}
rm -f "$GATES"
git_setup

# (2) Preflight
bash scripts/run_revision.sh --preflight-only; rc=$?
if ! gate "preflight" "$rc" "preflight denetimlerinden en az biri kaldı (ayrıntı: results/revision/preflight.json ve run_revision.log)"; then
  log "Ana koşu BAŞLAMADI (preflight kapısı)"; exit 1
fi

# (3) Rehearsal: every phase at tiny sizes, into its own folders (emptied first so that every step
#     really runs); the pod is not stopped
if [ "${SKIP_REHEARSAL:-0}" = "1" ]; then
  log "Prova atlandı (SKIP_REHEARSAL=1)"; add_gate "$GATES" "prova" "ATLANDI" "SKIP_REHEARSAL=1"
else
  log "Prova başladı"
  REH_RUNS="${RUNS_REHEARSAL:-$WORKSPACE/runs_rehearsal}"
  case "$REH_RUNS" in *rehearsal*) rm -rf -- "$REH_RUNS" ;; esac
  rm -rf -- results/revision_rehearsal
  REH_DEADLINE=$(( $(now_s) + ${REHEARSAL_MAX_MIN:-120} * 60 ))
  [ "$REH_DEADLINE" -gt $((DEADLINE - CLOSE_MARGIN_S)) ] && REH_DEADLINE=$((DEADLINE - CLOSE_MARGIN_S))
  run_child REHEARSAL=1 REVISION_CHILD=1 NO_STOP=1 RUNS_REHEARSAL="$REH_RUNS" DEADLINE_EPOCH="$REH_DEADLINE"; rc=$?
  reason="prova adımlarından en az biri hata verdi ya da tamamlanamadı (results/revision_rehearsal/revision_report.md)"
  if [ "$rc" = 0 ]; then
    log "Prova: pod durdurma yolu sahte kimlikle sınanıyor (pod durdurulmaz)"
    "$PY" scripts/stop_pod.py --selftest 2>&1 | stamp; rc=${PIPESTATUS[0]}
    reason="pod durdurma isteği sahte kimlikle sınanırken kaldı"
  fi
  log "Prova bitti"
  if ! gate "prova" "$rc" "$reason"; then log "Ana koşu BAŞLAMADI (prova kapısı)"; exit 1; fi
fi

# (5) Tag the commit that holds the revision plan; the main run starts only if the tag is verified remotely
git_tag_and_push; rc=$?
if ! gate "etiket $REV_TAG" "$rc" "etiket uzak depoda doğrulanamadı"; then log "Ana koşu BAŞLAMADI (etiket kapısı)"; exit 1; fi
git_push_results "revision: gates passed (preflight, rehearsal, tag)" || true

# (6) Main run
log "Ana koşu başladı"
run_child REVISION_CHILD=1 DEADLINE_EPOCH=$((DEADLINE - CLOSE_MARGIN_S)); rc=$?
log "Ana koşu bitti (çıkış kodu $rc; 0 = tüm adımlar tamam, 3 = hata veren / yapılamayan adım var)"

# (7) Closing runs in the EXIT trap
exit 0
