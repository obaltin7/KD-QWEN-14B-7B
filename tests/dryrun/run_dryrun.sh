#!/usr/bin/env bash
# End-to-end dry run of scripts/night_revision.sh on a local machine: fake GPU tools, a fake RunPod API
# and a local bare git repository as the remote. Nothing outside the work directory is touched; the
# working tree is copied into a throw-away clone first.
#   bash tests/dryrun/run_dryrun.sh [scenario ...]      scenarios: happy gate_rehearsal gate_preflight deadline watchdog crash
# DRYRUN_DIR=<dir> chooses the work directory (default: a new temporary directory).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE="${DRYRUN_DIR:-$(mktemp -d)}"
REAL_PY="${REAL_PY:-$(command -v python)}"
[ "$#" -gt 0 ] || set -- happy gate_rehearsal gate_preflight deadline watchdog crash
N_PASS=0; N_FAIL=0
KEY=dryrun-key; PAT=dryrun-pat

check() {   # check <description> <command...>
  local d=$1; shift
  if "$@" >/dev/null 2>&1; then echo "  PASS  $d"; N_PASS=$((N_PASS + 1)); else echo "  FAIL  $d"; N_FAIL=$((N_FAIL + 1)); fi
}
not() { ! "$@"; }
pgrep_like() { ps -ef 2>/dev/null | grep -v grep | grep -q "$1"; }
remote() { git --git-dir="$S/remote.git" "$@"; }
remote_has() { remote ls-tree -r --name-only results-revision 2>/dev/null | grep -qE "$1"; }
log_has() { grep -qE "$1" "$S/night.out" "$C/results/revision/night_revision.log" "$S/ws/revision_watchdog.out" 2>/dev/null; }
stops() { grep -c "podStop REAL-ID stopped" "$S/runpod.log" 2>/dev/null || true; }

setup() {
  S="$BASE/$1"; C="$S/ws/KD-QWEN-14B-7B"
  mkdir -p "$S/ws/venv/bin"; : > "$S/ws/venv/bin/activate"
  git init -q --bare "$S/remote.git"
  git clone -q "$REPO" "$C"
  (cd "$REPO" && git ls-files -co --exclude-standard -z -- . ':(exclude)Claude outputs' ':(exclude)results' \
     | xargs -0 cp --parents -t "$C")
  (cd "$C" && git add -A && git -c user.name=dryrun -c user.email=dryrun@example.invalid commit -q -m "dry-run snapshot of the working tree" \
     && git remote set-url origin "$S/remote.git" && git push -q origin HEAD:refs/heads/main)
  CODE="$(git -C "$C" rev-parse HEAD)"
  "$REAL_PY" "$REPO/tests/dryrun/fake_runpod_server.py" "$S/port" "$S/runpod.log" "$KEY" &
  SERVER_PID=$!
  for _ in $(seq 50); do [ -s "$S/port" ] && break; sleep 0.2; done
  PORT="$(cat "$S/port")"
  ENVV=(WORKSPACE="$S/ws" VENV="$S/ws/venv" HF_HOME="$S/ws/hf" PY="$C/tests/dryrun/fake_py.sh" REAL_PY="$REAL_PY"
        GH_PAT="$PAT" POD_STOP_KEY="$KEY" RUNPOD_POD_ID=dryrun-pod-1
        KDQ_RUNPOD_GRAPHQL_URL="http://127.0.0.1:$PORT/graphql" KDQ_RUNPOD_REST_V1_URL="http://127.0.0.1:$PORT/v1"
        KDQ_RUNPOD_REST_V2_URL="http://127.0.0.1:$PORT/v2" KDQ_STOP_RETRY_S=0
        PREFLIGHT_SKIP=gpu,venv,hf MIN_FREE_GB=1 MIN_STEP_S=1 PUSH_RETRY_S=1 WATCHDOG_POLL_S=2
        STOP_BACKSTOP_WAIT_S=3 WATCHDOG_CRASH_WAIT_S=3 KILL_GRACE_S=2 MAX_HOURS=1 CLOSE_MARGIN_S=60)
}

run_night() {   # run_night <extra env...>: foreground; then waits for the watchdog to exit
  (cd "$C" && exec env "${ENVV[@]}" "$@" bash scripts/night_revision.sh) > "$S/night.out" 2>&1
  NIGHT_RC=$?
  wait_watchdog
}
wait_watchdog() {
  local wpid; wpid="$(grep -oE 'Bekçi başlatıldı \(pid [0-9]+' "$S/night.out" | grep -oE '[0-9]+$' | head -n 1)"
  for _ in $(seq 150); do kill -0 "$wpid" 2>/dev/null || break; sleep 1; done
  kill "$SERVER_PID" 2>/dev/null
}
common_checks() {
  check "anahtar ve belirteç hiçbir log/çıktıda yok" not grep -rqE "$KEY|$PAT" "$S/night.out" "$S/ws/revision_watchdog.out" "$S/runpod.log" "$C/results/revision" "$C/results/revision_rehearsal" "$C/.git/config"
  check "uzak dalda ağırlık dosyası yok (.pt/.safetensors)" not remote_has '\.(pt|safetensors|bin|pth|ckpt)$'
  check "main dalına sonuç push edilmedi" test "$(remote rev-parse refs/heads/main)" = "$CODE"
  check "uzak results-revision = yerel HEAD" test "$(remote rev-parse refs/heads/results-revision 2>/dev/null)" = "$(git -C "$C" rev-parse HEAD)"
  check "özgün sonuç dosyaları değişmedi" git -C "$C" diff --quiet "$CODE" HEAD -- results/day1 results/train results/general results/analysis
}

for scn in "$@"; do
  echo "=== senaryo: $scn ($BASE/$scn) ==="
  setup "$scn"
  case "$scn" in
    happy)
      run_night
      check "gece betiği 0 ile çıktı" test "$NIGHT_RC" = 0
      check "preflight, prova ve etiket kapıları GEÇTİ" test "$(grep -c '"GEÇTİ"' "$C/results/revision/gates.json")" = 3
      check "etiket rev-v1.0 uzakta kod commit'ini gösteriyor" test "$(remote rev-parse 'refs/tags/rev-v1.0^{commit}' 2>/dev/null)" = "$CODE"
      check "ana koşu başladı ve A, B, C aşamaları bitti" log_has 'Ana koşu başladı'
      for ph in A B C; do check "ana koşuda Aşama $ph bitti" grep -q "Aşama $ph bitti" "$C/results/revision/run_revision.log"; done
      check "Aşama D atlandı (RUN_S3=0)" grep -q "Aşama D atlandı" "$C/results/revision/run_revision.log"
      check "ana koşuda hata veren adım yok" not grep -q '"status": "hata' "$C/results/revision/steps.jsonl"
      check "rapor uzak dalda (md + json)" remote_has '^results/revision/revision_report\.(md|json)$'
      check "prova çıktıları uzak dalda" remote_has '^results/revision_rehearsal/revision_report\.md$'
      check "birinci dönem kontrol noktası değerlendirmesi var" remote_has 'S2_seed42_rev/gsm8k_test_0shot_epoch1\.summary\.json$'
      check "lr 5e-5 ve S1h koşuları var" remote_has 'train/(S1_seed1234_lr5e-5_rev|S1h_seed42_rev)/gsm8k_test_4shot\.summary\.json$'
      check "karşılaştırma ve yeniden puanlama çıktıları var" remote_has 'compare/S0_original_vs_rep1\.json$'
      check "loglar uzak dalda" remote_has '^results/revision/(night_revision|run_revision)\.log$'
      check "her aşama sonunda commit var (A, B, C)" test "$(git -C "$C" log --oneline "$CODE..HEAD" | grep -c 'revision: phase [ABC] results')" = 3
      check "pod durdurma isteği gerçek kimlikle gönderildi" test "$(stops)" -ge 1
      check "provada yalnızca sahte kimlik kullanıldı (ilk gerçek durdurma kapanıştan sonra)" log_has 'Kapanış bitti; pod durdurulacak'
      common_checks ;;
    gate_rehearsal)
      run_night FAKE_FAIL_PATTERN='eval_entropy.*revision_rehearsal/entropy/teacher'
      check "prova kapısı KALDI" log_has 'KAPI prova: KALDI'
      check "ana koşu başlamadı" log_has 'Ana koşu BAŞLAMADI \(prova kapısı\)'
      check "ana koşu adımı hiç çalışmadı" not test -e "$C/results/revision/steps.jsonl"
      check "'Ana koşu başladı' satırı yok" not log_has 'Ana koşu başladı'
      check "etiket atılmadı" not remote rev-parse refs/tags/rev-v1.0
      check "hata veren adımdan sonra prova sürdü (sonraki adımlar çalıştı)" grep -q 'DONE   A5 gsm-symbolic teacher' "$C/results/revision_rehearsal/run_revision.log"
      check "kapı nedeni raporda" grep -q 'prova | KALDI' "$C/results/revision/revision_report.md"
      check "loglar ve rapor push edildi" remote_has '^results/revision/(gates\.json|revision_report\.md|night_revision\.log)$'
      check "pod durdurma isteği gönderildi" test "$(stops)" -ge 1
      common_checks ;;
    gate_preflight)
      run_night MIN_FREE_GB=99999999
      check "preflight kapısı KALDI" log_has 'KAPI preflight: KALDI'
      check "prova ve ana koşu başlamadı" not log_has 'Prova başladı|Ana koşu başladı'
      check "kapı nedeni raporda" grep -q 'preflight | KALDI' "$C/results/revision/revision_report.md"
      check "loglar push edildi" remote_has '^results/revision/(gates\.json|preflight\.json|night_revision\.log)$'
      check "pod durdurma isteği gönderildi" test "$(stops)" -ge 1
      common_checks ;;
    deadline)
      # The main run's own limit (MAX_HOURS minus the closing margin) is reached while a step hangs:
      # the step is stopped, the remaining steps are skipped, and the normal closing still happens.
      run_night CLOSE_MARGIN_S=$((3600 - ${DEADLINE_AFTER_S:-170})) FAKE_HANG_PATTERN='--out results/revision/eval/student_instruct_0shot_rep1'
      check "prova geçti, ana koşu başladı" log_has 'Ana koşu başladı'
      check "takılan adım süre dolunca durduruldu" grep -q 'TIMEOUT A3 gsm8k test 0-shot S0 repeat 1 (MAX_HOURS doldu' "$C/results/revision/run_revision.log"
      check "kalan adımlar 'süre doldu' ile atlandı" grep -q 'atlandı (süre doldu)' "$C/results/revision/steps.jsonl"
      check "o ana kadarki sonuçlar raporda" remote_has '^results/revision/eval/student_instruct_0shot_val\.summary\.json$'
      check "kapanışı ana betik yaptı (bekçi değil)" log_has 'Kapanış: push ve doğrulama GEÇTİ'
      check "bekçi devreye girmedi" not log_has 'Bekçi devreye girdi'
      check "rapor push edildi" remote_has '^results/revision/revision_report\.md$'
      check "pod durdurma isteği gönderildi" test "$(stops)" -ge 1
      common_checks ;;
    watchdog)
      # 0.02 h = 72 s; a training step hangs and the main script would wait far beyond the limit.
      run_night MAX_HOURS=0.02 CLOSE_MARGIN_S=-100000 FAKE_HANG_PATTERN='train.py --cfg S1 --seed 42'
      check "bekçi süre dolunca devreye girdi" log_has 'Bekçi devreye girdi: MAX_HOURS=0.02 doldu'
      check "takılan iş durduruldu" not pgrep_like 'sleep 100000'
      check "ana betik kendi kapanışını yapmadı (bekçi devraldı)" not log_has 'Kapanış başladı'
      check "bekçi sonuçları push etti" remote_has '^results/revision/(gates\.json|revision_report\.md)$'
      check "o ana kadarki prova çıktıları uzak dalda" remote_has '^results/revision_rehearsal/eval/'
      check "bekçi kaydı kapılarda" grep -q 'bekçi' "$C/results/revision/gates.json"
      check "pod durdurma isteği gönderildi" test "$(stops)" -ge 1
      common_checks ;;
    crash)
      (cd "$C" && exec env "${ENVV[@]}" FAKE_SLEEP=1 bash scripts/night_revision.sh) > "$S/night.out" 2>&1 &
      NIGHT_PID=$!
      for _ in $(seq 60); do grep -q 'START  A3' "$C/results/revision_rehearsal/run_revision.log" 2>/dev/null && break; sleep 1; done
      kill -KILL "$NIGHT_PID" 2>/dev/null; wait "$NIGHT_PID" 2>/dev/null
      wait_watchdog
      check "bekçi çöken ana betiği fark etti" log_has 'Bekçi devreye girdi: ana betik kapanışı tamamlamadan sonlandı'
      check "bekçi sonuçları push etti" remote_has '^results/revision/(gates\.json|revision_report\.md)$'
      check "pod durdurma isteği gönderildi" test "$(stops)" -ge 1
      common_checks ;;
    *) echo "bilinmeyen senaryo: $scn"; N_FAIL=$((N_FAIL + 1)) ;;
  esac
  echo "  RunPod API çağrıları: $(sort "$S/runpod.log" | uniq -c | tr '\n' ';')"
done
echo "=== kuru deneme: $N_PASS geçti, $N_FAIL kaldı (çalışma klasörü: $BASE) ==="
[ "$N_FAIL" = 0 ]
