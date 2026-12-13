#!/usr/bin/env bash
# Shared helpers of the revision run (sourced by run_revision.sh and night_revision.sh).
# Expects: REPO_DIR (cwd), LOG (log file), PY, WORKSPACE. Secrets (GH_PAT, POD_STOP_KEY) are only ever
# read from the environment; nothing here prints them, writes them to disk or puts them on a command line.

RESULTS_BRANCH="${RESULTS_BRANCH:-results-revision}"
REV_TAG="${REV_TAG:-rev-v1.0}"
STATE_DIR="${REVISION_STATE_DIR:-$WORKSPACE/revision_state}"
export REVISION_STATE_DIR="$STATE_DIR"
MAX_COMMIT_FILE_MB="${MAX_COMMIT_FILE_MB:-45}"
GIT_NAME_DEFAULT="obaltin7"
GIT_EMAIL_DEFAULT="altin18806@gmail.com"

ts() { TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T' -1; }
log() { mkdir -p "$(dirname "$LOG")"; echo "[$(ts)] $*" | tee -a "$LOG"; }
# Prefixes every line of stdin with a UTC timestamp and appends it to the log.
stamp() { while IFS= read -r line || [ -n "$line" ]; do echo "[$(ts)] $line"; done | tee -a "$LOG"; }

now_s() { date +%s; }
remaining_s() { echo $(( ${DEADLINE_EPOCH:-9999999999} - $(now_s) )); }

# RunPod exposes the pod's environment variables to PID 1 but not necessarily to SSH / nohup shells.
load_pod_env() {
  local v val
  for v in RUNPOD_POD_ID POD_STOP_KEY GH_PAT HF_TOKEN; do
    if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
      val="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n "s/^$v=//p" | head -n 1)"
      if [ -n "$val" ]; then export "$v=$val"; fi
    fi
  done
}

takeover_active() { [ -e "$STATE_DIR/watchdog_took_over" ] && [ "${IS_WATCHDOG:-0}" != "1" ]; }

# --- process helpers ---------------------------------------------------------------------------
children_of() {
  if command -v pgrep >/dev/null 2>&1; then pgrep -P "$1" 2>/dev/null || true
  else ps 2>/dev/null | awk -v p="$1" 'NR > 1 && $2 == p { print $1 }'; fi   # msys ps: PID PPID ...
}
# The caller's own pid ($$) and its subtree are left out: the watchdog is itself a child of the main script.
tree_pids() { local c; [ "$1" = "$$" ] && return 0; for c in $(children_of "$1"); do tree_pids "$c"; done; echo "$1"; }
kill_tree() {   # kill_tree <pid>: TERM to the whole tree (children first), KILL after a grace period
  local pids; pids="$(tree_pids "$1")"
  # shellcheck disable=SC2086
  kill -TERM $pids 2>/dev/null || true
  sleep "${KILL_GRACE_S:-15}"
  # shellcheck disable=SC2086
  kill -KILL $pids 2>/dev/null || true
}
gpu_cleanup() {   # after a failed / timed-out GPU step: no process may keep GPU memory
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local pids; pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
  if [ -n "$pids" ]; then
    log "GPU temizliği: kalan süreçler sonlandırılıyor ($(echo $pids | tr '\n' ' '))"
    # shellcheck disable=SC2086
    kill -KILL $pids 2>/dev/null || true
    sleep 5
  fi
}

# --- git ------------------------------------------------------------------------------------------
git_setup() {
  [ -n "$(git config user.name || true)" ] || git config --local user.name "$GIT_NAME_DEFAULT"
  [ -n "$(git config user.email || true)" ] || git config --local user.email "$GIT_EMAIL_DEFAULT"
  # Credentials come from the GH_PAT environment variable at the moment git asks; the config stores
  # only this helper text, never the token. The empty first entry disables any other helper.
  git config --local --replace-all credential.helper ""
  git config --local --add credential.helper '!f() { test "$1" = get && echo "username=x-access-token" && echo "password=${GH_PAT}"; }; f'
  export GIT_TERMINAL_PROMPT=0
}

remote_sha() { git ls-remote origin "$1" 2>/dev/null | awk 'NR == 1 { print $1 }'; }

# Push access is checked for real: a temporary branch is created on the remote and deleted again.
git_push_check() {
  local tmp="preflight-tmp-$(date -u +%Y%m%dT%H%M%SZ)-$$"
  if ! git push -q origin "HEAD:refs/heads/$tmp" 2>&1 | stamp; then :; fi
  if [ "$(remote_sha "refs/heads/$tmp")" != "$(git rev-parse HEAD)" ]; then
    log "preflight git_push: KALDI — geçici dal uzak depoya yazılamadı (GH_PAT yazma yetkisi?)"; return 1
  fi
  git push -q origin ":refs/heads/$tmp" 2>&1 | stamp
  if [ -n "$(remote_sha "refs/heads/$tmp")" ]; then
    log "preflight git_push: UYARI — geçici dal silinemedi: $tmp (elle silin)"
  fi
  log "preflight git_push: GEÇTİ — geçici dal oluşturuldu ve silindi (hedef dal: $RESULTS_BRANCH)"
}

# The tag must not already point somewhere else, and the code that runs must be committed.
git_tag_check() {
  local dirty; dirty="$(git status --porcelain --untracked-files=no -- src scripts configs docs data/splits 2>/dev/null)"
  if [ -n "$dirty" ]; then
    log "preflight git_tree: KALDI — commit edilmemiş kod/yapılandırma değişikliği var"; return 1
  fi
  local have; have="$(remote_sha "refs/tags/$REV_TAG^{}")"; [ -n "$have" ] || have="$(remote_sha "refs/tags/$REV_TAG")"
  if [ -n "$have" ] && [ "$have" != "$(code_commit)" ]; then
    log "preflight git_tag: KALDI — uzakta $REV_TAG başka bir commit'i gösteriyor (${have:0:12}); koşulan kod $(code_commit | cut -c1-12)"; return 1
  fi
  local state="henüz yok; kapılardan sonra atılacak"; [ -n "$have" ] && state="uzakta zaten bu commit üzerinde"
  log "preflight git_tag: GEÇTİ — $REV_TAG $state ($(code_commit | cut -c1-12))"
}

# The code commit = HEAD before the first results commit of this run (kept across restarts as long as
# only results/ changed since).
code_commit() {
  mkdir -p "$STATE_DIR"
  local f="$STATE_DIR/code_commit" saved=""
  [ -f "$f" ] && saved="$(cat "$f")"
  if [ -n "$saved" ] && git cat-file -e "$saved^{commit}" 2>/dev/null \
     && git merge-base --is-ancestor "$saved" HEAD 2>/dev/null \
     && git diff --quiet "$saved" HEAD -- . ':(exclude)results' 2>/dev/null; then
    echo "$saved"
  else
    git rev-parse HEAD | tee "$f"
  fi
}

git_tag_and_push() {
  local commit; commit="$(code_commit)"
  if ! git rev-parse -q --verify "refs/tags/$REV_TAG" >/dev/null; then
    git tag -a "$REV_TAG" "$commit" -m "Revision analyses plan frozen (docs/decisions.md) before the revision run" 2>&1 | stamp
  fi
  local i have
  for i in 1 2 3; do
    git push -q origin "refs/tags/$REV_TAG" 2>&1 | stamp
    have="$(remote_sha "refs/tags/$REV_TAG^{}")"; [ -n "$have" ] || have="$(remote_sha "refs/tags/$REV_TAG")"
    if [ "$have" = "$commit" ]; then log "etiket $REV_TAG uzakta doğrulandı (${commit:0:12})"; return 0; fi
    log "etiket doğrulanamadı (deneme $i/3; uzak: ${have:-yok})"; sleep "${PUSH_RETRY_S:-20}"
  done
  return 1
}

# git_push_results <commit message>: add + commit everything under PUSH_PATHS, push to the results
# branch (never to main, never forced), verify remote head and file count; 3 attempts.
git_push_results() {
  local msg="$1" p f sz n_local n_remote i
  if takeover_active; then log "push atlandı (bekçi devraldı)"; return 0; fi
  rm -f .git/index.lock
  for p in $PUSH_PATHS; do [ -e "$p" ] && git add -A -- "$p" 2>&1 | stamp; done
  # Never commit weights or large files, whatever .gitignore says.
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    sz=0; [ -f "$f" ] && sz=$(wc -c < "$f")
    case "$f" in *.safetensors|*.pt|*.pth|*.bin|*.ckpt|*.gguf) sz=$((MAX_COMMIT_FILE_MB * 1048576 + 1)) ;; esac
    if [ "$sz" -gt $((MAX_COMMIT_FILE_MB * 1048576)) ]; then
      git reset -q -- "$f"; log "[UYARI] commit dışı bırakıldı (büyük dosya / ağırlık): $f"
    fi
  done < <(git diff --cached --name-only --diff-filter=AM)
  if ! git diff --cached --quiet; then
    git commit -q -m "$msg" 2>&1 | stamp
  fi
  for i in 1 2 3; do
    git push -q origin "HEAD:refs/heads/$RESULTS_BRANCH" 2>&1 | stamp
    if [ "$(remote_sha "refs/heads/$RESULTS_BRANCH")" = "$(git rev-parse HEAD)" ]; then
      n_local=$(git ls-tree -r --name-only HEAD -- results | wc -l | tr -d ' ')
      n_remote=$(git fetch -q origin "$RESULTS_BRANCH" 2>/dev/null && git ls-tree -r --name-only FETCH_HEAD -- results | wc -l | tr -d ' ')
      if [ "$n_local" = "$n_remote" ]; then
        log "push doğrulandı: $RESULTS_BRANCH @ $(git rev-parse --short HEAD), results altında $n_remote dosya (yerel = uzak)"
        return 0
      fi
      log "push doğrulaması: dosya sayısı farklı (yerel $n_local, uzak ${n_remote:-?})"
    else
      log "push doğrulanamadı (deneme $i/3): uzak dal yerel HEAD ile aynı değil"
      # The remote branch may hold unrelated history (earlier run): fall back to a fresh branch, never force.
      if [ "$i" = 2 ]; then RESULTS_BRANCH="${RESULTS_BRANCH}-$(date -u +%Y%m%dT%H%M%SZ)"; log "yedek dal denenecek: $RESULTS_BRANCH"; fi
    fi
    sleep "${PUSH_RETRY_S:-20}"
  done
  log "HATA: push 3 denemede doğrulanamadı"
  return 1
}

stop_pod() {   # the single way to stop the pod
  if [ "${NO_STOP:-0}" = "1" ]; then log "NO_STOP=1: pod durdurulmadı"; return 0; fi
  log "pod durduruluyor (scripts/stop_pod.py)"
  "$PY" scripts/stop_pod.py 2>&1 | tee -a "$LOG"      # stop_pod.py stamps its own lines
  return "${PIPESTATUS[0]}"
}

# add_gate <file> <gate> <GEÇTİ|KALDI> <reason>
add_gate() {
  mkdir -p "$(dirname "$1")"
  GATE_FILE="$1" GATE_NAME="$2" GATE_STATUS="$3" GATE_REASON="$4" "$PY" - <<'PYEOF'
import json, os
from datetime import datetime, timezone
p = os.environ["GATE_FILE"]
gates = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
gates.append({"gate": os.environ["GATE_NAME"], "status": os.environ["GATE_STATUS"], "reason": os.environ["GATE_REASON"],
              "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
json.dump(gates, open(p, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=2)
PYEOF
}
