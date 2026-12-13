#!/usr/bin/env bash
# Stand-in for the Python interpreter in the dry run (PY=tests/dryrun/fake_py.sh): GPU scripts are replaced
# by fake_tools.py (which writes outputs of the real shape, scored by the real code); everything else
# (preflight, stop_pod, compare, rescore, report) runs unchanged under the real interpreter.
# FAKE_FAIL_PATTERN / FAKE_HANG_PATTERN: extended regex matched against the full command line.
REAL_PY="${REAL_PY:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  scripts/train.py|scripts/eval_gsm8k.py|scripts/eval_general.py|scripts/eval_entropy.py|scripts/eval_gsm_symbolic.py)
    if [ -n "${FAKE_HANG_PATTERN:-}" ] && echo "$*" | grep -Eq -e "$FAKE_HANG_PATTERN"; then
      echo "[fake] hanging: $1"; sleep 100000
    fi
    if [ -n "${FAKE_FAIL_PATTERN:-}" ] && echo "$*" | grep -Eq -e "$FAKE_FAIL_PATTERN"; then
      echo "[fake] injected failure: $*" >&2; exit 1
    fi
    [ -n "${FAKE_SLEEP:-}" ] && sleep "$FAKE_SLEEP"
    exec "$REAL_PY" "$HERE/fake_tools.py" "$@" ;;
  *) exec "$REAL_PY" "$@" ;;
esac
