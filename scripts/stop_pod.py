"""Stops the RunPod pod through the RunPod HTTP API (no runpodctl). Standard library only.

The only place that talks to the RunPod API: the night script, the watchdog and the gate-failure path
all call this file. The key is read from the POD_STOP_KEY environment variable and the pod id from
RUNPOD_POD_ID; the key is never printed, logged or passed on a command line.

Request paths, tried in this order (a path that passed the self-test is tried first):
  graphql-bearer  POST https://api.runpod.io/graphql            Authorization: Bearer <key>
  graphql-apikey  POST https://api.runpod.io/graphql?api_key=<key>
  rest-v1         POST https://rest.runpod.io/v1/pods/{id}/stop  Authorization: Bearer <key>
  rest-v2         POST https://api.runpod.io/v2/pods/{id}/action {"action": "stop"}  Bearer <key>
A stop counts as successful only if the response reports the pod as EXITED; 3 rounds over all paths.

Usage:
  python scripts/stop_pod.py              stop the pod (exit 0 = EXITED confirmed; NO_STOP=1 -> no-op)
  python scripts/stop_pod.py --selftest   read test + stop request with a FAKE pod id (stops nothing)
  python scripts/stop_pod.py --balance    print account balance / hourly cost as JSON, if readable
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

GRAPHQL_URL = os.environ.get("KDQ_RUNPOD_GRAPHQL_URL", "https://api.runpod.io/graphql")     # overrides: tests only
REST_V1_URL = os.environ.get("KDQ_RUNPOD_REST_V1_URL", "https://rest.runpod.io/v1")
REST_V2_URL = os.environ.get("KDQ_RUNPOD_REST_V2_URL", "https://api.runpod.io/v2")
METHODS = ("graphql-bearer", "graphql-apikey", "rest-v1", "rest-v2")
FAKE_POD_ID = "sahte-test-123"
USER_AGENT = "kdq-revision/1.0"
TIMEOUT_S = 30

_AUTH_RE = re.compile(r"unauthori[sz]|forbidden|authenticat|api[ _-]?key|permission|access denied|missing bearer", re.I)
_NOT_FOUND_RE = re.compile(r"not found|does not exist|doesn't exist|no pod|could not find|cannot find|invalid pod|unknown pod", re.I)
_SYNTAX_RE = re.compile(r"syntax error|cannot query field|unknown argument|unknown type|validation|parse error|"
                        r"GRAPHQL_PARSE|malformed|expected type", re.I)


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc()}] [stop_pod] {msg}", flush=True)


def redact(text: str, key: str) -> str:
    """Removes the key (raw and URL-encoded) and any api_key=... parameter from a string."""
    for k in {key, urllib.parse.quote(key, safe="")}:
        if k:
            text = text.replace(k, "***")
    return re.sub(r"api_key=[^&\s\"']+", "api_key=***", text)


def http(method: str, url: str, key: str, bearer: bool, body: dict | None = None) -> tuple[int, str]:
    """(status, body text). Never raises; status 0 = network error. The text is already redacted."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if bearer:
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return r.status, redact(r.read().decode("utf-8", "replace"), key)
    except urllib.error.HTTPError as e:
        try:
            text = e.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            text = ""
        return e.code, redact(text, key)
    except Exception as e:  # noqa: BLE001  (URLError, timeout, TLS, ...)
        return 0, redact(f"{type(e).__name__}: {getattr(e, 'reason', e)}", key)


def graphql(method: str, key: str, query: str) -> tuple[int, str]:
    if method == "graphql-bearer":
        return http("POST", GRAPHQL_URL, key, True, {"query": query})
    return http("POST", GRAPHQL_URL + "?api_key=" + urllib.parse.quote(key, safe=""), key, False, {"query": query})


def _json(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return None


def _find(obj, names: tuple[str, ...]):
    """First value stored under one of `names` anywhere in a JSON structure."""
    if isinstance(obj, dict):
        for n in names:
            if obj.get(n) is not None:
                return obj[n]
        obj = list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            r = _find(v, names)
            if r is not None:
                return r
    return None


def classify(status: int, text: str) -> str:
    """auth | not_found | syntax | network | other   (for responses that did not confirm a stop)."""
    if status == 0:
        return "network"
    if status in (401, 403):
        return "auth"
    if status == 404 or _NOT_FOUND_RE.search(text):
        return "not_found"
    if _AUTH_RE.search(text):
        return "auth"
    if _SYNTAX_RE.search(text):
        return "syntax"
    return "other"


def short(text: str, n: int = 200) -> str:
    return " ".join(text.split())[:n]


# ---------------------------------------------------------------------------
# The two operations, per request path
# ---------------------------------------------------------------------------

def read_test(method: str, key: str) -> tuple[bool, str]:
    """Does an authorised read work on this path? (bool, detail)"""
    if method.startswith("graphql"):
        status, text = graphql(method, key, "query { myself { pods { id name desiredStatus } } }")
        data = _json(text)
        data = data if isinstance(data, dict) else {}
        me = (data.get("data") or {}).get("myself")
        if status == 200 and isinstance(me, dict) and not data.get("errors"):
            return True, f"HTTP 200, {len(me.get('pods') or [])} pod"
        return False, f"HTTP {status} [{classify(status, text)}] {short(text)}"
    base = REST_V1_URL if method == "rest-v1" else REST_V2_URL
    status, text = http("GET", f"{base}/pods", key, True)
    if status == 200 and _json(text) is not None:
        return True, "HTTP 200"
    return False, f"HTTP {status} [{classify(status, text)}] {short(text)}"


def stop_request(method: str, key: str, pod_id: str) -> tuple[str, str]:
    """Sends the stop request. Returns (kind, detail); kind == "stopped" iff EXITED was confirmed."""
    pid = urllib.parse.quote(pod_id, safe="")
    if method.startswith("graphql"):
        q = 'mutation { podStop(input: {podId: %s}) { id desiredStatus } }' % json.dumps(pod_id)
        status, text = graphql(method, key, q)
        data = _json(text)
        data = data if isinstance(data, dict) else {}
        pod = (data.get("data") or {}).get("podStop")
        if status == 200 and isinstance(pod, dict) and pod.get("desiredStatus") == "EXITED":
            return "stopped", f"desiredStatus=EXITED (id {pod.get('id')})"
        if status == 200 and data and not data.get("errors"):
            return "other", f"HTTP 200 without EXITED: {short(text)}"
        return classify(status, text), f"HTTP {status} {short(text)}"
    if method == "rest-v1":
        base = REST_V1_URL
        status, text = http("POST", f"{base}/pods/{pid}/stop", key, True)
    else:
        base = REST_V2_URL
        status, text = http("POST", f"{base}/pods/{pid}/action", key, True, {"action": "stop"})
    if 200 <= status < 300:
        state = _find(_json(text), ("desiredStatus", "status"))
        if state != "EXITED":   # the stop response may not carry the state: read the pod back
            for _ in range(3):
                time.sleep(2)
                s2, t2 = http("GET", f"{base}/pods/{pid}", key, True)
                state = _find(_json(t2), ("desiredStatus", "status")) if s2 == 200 else state
                if state == "EXITED":
                    break
        if state == "EXITED":
            return "stopped", f"HTTP {status}, status=EXITED"
        return "other", f"HTTP {status} without EXITED (status={state}): {short(text)}"
    return classify(status, text), f"HTTP {status} {short(text)}"


# ---------------------------------------------------------------------------
# State (which path works; not a secret)
# ---------------------------------------------------------------------------

def state_file() -> Path:
    d = os.environ.get("REVISION_STATE_DIR") or os.path.join(os.environ.get("WORKSPACE", "/workspace"), "revision_state")
    return Path(d) / "stop_method"


def ordered_methods() -> list[str]:
    pref = os.environ.get("POD_STOP_METHOD")
    if not pref:
        try:
            pref = state_file().read_text(encoding="utf-8").strip()
        except OSError:
            pref = None
    return ([pref] if pref in METHODS else []) + [m for m in METHODS if m != pref]


def selftest(key: str, write_state: bool = True, out=print) -> dict:
    """Read test + stop request with a fake pod id on every path. Nothing is stopped.

    A path passes the stop-request test if the fake id is rejected for a reason other than
    authorisation, syntax or network (expected: a "not found" kind of error), and its read test passed.
    """
    res: dict = {"methods": {}, "working": None}
    for m in METHODS:
        r_ok, r_detail = read_test(m, key)
        kind, s_detail = stop_request(m, key, FAKE_POD_ID)
        s_ok = r_ok and kind in ("not_found", "other")
        res["methods"][m] = {"read_ok": r_ok, "read": r_detail, "stop_ok": s_ok, "stop_kind": kind, "stop": s_detail}
        out(f"  {m:15s} okuma: {'GEÇTİ' if r_ok else 'KALDI'} ({r_detail}) | sahte durdurma: "
            f"{'GEÇTİ' if s_ok else 'KALDI'} [{kind}] ({s_detail})")
        if kind == "stopped":
            out(f"  [UYARI] {m}: sahte kimlik için 'durduruldu' yanıtı geldi; beklenmeyen durum")
        if s_ok and res["working"] is None:
            res["working"] = m
    res["read_ok"] = any(v["read_ok"] for v in res["methods"].values())
    res["stop_ok"] = res["working"] is not None
    if res["working"] and write_state:
        try:
            state_file().parent.mkdir(parents=True, exist_ok=True)
            state_file().write_text(res["working"] + "\n", encoding="utf-8")
        except OSError as e:
            out(f"  [UYARI] çalışan yol kaydedilemedi: {type(e).__name__}")
    out(f"OKUMA: {'GEÇTİ' if res['read_ok'] else 'KALDI'}")
    out(f"DURDURMA İSTEĞİ: {'GEÇTİ' if res['stop_ok'] else 'KALDI'}"
        + (f" (çalışan yol: {res['working']})" if res["working"] else ""))
    return res


def balance(key: str, pod_id: str | None) -> dict:
    """Best effort: account balance and hourly cost. Missing values are None."""
    out: dict = {"balance_usd": None, "spend_per_hr_usd": None, "pod_cost_per_hr_usd": None}
    for m in [x for x in ordered_methods() if x.startswith("graphql")]:
        status, text = graphql(m, key, "query { myself { clientBalance currentSpendPerHr } }")
        d = _json(text) if status == 200 else None
        me = (d.get("data") or {}).get("myself") if isinstance(d, dict) else None
        if isinstance(me, dict):
            out["balance_usd"], out["spend_per_hr_usd"] = me.get("clientBalance"), me.get("currentSpendPerHr")
            if pod_id:
                status, text = graphql(m, key, "query { pod(input: {podId: %s}) { costPerHr } }" % json.dumps(pod_id))
                d = _json(text) if status == 200 else None
                pod = (d.get("data") or {}).get("pod") if isinstance(d, dict) else None
                if isinstance(pod, dict):
                    out["pod_cost_per_hr_usd"] = pod.get("costPerHr")
            break
    if out["pod_cost_per_hr_usd"] is None and pod_id:
        status, text = http("GET", f"{REST_V2_URL}/pods/{urllib.parse.quote(pod_id, safe='')}", key, True)
        if status == 200:
            out["pod_cost_per_hr_usd"] = _find(_json(text), ("cost", "costPerHr", "adjustedCostPerHr"))
    return out


def stop(key: str, pod_id: str, rounds: int = 3) -> bool:
    for attempt in range(1, rounds + 1):
        for m in ordered_methods():
            kind, detail = stop_request(m, key, pod_id)
            log(f"deneme {attempt}/{rounds} {m}: [{kind}] {detail}")
            if kind == "stopped":
                log("pod durdurma isteği doğrulandı (EXITED)")
                return True
        if attempt < rounds:
            time.sleep(float(os.environ.get("KDQ_STOP_RETRY_S", "10")))
    log("HATA: pod durdurulamadı (hiçbir yol EXITED yanıtı vermedi)")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Stop the RunPod pod via the HTTP API")
    ap.add_argument("--selftest", action="store_true", help="read test + fake-id stop request; stops nothing")
    ap.add_argument("--balance", action="store_true", help="print balance / hourly cost as JSON")
    a = ap.parse_args()
    key = os.environ.get("POD_STOP_KEY", "").strip()
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not key:
        log("HATA: POD_STOP_KEY tanımlı değil")
        return 2
    if a.selftest:
        return 0 if selftest(key)["stop_ok"] else 1
    if a.balance:
        print(json.dumps(balance(key, pod_id or None)))
        return 0
    if os.environ.get("NO_STOP") == "1":
        log("NO_STOP=1: pod durdurulmadı")
        return 0
    if not pod_id:
        log("HATA: RUNPOD_POD_ID tanımlı değil")
        return 2
    return 0 if stop(key, pod_id) else 1


if __name__ == "__main__":
    sys.exit(main())
