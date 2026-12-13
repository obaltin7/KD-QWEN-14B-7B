"""Preflight checks for the revision night run (scripts/run_revision.sh --preflight-only).

Checks: required environment variables (values are never printed), GPU model and memory, free disk
space, Python environment, Hugging Face access (config.json of both models), repository inputs,
RunPod API (read test + stop request with a fake pod id, on every request path; nothing is stopped)
and, if readable, the account balance against the estimated cost. The git push check lives in
scripts/revision_lib.sh because it shares the credential set-up with the real pushes.

Exit code 0 = every check passed (warnings allowed), 1 = at least one check failed.
PREFLIGHT_SKIP=name1,name2 skips checks by name (logged as ATLANDI); meant for the local dry run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import stop_pod  # noqa: E402

RESULTS: list[dict] = []


def emit(name: str, status: str, detail: str) -> None:
    RESULTS.append({"check": name, "status": status, "detail": detail})
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] preflight {name}: {status} — {detail}", flush=True)


def check_env() -> None:
    missing = [v for v in ("RUNPOD_POD_ID", "POD_STOP_KEY", "GH_PAT") if not os.environ.get(v, "").strip()]
    if missing:
        emit("env", "KALDI", f"tanımlı değil: {', '.join(missing)} (bu süreçte; nohup altında da görünmeli)")
    else:
        emit("env", "GEÇTİ", "RUNPOD_POD_ID, POD_STOP_KEY, GH_PAT bu süreçte tanımlı (değerler yazdırılmaz)")


def check_gpu() -> None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                      text=True, timeout=60).strip().splitlines()
    except Exception as e:  # noqa: BLE001
        emit("gpu", "KALDI", f"nvidia-smi çalışmadı: {type(e).__name__}")
        return
    gpus = [(ln.split(",")[0].strip(), int(float(ln.split(",")[1]))) for ln in out if "," in ln]
    desc = "; ".join(f"{n} {m} MiB" for n, m in gpus) or "GPU yok"
    if len(gpus) >= 1 and "A100" in gpus[0][0] and gpus[0][1] >= 79000:
        emit("gpu", "GEÇTİ" if len(gpus) == 1 else "UYARI", desc + ("" if len(gpus) == 1 else " (birden fazla GPU)"))
    else:
        emit("gpu", "KALDI", f"A100 80GB bekleniyordu, bulunan: {desc}")


def check_disk(workspace: str, min_gb: float) -> None:
    try:
        free = shutil.disk_usage(workspace).free / 1e9
    except OSError as e:
        emit("disk", "KALDI", f"{workspace}: {type(e).__name__}")
        return
    emit("disk", "GEÇTİ" if free >= min_gb else "KALDI", f"{workspace}: {free:.0f} GB boş (en az {min_gb:.0f} GB)")


def check_python(venv: str) -> None:
    if not (Path(venv) / "bin" / "activate").exists() and not (Path(venv) / "Scripts" / "activate").exists():
        emit("venv", "KALDI", f"venv bulunamadı: {venv} (önce scripts/setup_pod.sh)")
        return
    missing = [m for m in ("torch", "transformers", "peft", "datasets", "vllm", "yaml", "safetensors")
               if importlib.util.find_spec(m) is None]
    if missing:
        emit("venv", "KALDI", f"eksik paket: {', '.join(missing)}")
        return
    import torch

    if not torch.cuda.is_available():
        emit("venv", "KALDI", f"torch {torch.__version__}: CUDA kullanılamıyor")
    else:
        emit("venv", "GEÇTİ", f"{venv} | python {sys.version.split()[0]} | torch {torch.__version__}")


def _fetch(url: str, token: str | None) -> tuple[int, int]:
    headers = {"User-Agent": stop_pod.USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return r.status, len(r.read(1 << 20))


def check_hf(cfg: dict) -> None:
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    token = os.environ.get("HF_TOKEN") or None
    bad = []
    for key in ("teacher", cfg["student"]):
        repo = cfg["models"][key]
        try:
            status, n = _fetch(f"{base}/{repo}/resolve/main/config.json", token)
            if status != 200 or n == 0:
                bad.append(f"{repo}: HTTP {status}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{repo}: {type(e).__name__}")
    if bad:
        emit("hf", "KALDI", "config.json indirilemedi — " + "; ".join(bad))
    else:
        emit("hf", "GEÇTİ", f"config.json indirildi: {cfg['models']['teacher']}, {cfg['models'][cfg['student']]}")
    d = cfg["revision"]["gsm_symbolic"]
    try:
        _fetch(f"{base}/datasets/{d['path']}/resolve/main/{d['name']}/{d['split']}.jsonl", token)
        emit("hf_gsm_symbolic", "GEÇTİ", f"{d['path']} ({d['name']}/{d['split']}) erişilebilir")
    except Exception as e:  # noqa: BLE001
        emit("hf_gsm_symbolic", "KALDI", f"{d['path']}: {type(e).__name__}")


def check_repo(cfg: dict) -> None:
    need = ["results/day1/eval/student_instruct_0shot_vllm.jsonl", "data/splits/val.json",
            "data/splits/train_rest.json", "data/splits/fewshot_4shot.json", "data/splits/general_mmlu.json",
            "data/splits/general_hellaswag.json"]
    missing = [p for p in need if not (ROOT / p).exists()]
    dec = (ROOT / "docs/decisions.md").read_text(encoding="utf-8")
    if "Revizyon analizleri" not in dec:
        missing.append("docs/decisions.md içinde 'Revizyon analizleri' bölümü")
    if cfg["train"].get("lr") is None or "S1h" not in cfg["train"]["configs"]:
        missing.append("configs/base.yaml (train.lr / S1h)")
    emit("repo", "KALDI" if missing else "GEÇTİ", ("eksik: " + "; ".join(missing)) if missing else
         "özgün çıktılar, bölme dosyaları, karar günlüğü ve yapılandırma yerinde")


def check_runpod() -> None:
    key = os.environ.get("POD_STOP_KEY", "").strip()
    if not key:
        emit("runpod_api", "KALDI", "POD_STOP_KEY yok")
        return
    res = stop_pod.selftest(key, out=lambda m: print("    " + m, flush=True))
    if res["stop_ok"]:
        emit("runpod_api", "GEÇTİ", f"okuma ve sahte kimlikle durdurma isteği çalışıyor (yol: {res['working']})")
    else:
        emit("runpod_api", "KALDI", f"okuma: {'geçti' if res['read_ok'] else 'kaldı'}; durdurma isteği hiçbir yolda geçmedi")


def check_balance(max_hours: float) -> None:
    key = os.environ.get("POD_STOP_KEY", "").strip()
    if not key:
        return
    b = stop_pod.balance(key, os.environ.get("RUNPOD_POD_ID", "").strip() or None)
    rate = b["pod_cost_per_hr_usd"] or b["spend_per_hr_usd"]
    try:
        rate = float(os.environ["GPU_HOURLY_USD"]) if os.environ.get("GPU_HOURLY_USD") else (float(rate) if rate else None)
        bal = float(b["balance_usd"]) if b["balance_usd"] is not None else None
    except (TypeError, ValueError):
        rate, bal = None, None
    if bal is None or rate is None:
        emit("balance", "UYARI", "bakiye ya da saatlik ücret okunamadı; bakiyeyi elle kontrol edin "
                                 "(saatlik ücret GPU_HOURLY_USD ile verilebilir)")
        return
    est = rate * max_hours
    emit("balance", "GEÇTİ" if bal >= est else "UYARI",
         f"bakiye {bal:.2f} USD; tahmini maliyet {rate:.2f} USD/saat × {max_hours:g} saat = {est:.2f} USD"
         + ("" if bal >= est else " — BAKİYE YETERSİZ OLABİLİR"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Preflight checks for the revision run")
    ap.add_argument("--json", default=None, help="write the check results to this file")
    a = ap.parse_args()
    from kdq.config import load_config

    cfg = load_config()
    workspace = os.environ.get("WORKSPACE", "/workspace")
    skip = {s.strip() for s in os.environ.get("PREFLIGHT_SKIP", "").split(",") if s.strip()}
    checks = [
        ("env", check_env),
        ("gpu", check_gpu),
        ("disk", lambda: check_disk(workspace, float(os.environ.get("MIN_FREE_GB", "120")))),
        ("venv", lambda: check_python(os.environ.get("VENV", os.path.join(workspace, "venv")))),
        ("hf", lambda: check_hf(cfg)),
        ("repo", lambda: check_repo(cfg)),
        ("runpod_api", check_runpod),
        ("balance", lambda: check_balance(float(os.environ.get("MAX_HOURS", "13")))),
    ]
    for name, fn in checks:
        if name in skip:
            emit(name, "ATLANDI", "PREFLIGHT_SKIP ile atlandı")
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (a crashing check is a failed check)
            emit(name, "KALDI", f"denetim hata verdi: {type(e).__name__}")
    failed = [r["check"] for r in RESULTS if r["status"] == "KALDI"]
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"passed": not failed, "failed": failed, "checks": RESULTS},
                                           ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
