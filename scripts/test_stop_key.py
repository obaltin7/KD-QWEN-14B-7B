"""Local check of the RunPod stop key, to be run on your own computer BEFORE renting the pod.

Asks for the key with getpass (not echoed, not stored anywhere) and runs two tests on every request
path of scripts/stop_pod.py:
  (a) read:  query { myself { pods { id name desiredStatus } } } must return an authorised answer;
  (b) stop:  podStop with the FAKE pod id "sahte-test-123" must be rejected with a "not found" kind of
             error. "Unauthorized", a syntax error or a network error counts as failed.
No pod is stopped. Standard library only:  python scripts/test_stop_key.py
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stop_pod  # noqa: E402


def main() -> int:
    key = getpass.getpass("RunPod API anahtarı (POD_STOP_KEY olarak kullanılacak; ekranda görünmez): ").strip()
    if not key:
        print("Anahtar girilmedi.")
        return 2
    print(f"Sınanan yollar: {', '.join(stop_pod.METHODS)} | sahte pod kimliği: {stop_pod.FAKE_POD_ID}")
    res = stop_pod.selftest(key, write_state=False)
    if res["stop_ok"]:
        print(f"Sonuç: anahtar kullanılabilir. Pod'da stop_pod.py önce '{res['working']}' yolunu deneyecek.")
        return 0
    print("Sonuç: anahtar bu haliyle pod'u durduramaz. Anahtarın yazma (pod yönetimi) yetkisini kontrol edin.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
