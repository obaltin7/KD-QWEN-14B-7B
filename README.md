# KD-QWEN-14B-7B

Knowledge distillation from **Qwen2.5-14B-Instruct** to **Qwen2.5-7B-Instruct** on GSM8K, comparing
cross-entropy fine-tuning with logit-level and logit + intermediate-layer distillation under a
pre-registered protocol. A summary of the outcomes is given in [`RESULTS.md`](RESULTS.md).

- **Teacher (T):** `Qwen/Qwen2.5-14B-Instruct` (frozen, bf16, forward passes only)
- **Student (S):** `Qwen/Qwen2.5-7B-Instruct` with LoRA (r = 16, α = 32, dropout 0.05; `q, k, v, o, gate, up, down`)
- **Task:** GSM8K (`openai/gsm8k`, `main`); general benchmarks MMLU, HellaSwag, ARC-Challenge, WikiText-2

| Configuration | Loss |
|---|---|
| S1 | CE |
| S2 | (1 − α)·CE + α·τ²·KL(p_T^τ ‖ p_S^τ), τ = 2, α = 0.5, forward KL over the first V′ = 151 665 vocabulary entries (fp32) |
| S3 | S2 + β·(1/4)·Σ MSE(LN(W·h_S^(l)), LN(h_T^(m))), β = 1; layer pairs (7, 12), (14, 24), (21, 36), (28, 48); shared linear projection 3584 → 5120; affine-free LayerNorm; answer positions only |

All configurations share data, order, LoRA setup, learning rate (1e-4, 3% linear warm-up + cosine),
2 epochs (898 steps), effective batch 16 (4 × 4), maximum sequence length 512 and seeds 42 / 1234; the
loss function is the only difference. Evaluation: greedy decoding, `max_new_tokens = 512`, 0-shot (primary)
and 4-shot. All settings live in a single file: [`configs/base.yaml`](configs/base.yaml).

## Repository layout

```
configs/base.yaml              single configuration file
src/kdq/                       package: config, data, prompts, answer extraction, evaluation, general
                               benchmarks, distillation (losses, training loop), statistics, analysis
scripts/setup_pod.sh           environment setup on the GPU pod (idempotent)
scripts/check_models.py        config + tokenizer compatibility check (no weights loaded)
scripts/make_splits.py         GSM8K val / train_rest splits and 4-shot exemplar selection
scripts/eval_gsm8k.py          GSM8K evaluation (vllm | hf), question-level JSONL + summary
scripts/engine_crosscheck.py   vllm ↔ hf agreement check
scripts/rescore.py             re-scores existing JSONL outputs with answer extraction v2 (no GPU)
scripts/gap_report.py          teacher–student gap report and student-selection rule
scripts/make_general_subsets.py  MMLU / HellaSwag subsets and dataset cache
scripts/eval_general.py        general benchmarks (log-likelihood), optional --adapter
scripts/general_report.py      model × task table of the general benchmarks
scripts/train.py               S1 / S2 / S3 LoRA training
scripts/pilot_report.py        hyperparameter pilot report
scripts/analyze.py             pre-registered analyses, figures and tables (CPU, local)
scripts/run_*.sh               end-to-end pipelines (baseline, general benchmarks, pilot, main runs)
tests/                         unit tests (pytest; CPU, tiny synthetic Qwen2 models)
data/splits/                   split indices with sha256 digests
results/                       small result files (json / jsonl / md / csv / figures)
docs/preregistration.md        pre-registration (prereg-v1.0)
docs/decisions.md              decision log and documented deviations
env/pip_freeze_pod.txt         package versions of the GPU environment
```

## Reproducing the experiments (1× A100-80GB, torch 2.8.0 / CUDA 12.8)

All absolute paths derive from `WORKSPACE` (default `/workspace`); `VENV`, `HF_HOME` and `RUNS` can be set
individually.

```bash
export WORKSPACE=/workspace
cd "$WORKSPACE" && git clone <repository-url> KD-QWEN-14B-7B && cd KD-QWEN-14B-7B

bash scripts/setup_pod.sh                       # venv + packages, torch check, GSM8K cache
source "$WORKSPACE/venv/bin/activate"
pytest -q

bash scripts/run_day1_baseline.sh               # model check -> splits -> cross-check -> baseline evals -> gap report
bash scripts/run_general_baseline.sh            # general benchmarks for T and S0
bash scripts/run_pilot.sh                       # smoke tests + S1 learning-rate pilot on val
bash scripts/run_main.sh                        # 6 main runs (3 configurations × 2 seeds) + evaluations
```

The scripts resume where they stopped and can be started with `nohup ... &`. Adapters and checkpoints are
written to `$WORKSPACE/runs/` (not tracked); logs and summaries to `results/train/`.

> The RunPod image sets `HF_HUB_ENABLE_HF_TRANSFER=1` without installing `hf_transfer`; all shell scripts
> therefore set `HF_HUB_ENABLE_HF_TRANSFER=0`.

`check_models.py` exit codes: 0 = critical checks passed, 1 = mismatch, 2 = missing from cache. eos/pad
differences are warnings by default and errors with `--strict`.

## Revizyon koşusu

Hakem değerlendirmelerine yanıt olarak yapılan ek deneyler **ön kayıt dışıdır (keşifsel)**; plan ve her
deneyin hangi hakem isteğine karşılık geldiği [`docs/decisions.md`](docs/decisions.md) içindeki "Revizyon
analizleri" bölümündedir. Çıktılar `results/revision/` altına yazılır ve `results-revision` dalına push
edilir; ön kayıtlı sonuç klasörleri değişmez. Donanım: 1× A100-SXM4-80GB, `/workspace` ağ diski (en az
120 GB boş).

**0. Pod açılmadan, kendi bilgisayarınızda** (anahtar ekranda görünmez, hiçbir yere yazılmaz):

```bash
python scripts/test_stop_key.py
```

`OKUMA: GEÇTİ` ve `DURDURMA İSTEĞİ: GEÇTİ` satırlarını görmeden pod açmayın. Uçtan uca kuru deneme (sahte
modeller, sahte RunPod API'si, yerel sahte uzak depo): `bash tests/dryrun/run_dryrun.sh`.

**1. Pod ortam değişkenleri** (RunPod → pod/şablon ayarları; değerleri hiçbir dosyaya yazmayın):
`GH_PAT` (depoya yazma yetkili GitHub belirteci) ve `POD_STOP_KEY` (RunPod API anahtarı; RunPod `RUNPOD_`
önekli kullanıcı değişkenlerine izin vermez). `RUNPOD_POD_ID` pod tarafından kendiliğinden tanımlanır.
Betikler, kabukta görünmeyen değişkenleri pod'un ana sürecinden (PID 1) okur.

**2. Pod'da sırasıyla** (her biri tek satır):

```bash
cd /workspace && git -c credential.helper= -c credential.helper='!f() { test "$1" = get && echo "username=x-access-token" && echo "password=${GH_PAT:-$(tr "\\0" "\\n" < /proc/1/environ | sed -n "s/^GH_PAT=//p")}"; }; f' clone https://github.com/obaltin7/KD-QWEN-14B-7B.git > /workspace/clone.log 2>&1
cd /workspace/KD-QWEN-14B-7B && nohup bash scripts/setup_pod.sh > /workspace/setup_pod.log 2>&1 &
cd /workspace/KD-QWEN-14B-7B && nohup bash scripts/night_revision.sh > /workspace/revision_night.log 2>&1 &
```

İkinci satır bitmeden (`tail -f /workspace/setup_pod.log` → `[setup] done`) üçüncüyü vermeyin. Üçüncü satırdan
sonra hiçbir komut gerekmez: bekçi → preflight → prova → kapı → `rev-v1.0` etiketi → ana koşu (A → B → C) →
rapor → push → doğrulama → pod durdurma. Belirteç URL'ye ya da diske yazılmaz; clone ve push'lar `GH_PAT`
değişkenini git `credential.helper` üzerinden okur.

Seçenekler (üçüncü satırın başına eklenir): `RUN_S3=1` (D aşaması: S3), `MAX_HOURS=13` (bekçi sınırı; tüm
gece), `NO_STOP=1` (pod durdurulmaz), `SKIP_REHEARSAL=1` (yeniden başlatmada prova atlanır). Örnek:

```bash
cd /workspace/KD-QWEN-14B-7B && RUN_S3=1 MAX_HOURS=13 nohup bash scripts/night_revision.sh > /workspace/revision_night.log 2>&1 &
```

Yalnızca denetimler ya da yalnızca prova (pod durdurulmaz):

```bash
cd /workspace/KD-QWEN-14B-7B && nohup bash scripts/run_revision.sh --preflight-only > /workspace/preflight.log 2>&1 &
cd /workspace/KD-QWEN-14B-7B && REHEARSAL=1 nohup bash scripts/run_revision.sh > /workspace/rehearsal.log 2>&1 &
```

**3. İzleme:**

```bash
tail -f /workspace/revision_night.log
grep -hE "KAPI|Aşama|Bekçi|Kapanış|Preflight|Prova|Ana koşu|push" /workspace/KD-QWEN-14B-7B/results/revision/night_revision.log /workspace/KD-QWEN-14B-7B/results/revision/run_revision.log
grep -hE "ERROR|TIMEOUT|SKIP" /workspace/KD-QWEN-14B-7B/results/revision/run_revision.log
tail -n 5 /workspace/KD-QWEN-14B-7B/results/revision/steps.jsonl
tail -n 20 /workspace/revision_watchdog.out
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
git fetch origin results-revision && git log --oneline -n 10 origin/results-revision    # kendi bilgisayarınızdan
```

**Etiket.** `night_revision.sh`, kapılar geçince koşulan kod commit'ine `rev-v1.0` etiketini atar, push eder ve
`git ls-remote` ile doğrular; doğrulanamazsa ana koşu başlamaz. Etiketi elle atmak isterseniz koşudan önce,
pod'a clone edilecek commit üzerinde: `git tag -a rev-v1.0 -m "Revision analyses plan" && git push origin rev-v1.0`.
Uzaktaki etiket koşulan commit'ten farklı bir commit'i gösteriyorsa preflight kalır.

**Davranış özeti.** Her adımın çıktısı varsa adım atlanır; hata veren adım loglanır ve sıradaki adıma geçilir.
Her aşamanın sonunda commit + push yapılır. Preflight ya da prova kalırsa ana koşu başlamaz; loglar ve neden
(`results/revision/revision_report.md`, `gates.json`) push edilir ve pod durdurulur. `MAX_HOURS` dolarsa ya da
ana betik çökerse bekçi çalışan işi durdurur, o ana kadarki sonuçları push eder ve pod'u durdurur. Pod yalnızca
`scripts/stop_pod.py` ile (RunPod HTTP API) durdurulur. Bağdaştırıcılar ve kontrol noktaları `/workspace/runs`
altında kalır ve commit edilmez. Tahmini süre: prova ≈ 1–1,5 saat, A ≈ 0,6 saat, B ≈ 3,7 saat, C ≈ 2,3 saat,
D ≈ 2 saat (özgün koşuların süreleri üzerinden).

Yeni betikler: `scripts/night_revision.sh`, `run_revision.sh`, `revision_lib.sh`, `preflight.py`, `stop_pod.py`,
`test_stop_key.py`, `eval_entropy.py`, `eval_gsm_symbolic.py`, `compare_eval_runs.py`, `rescore_v2.py`,
`revision_report.py`.

## Analysis (local, CPU)

```bash
python scripts/analyze.py
```

Reads only `results/`, is deterministic, and writes `results/analysis/{findings.md, analysis.json}` plus
figures and tables in English and Turkish (`figures-en/`, `figures-tr/`, `tables-en/`, `tables-tr/`).

## Local development

No GPU or model weights are needed; the training tests run on CPU with tiny synthetic Qwen2 models:

```bash
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install transformers==4.56.2 peft==0.17.1 accelerate==1.10.1 safetensors pyyaml numpy matplotlib pytest
.venv/Scripts/python -m pytest -q          # slow end-to-end training tests: pytest -m slow
```

## Data and models

The datasets are downloaded from the Hugging Face Hub; `data/splits/` stores only indices and digests. The
files under `results/` contain question texts, reference answers and model generations derived from these
datasets, which remain subject to their original licenses:

| Resource | Hub ID | License | Reference |
|---|---|---|---|
| GSM8K | `openai/gsm8k` | MIT | Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems* |
| MMLU | `cais/mmlu` | MIT | Hendrycks et al. (2021), *Measuring Massive Multitask Language Understanding* |
| HellaSwag | `Rowan/hellaswag` | MIT | Zellers et al. (2019), *HellaSwag: Can a Machine Really Finish Your Sentence?* |
| ARC-Challenge | `allenai/ai2_arc` | CC BY-SA 4.0 | Clark et al. (2018), *Think you have Solved Question Answering? Try ARC* |
| WikiText-2 | `Salesforce/wikitext` | CC BY-SA 3.0 | Merity et al. (2017), *Pointer Sentinel Mixture Models* |
| Qwen2.5-14B-Instruct | `Qwen/Qwen2.5-14B-Instruct` | Apache 2.0 | Qwen Team (2024), *Qwen2.5 Technical Report* |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | Apache 2.0 | Qwen Team (2024), *Qwen2.5 Technical Report* |

Content derived from ARC-Challenge and WikiText-2 is redistributed under the respective CC BY-SA terms. No
model weights or trained adapters are included in this repository.

## License

The code in this repository is released under the Apache License 2.0; see [`LICENSE`](LICENSE). Third-party
datasets and models are subject to the licenses listed above.
