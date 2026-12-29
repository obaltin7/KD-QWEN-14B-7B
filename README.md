# Knowledge distillation from Qwen2.5-14B to Qwen2.5-7B

This repository contains the code, the preregistration and the results of a study of knowledge distillation
from **Qwen2.5-14B-Instruct** to **Qwen2.5-7B-Instruct** on GSM8K.

## Purpose

The study asks whether distillation from a larger teacher improves a LoRA-trained student beyond ordinary
cross-entropy fine-tuning on the same data, whether aligning intermediate representations adds to logit
distillation, and whether distillation reduces the loss of general ability that fine-tuning on a single task
can cause. Three training configurations that differ in their loss function are compared under a
protocol that was fixed before the training runs.

## Models

- **Teacher (T):** `Qwen/Qwen2.5-14B-Instruct`, frozen, bf16, forward passes only.
- **Student:** `Qwen/Qwen2.5-7B-Instruct` with LoRA (r = 16, α = 32, dropout 0.05; target modules
  `q, k, v, o, gate, up, down`).
- **Task:** GSM8K (`openai/gsm8k`, configuration `main`). General ability is measured on MMLU, HellaSwag,
  ARC-Challenge and WikiText-2.

## Configurations

| Configuration | Description |
|---|---|
| T | Teacher, evaluated without training |
| S0 | Student, evaluated without training |
| S1 | Student trained with cross-entropy (CE) |
| S2 | Student trained with (1 − α)·CE + α·τ²·KL(p_T^τ ‖ p_S^τ), τ = 2, α = 0.5; forward KL over the first V′ = 151 665 vocabulary entries (fp32) |
| S3 | S2 + β·(1/4)·Σ MSE(LN(W·h_S^(l)), LN(h_T^(m))), β = 1; layer pairs (7, 12), (14, 24), (21, 36), (28, 48); shared linear projection 3584 → 5120; affine-free LayerNorm; answer positions only |

S1, S2 and S3 share the data, the data order, the LoRA setup, the learning rate (1e-4, 3% linear warm-up
followed by cosine decay), 2 epochs (898 steps), an effective batch size of 16 (4 × 4), a maximum sequence
length of 512 and the seeds 42 and 1234; they differ in the loss function, and S3 additionally trains the projection W (about 18.4 million parameters). Evaluation uses greedy
decoding with `max_new_tokens = 512`, 0-shot (primary) and 4-shot. All settings are in a single file,
[`configs/base.yaml`](configs/base.yaml).

## Preregistration

The hypotheses, the primary metric, the statistical tests and the decision rule were fixed before the
training runs; see [`docs/preregistration.md`](docs/preregistration.md) (version 1.0). The preregistered
hypotheses are:

- **H1:** S2 > S1 on the primary metric (GSM8K test, 0-shot, flexible answer extraction).
- **H2:** S3 > S2 on the primary metric.
- **H3:** S2 and S3 lose less general ability than S1 (MMLU, HellaSwag, ARC-Challenge, WikiText-2).

Implementation decisions and every deviation from the preregistration are recorded with their dates in
[`docs/decisions.md`](docs/decisions.md).

## Summary of results

Accuracies are in %; S1, S2 and S3 are means over the two seeds. GSM8K test n = 1319, MMLU n = 1000,
HellaSwag n = 1000, ARC-Challenge n = 1172.

| Model | GSM8K 0-shot flexible | GSM8K 4-shot flexible | MMLU acc | HellaSwag acc_norm | ARC-C acc_norm | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|
| T | 87.4 | 92.8 | 78.7 | 84.5 | 62.4 | 4.975 |
| S0 | 76.9 | 81.7 | 70.9 | 80.6 | 55.0 | 6.508 |
| S1 | 76.8 | 76.6 | 70.0 | 80.0 | 52.9 | 6.381 |
| S2 | 83.1 | 81.7 | 71.1 | 79.5 | 56.5 | 6.670 |
| S3 | 82.2 | 79.1 | 70.4 | 79.6 | 56.1 | 6.674 |

- **H1 is supported.** S2 − S1 = +5.7 points (seed 42, Holm p = 1.9·10⁻⁶) and +6.7 points (seed 1234,
  Holm p = 6.1·10⁻⁸).
- **H2 is not supported.** S3 − S2 = −1.0 and −0.7 points (Holm p = 0.57 for both seeds).
- **H3 depends on the task.** It is supported for ARC-Challenge, not supported for MMLU and HellaSwag, and
  not supported for WikiText-2, where S2 and S3 have a significantly higher perplexity than S1.
- On the primary metric S2 closes 58.6% and S3 50.7% of the gap between S0 and T; S1 closes −0.4%.

A fuller account is given in [`RESULTS.md`](RESULTS.md). The complete output of the analysis is in
[`results/analysis/findings.md`](results/analysis/findings.md), with figures and tables in
`results/analysis/figures-en/` and `results/analysis/tables-en/`.

### Exploratory control and robustness analyses (not preregistered)

Additional analyses were planned after the results above had been seen. They are exploratory and change no
preregistered decision. They comprise controls on the untrained student and the teacher (validation split,
chat-template prompt, repeated evaluation, predictive entropy, GSM-Symbolic), retrained S1 and S2 runs with
the same measurements, a half-weighted cross-entropy control (S1h = 0.5·CE), an S1 control with a learning
rate of 5e-5, and a second answer-extraction rule (`flexible_v2`). The plan is recorded in
[`docs/decisions.md`](docs/decisions.md), and the numbers are collected in
[`results/revision/revision_report.md`](results/revision/revision_report.md). The directory `results/revision/`
and the scripts named `*revision*` belong to these analyses.

Two of these results qualify the summary above. Under the flexible_v2 rule S0 and T score 78.8% and 90.3%, and S2 closes 37.2% instead of 58.6% of the gap. With their chat templates S0 and T score 84.2% and 84.8%, so the reported gains are relative to the student evaluated without its chat template.

## Repository layout

```
configs/base.yaml              single configuration file
src/kdq/                       package: config, data, prompts, answer extraction, evaluation, general
                               benchmarks, distillation (losses, training loop), statistics, analysis
scripts/setup_pod.sh           environment setup on the GPU machine (idempotent)
scripts/check_models.py        configuration and tokenizer compatibility check (no weights loaded)
scripts/make_splits.py         GSM8K val / train_rest splits and 4-shot exemplar selection
scripts/eval_gsm8k.py          GSM8K evaluation (vllm | hf), question-level JSONL and summary
scripts/engine_crosscheck.py   vllm ↔ hf agreement check
scripts/rescore.py             re-scores existing JSONL outputs with answer extraction v2 (no GPU)
scripts/gap_report.py          teacher–student gap report and student-selection rule
scripts/make_general_subsets.py  MMLU / HellaSwag subsets and dataset cache
scripts/eval_general.py        general benchmarks (log-likelihood), optional --adapter
scripts/general_report.py      model × task table of the general benchmarks
scripts/train.py               S1 / S2 / S3 LoRA training
scripts/pilot_report.py        hyperparameter pilot report
scripts/analyze.py             preregistered analyses, figures and tables (CPU)
scripts/run_*.sh               end-to-end pipelines (baseline, general benchmarks, pilot, main runs)
scripts/run_revision.sh        exploratory control and robustness analyses (not preregistered)
scripts/eval_entropy.py        predictive entropy on WikiText-2 and GSM8K (exploratory)
scripts/eval_gsm_symbolic.py   GSM-Symbolic evaluation (exploratory)
scripts/compare_eval_runs.py   agreement of two evaluation runs (exploratory)
scripts/rescore_v2.py          re-scores 0-shot outputs with the flexible_v2 rule (exploratory)
scripts/revision_report.py     collects the numbers of the exploratory analyses into one report (no GPU)
tests/                         unit tests (pytest; CPU, tiny synthetic Qwen2 models)
data/splits/                   split indices with sha256 digests
results/                       result files (json / jsonl / md / csv / xlsx / figures)
docs/preregistration.md        preregistration (version 1.0)
docs/decisions.md              decision log and documented deviations
env/pip_freeze_pod.txt         package versions of the GPU environment
```

## Installation

No GPU or model weights are needed for the tests and the analysis; the training tests run on CPU with tiny
synthetic Qwen2 models.

```bash
git clone https://github.com/obaltin7/KD-QWEN-14B-7B
cd KD-QWEN-14B-7B
python -m venv .venv
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux / macOS: .venv/bin/pip
.venv/Scripts/pip install transformers==4.56.2 peft==0.17.1 accelerate==1.10.1 safetensors pyyaml numpy matplotlib pytest
.venv/Scripts/python -m pytest -q          # slow end-to-end training tests: pytest -m slow
```

The package versions of the GPU environment are pinned in [`requirements.txt`](requirements.txt) and listed
in full in [`env/pip_freeze_pod.txt`](env/pip_freeze_pod.txt).

## Reproduction

### Analysis (CPU)

```bash
python scripts/analyze.py
```

On Windows consoles, set PYTHONIOENCODING=utf-8 before running the script.

The script reads only `results/`, is deterministic, and writes `results/analysis/{findings.md, analysis.json}`
together with the figures and tables (`figures-en/`, `tables-en/`).

### Experiments (GPU)

All absolute paths derive from `WORKSPACE` (default `/workspace`); `VENV`, `HF_HOME` and `RUNS` can be set
individually.

```bash
export WORKSPACE=/workspace
cd "$WORKSPACE" && git clone https://github.com/obaltin7/KD-QWEN-14B-7B && cd KD-QWEN-14B-7B

bash scripts/setup_pod.sh                       # venv + packages, torch check, GSM8K cache
source "$WORKSPACE/venv/bin/activate"
pytest -q

bash scripts/run_day1_baseline.sh               # model check -> splits -> cross-check -> baseline evals -> gap report
bash scripts/run_general_baseline.sh            # general benchmarks for T and S0
bash scripts/run_pilot.sh                       # smoke tests + S1 learning-rate pilot on val
bash scripts/run_main.sh                        # 6 main runs (3 configurations × 2 seeds) + evaluations
```

The scripts resume where they stopped and can be started with `nohup ... &`. Adapters and checkpoints are
written to `$WORKSPACE/runs/` (not tracked); logs and summaries are written to `results/train/`.

> The RunPod image sets `HF_HUB_ENABLE_HF_TRANSFER=1` without installing `hf_transfer`; all shell scripts
> therefore set `HF_HUB_ENABLE_HF_TRANSFER=0`.

`check_models.py` exit codes: 0 = critical checks passed, 1 = mismatch, 2 = missing from cache. Differences
in eos/pad tokens are warnings by default and errors with `--strict`.

### Exploratory control and robustness analyses (GPU)

```bash
REHEARSAL=1 bash scripts/run_revision.sh        # tiny end-to-end run (20 questions, 10 training steps)
bash scripts/run_revision.sh                    # phases A -> B -> C -> report
RUN_S3=1 bash scripts/run_revision.sh           # additionally phase D (S3)
```

Outputs are written to `results/revision/` (rehearsal: `results/revision_rehearsal/`, not tracked); the
directories of the preregistered results are not modified. A step whose output exists is skipped; a failing
step is logged and the run continues. To recompute a step, remove its output first. The report can be
regenerated without a GPU:

```bash
python scripts/revision_report.py --out-dir results/revision
```

The original run was started by an unattended-run wrapper (time limit, checks, shutdown of the cloud
instance, pushing of results). The wrapper contains no experimental logic and is not included on this
branch; it is preserved under the tag `rev-v1.0`.

## Hardware

All experiments were run on one NVIDIA A100-SXM4-80GB with torch 2.8.0 (CUDA 12.8) and vLLM 0.10.2. Measured
times of the exploratory analyses on this hardware: phase A about 0.75 h, phase B about 4.5 h, phase C about
2.9 h. At least 120 GB of free disk space is needed for these analyses.

## Data and models

The datasets are downloaded from the Hugging Face Hub; `data/splits/` stores only indices and digests. The
files under `results/` contain question texts, reference answers and model generations derived from these
datasets, which remain subject to their original licenses:

| Resource | Hub ID | License | Reference |
|---|---|---|---|
| GSM8K | `openai/gsm8k` | MIT | Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems* |
| GSM-Symbolic | `apple/GSM-Symbolic` | CC BY-NC-ND 4.0 | Mirzadeh et al. (2024), *GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models* |
| MMLU | `cais/mmlu` | MIT | Hendrycks et al. (2021), *Measuring Massive Multitask Language Understanding* |
| HellaSwag | `Rowan/hellaswag` | MIT | Zellers et al. (2019), *HellaSwag: Can a Machine Really Finish Your Sentence?* |
| ARC-Challenge | `allenai/ai2_arc` | CC BY-SA 4.0 | Clark et al. (2018), *Think you have Solved Question Answering? Try ARC* |
| WikiText-2 | `Salesforce/wikitext` | CC BY-SA 3.0 | Merity et al. (2017), *Pointer Sentinel Mixture Models* |
| Qwen2.5-14B-Instruct | `Qwen/Qwen2.5-14B-Instruct` | Apache 2.0 | Qwen Team (2024), *Qwen2.5 Technical Report* |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | Apache 2.0 | Qwen Team (2024), *Qwen2.5 Technical Report* |

Content derived from ARC-Challenge and WikiText-2 is redistributed under the respective CC BY-SA terms. No
model weights or trained adapters are included in this repository. For GSM-Symbolic, only model generations,
reference answers and item identifiers are stored; the question texts are not redistributed.

## Citation

If you use this repository, please cite:

Ş. Sağıroğlu, O. B. Altın, "Learning and Forgetting in Knowledge Distillation: A Preregistered Equal-Budget Comparison on Qwen2.5 and GSM8K", *Bilişim Teknolojileri Dergisi*, 19 (100. Yıl Özel Sayısı), 119–133, 2026. https://doi.org/10.17671/gazibtd.2092492

## Note on the history

Comments, messages and status labels were translated into English after the experiments. Turkish duplicates of the tables and figures and the unattended-run wrapper were removed; the experiment commands are unchanged. The scripts as fixed before the exploratory runs are preserved in their original form under the tag `rev-v1.0`.

## License

The code in this repository is released under the Apache License 2.0; see [`LICENSE`](LICENSE). Third-party
datasets and models are subject to the licenses listed above.
