# ml-recsys-bootcamp

A **private, personal intensive** to prepare for a ByteDance/TikTok-Shop-style
recommendation / ML-engineering role. Built to be grown **day by day** — a learning
scaffold, not a finished library. Originally 20 days; **extended to 23 days** on the Day-10A
coverage review (see the roadmap).

> ⚠️ **Synthetic data only.** This repo never contains, requests, or infers real user
> data, production logs, secrets, API keys, or confidential/unreleased company
> architecture. See [Safety rules](#safety-rules).

---

## Progress

| Phase | Days | Theme | Status |
|------:|:----:|-------|--------|
| 1 | 1–5 | Transformer + PyTorch foundations | ✅ complete |
| 2 | 6–11 | Recommender-system foundations | ✅ complete |
| 3 | 12–18 | Sequential / transformer-based + LLM-semantic recommendation | 🔄 in progress (Day 12 done) |
| 4 | 19–23 | GPU, serving, calibration, evaluation, capstone | ⬜ not started |

**Canonical planning docs** (single source of truth — read these first):
[docs/bootcamp/ROADMAP.md](docs/bootcamp/ROADMAP.md) ·
[docs/bootcamp/STATE.md](docs/bootcamp/STATE.md) ·
[docs/bootcamp/DAILY_LOG.md](docs/bootcamp/DAILY_LOG.md) ·
[docs/bootcamp/ASSISTANT_PROTOCOL.md](docs/bootcamp/ASSISTANT_PROTOCOL.md).
Per-day write-ups live in `docs/bootcamp/dayNN_*.md`. (The old `docs/20_day_plan.md` is
**superseded** by ROADMAP.md.)

---

## Purpose

Build deep, hands-on understanding of:

- Transformer fundamentals: attention, causal & **padding masks**, embeddings, residuals,
  normalization, losses
- E-commerce user→product **behavior-sequence modeling** (SASRec / BERT4Rec / BST-style)
- The recsys funnel: **retrieval → ranking → re-ranking**
- Objectives: CTR / CVR / GMV; negative sampling, cold start, exploration/exploitation
- Offline metrics: AUC, GAUC, NDCG, Recall@K, calibration/ECE — and **slice-level**
  backtest debugging
- Reproducible **experiment workflow**: config → run folder → run-vs-run comparison
- GPU/systems: CUDA memory, Tensor Cores, BF16/FP16, FlashAttention/SDPA, KV cache,
  batching, serving cost (later days)
- LLM×recsys mechanisms relevant to TikTok Shop (LONGER, RankMixer, UG-Separation, LMN,
  LEMUR, OneRec/HSTU, AIR, ItemRAG, DataComp-LM) — see the two study PDFs referenced in
  ROADMAP (kept local, git-ignored)
- Practical **Claude workflows** for ML review, debugging, experiment design, and PR review

## Learning goal

Finish able to (1) implement core transformer + sequence-recsys components from scratch,
(2) reason quantitatively about GPU memory/throughput on a 16 GB consumer card, (3) run
reproducible, slice-aware offline experiments, and (4) hold boss-facing fluency on current
LLM/recsys research. Full day-by-day plan: [docs/bootcamp/ROADMAP.md](docs/bootcamp/ROADMAP.md).

---

## Daily workflow

1. **Read** the day's paper/report (anchors listed per day in ROADMAP.md).
2. **Implement manually first** — write the foundational code yourself before asking Claude.
3. **Ask Claude to review** using a prompt from `prompts/` (mentor/reviewer, not autopilot).
4. **Test** — add/extend a test in `tests/`.
5. **Run on GPU** where the day calls for it; record numbers.
6. **Close out** — write `docs/bootcamp/dayNN_*.md` (from [DAY_TEMPLATE.md](docs/bootcamp/DAY_TEMPLATE.md))
   and update `STATE.md` + `DAILY_LOG.md`.
7. **Commit** with a clear message (see [Commit style](#commit-style)).

### Manual-first / Claude-review-second rule

For **foundational** code (attention, transformer blocks, masks, losses, metrics, samplers,
sequence models), **you write it first.** Claude acts as mentor/reviewer: hints, points at
bugs, quizzes, suggests tests — and only writes a full solution when you **explicitly ask**.
Plumbing (configs, run-folder IO, reports, docs, test scaffolds) Claude may write directly.
See [CLAUDE.md](CLAUDE.md).

---

## Safety rules

- **Synthetic data only.** All datasets are generated locally (`src/bootcamp/data/`).
- Never commit secrets, `.env`, tokens, or API keys.
- Never paste real production logs, internal docs, or unreleased architecture details
  into code, notes, or prompts.
- Checkpoints, outputs, experiments, data, and the local study PDFs are git-ignored.

---

## Setup & environment checks

Python **3.10+** (developed on 3.11). Verified with **torch 2.8.0+cu128** on an RTX 5070 Ti.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux/macOS/WSL:       source .venv/bin/activate

# 2. Install PyTorch FIRST using the official selector (CUDA build for your driver):
#    https://pytorch.org/get-started/locally/
#    Pick the right CUDA wheel — pip wheels bundle their own CUDA runtime, so you do NOT
#    need a system CUDA toolkit. (A too-new build can fail to load; see local_gpu_setup.md.)

# 3. Install the rest
pip install -r requirements.txt
pip install -e .            # installs the `bootcamp` package in editable mode

# 4. Verify
python scripts/check_env.py     # never crashes, even if torch is missing
python scripts/check_gpu.py     # CUDA sanity check (graceful if no GPU)
```

Full GPU setup + troubleshooting: [docs/local_gpu_setup.md](docs/local_gpu_setup.md).

## Running experiments

```bash
# Config-driven training run -> writes outputs/<run_id>/ with
#   config.json, metrics.json, slice_metrics.json, eval_report.md (+ optional predictions.jsonl)
python scripts/run_day11_experiment.py --config configs/day11_random.json
python scripts/run_day11_experiment.py --config configs/day11_impression.json

# Compare two runs (candidate - baseline global deltas + worst slice regressions)
python scripts/compare_runs.py --baseline outputs/day11_random --candidate outputs/day11_impression
```

## Running tests

```bash
pytest -q          # GPU tests auto-skip when CUDA is unavailable (currently 302 passing)
```

---

## Using the RTX 5070 Ti (16 GB) safely

This repo targets a **single 16 GB consumer GPU**. No H100/A100 or multi-node clusters
are assumed.

- Keep toy models small; scale **sequence length / batch size**, not parameter count.
- Watch VRAM with `nvidia-smi` and `torch.cuda.memory_summary()`; clear with
  `torch.cuda.empty_cache()` between experiments.
- Mixed precision (AMP/BF16) gets its own dedicated day — **Day 20** in the current roadmap.
- If you hit CUDA OOM, **reduce batch/seq first** before anything else.
- GPU-usage map across the bootcamp:
  [docs/gpu_training_and_serving_plan.md](docs/gpu_training_and_serving_plan.md).

---

## Commit style

Conventional, lowercase, imperative, scoped by day or area:

```
day04: train sequential recommender on synthetic sessions
day08: metrics (auc/gauc/ndcg/recall/calibration)
day11: add config-driven experiment workflow
day12: BERT4Rec masked-item model + padding attention mask
docs(gpu): add mixed-precision benchmark notes
fix(metrics): correct GAUC grouping for single-impression users
```

## Repo map

```
docs/bootcamp/   canonical roadmap, state, daily log, protocol, per-day write-ups
docs/            GPU setup, recsys & transformer plans, metrics, paper list (+ local PDFs, git-ignored)
prompts/         reusable Claude prompts (review, debug, experiment, PR, deploy)
configs/         experiment JSON configs (day11_random.json, day11_impression.json)
scripts/         env/GPU checks, benchmarks, and day runners (run_day11_experiment, compare_runs, ...)
tests/           tests (GPU tests skip gracefully) — 302 passing
src/bootcamp/
  data/          synthetic e-commerce generator + sequence datasets (Next-item, Masked-item)
  models/        attention, transformer block (causal + padding mask), two-tower, ranker, bert4rec
  training/      losses (next-item, masked-item, ...)
  metrics/       AUC/GAUC/UAUC, NDCG/Recall/Hit@K, calibration/ECE
  sampling/      negative sampling (random vs impression), pointwise/pairwise examples
  cold_start/    popularity / category / trending fallbacks
  reranking/     rule-based rerank + exploration rerank
  retrieval/ ranking/   candidate generation + candidate scoring
  debugging/     slice metrics + backtest debug reports (evaluation/analysis)
  experiment/    config, pipeline, run-folder IO, runner, run-vs-run compare
  systems/ utils/   GPU/memory calculators (scaffold), seeding + shape helpers
notebooks/ experiments/ checkpoints/ outputs/   (git-ignored work areas)
```

> Note: `src/recsys/` holds a Day-1 warmup and is superseded by `src/bootcamp/` (retirement
> pending — see STATE "known drift"). The future direction is a compact single-GPU ML/recsys
> **training playground platform**, built only after the bootcamp matures (ROADMAP "Future
> direction").
