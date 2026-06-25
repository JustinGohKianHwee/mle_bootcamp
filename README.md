# ml-recsys-bootcamp

A **private, personal 20-day intensive** to prepare for a ByteDance/TikTok-style
recommendation / ML-engineering role. Built to be grown **day by day** — this is a
learning scaffold, not a finished library.

> ⚠️ **Synthetic data only.** This repo never contains, requests, or infers real user
> data, production logs, secrets, API keys, or confidential/unreleased company
> architecture. See [Safety rules](#safety-rules).

---

## Purpose

Build deep, hands-on understanding of:

- Transformer fundamentals: attention, masking, embeddings, RoPE, residuals,
  normalization, losses
- E-commerce user→product **behavior-sequence modeling**
- The recsys funnel: **retrieval → pre-ranking → ranking → re-ranking**
- Objectives: CTR / CVR / GMV; negative sampling, cold start, exploration/exploitation
- Offline metrics: AUC, GAUC, NDCG, Recall@K, calibration
- GPU/systems: CUDA memory hierarchy, Tensor Cores, BF16/FP16/FP8, FlashAttention/SDPA,
  KV cache, batching, inference serving
- Distributed-training **concepts**: DDP, tensor/pipeline parallelism, ZeRO/FSDP, NCCL
- Practical **Claude workflows** for ML codebase exploration, debugging, experiment
  design, PR review, and deployment review

## 20-day learning goal

Finish able to (1) implement core transformer + sequence-recsys components from scratch,
(2) reason quantitatively about GPU memory/throughput on a 16 GB consumer card, and
(3) drive a clean Claude-assisted ML engineering workflow. Full roadmap:
[docs/20_day_plan.md](docs/20_day_plan.md).

---

## Daily workflow

1. **Read** the day's paper/section (notes go in `notes/papers/`).
2. **Plan** the day in a `notes/dayNN_*.md` from [the template](notes/day_template.md).
3. **Implement manually first** — write the code yourself before asking Claude.
4. **Ask Claude to review** using a prompt from `prompts/`.
5. **Test** — add/extend a test in `tests/`.
6. **Run on GPU** where the day calls for it; record numbers in your day note.
7. **Commit** with a clear message (see [Commit style](#commit-style)).

### Manual-first / Claude-review-second rule

For **foundational** code (attention, transformer block, metrics, losses, samplers),
**you write it first.** Claude acts as mentor/reviewer: it gives hints, points at bugs,
quizzes you, and only writes a full corrected solution when you **explicitly ask**.
See [CLAUDE.md](CLAUDE.md).

---

## Safety rules

- **Synthetic data only.** All datasets are generated locally (`src/bootcamp/data/`).
- Never commit secrets, `.env`, tokens, or API keys.
- Never paste real production logs, internal docs, or unreleased architecture details
  into code, notes, or prompts.
- Checkpoints, outputs, experiments, and data are git-ignored by default.

---

## Setup & environment checks

Python **3.10+** recommended (developed on 3.11).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux/macOS/WSL:       source .venv/bin/activate

# 2. Install PyTorch FIRST using the official selector (CUDA build for your driver):
#    https://pytorch.org/get-started/locally/
#    Do NOT blindly copy a command from elsewhere — pick the right CUDA wheel.

# 3. Install the rest
pip install -r requirements.txt
pip install -e .            # installs the `bootcamp` package in editable mode

# 4. Verify
python scripts/check_env.py     # never crashes, even if torch is missing
python scripts/check_gpu.py     # CUDA sanity check (graceful if no GPU)
```

Full GPU setup + troubleshooting: [docs/local_gpu_setup.md](docs/local_gpu_setup.md).

## Running tests

```bash
pytest -q          # GPU tests auto-skip when CUDA is unavailable
```

---

## Using the RTX 5070 Ti (16 GB) safely

This repo targets a **single 16 GB consumer GPU**. No H100/A100 or multi-node clusters
are assumed.

- Keep toy models small; scale **sequence length / batch size**, not parameter count.
- Watch VRAM with `nvidia-smi` and `torch.cuda.memory_summary()`; clear with
  `torch.cuda.empty_cache()` between experiments.
- Use mixed precision (AMP / BF16) to fit more on-card — Day 11 covers this.
- If you hit CUDA OOM, **reduce batch/seq first** before anything else.
- GPU-usage map across the bootcamp:
  [docs/gpu_training_and_serving_plan.md](docs/gpu_training_and_serving_plan.md).

---

## Commit style

Conventional, lowercase, imperative, scoped by day or area:

```
init: scaffold ml recsys bootcamp repo
day01: implement scaled dot-product attention + causal mask
day04(sasrec): toy next-item recommender training loop
docs(gpu): add mixed-precision benchmark notes
fix(metrics): correct GAUC grouping for single-impression users
test(shapes): add broadcast helper coverage
```

## Repo map

```
docs/        roadmap, GPU setup, recsys & transformer plans, metrics, paper list
notes/       daily notes + paper notes (your learning log)
prompts/     reusable Claude prompts (review, debug, experiment, PR, deploy)
src/bootcamp/ the package: data, models, training, metrics, systems, utils
scripts/     env/GPU checks and benchmarks
tests/       lightweight tests (GPU tests skip gracefully)
notebooks/ experiments/ checkpoints/ outputs/   (git-ignored work areas)
```
