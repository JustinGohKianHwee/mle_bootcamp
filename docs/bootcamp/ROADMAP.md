# Canonical Bootcamp Roadmap

> **This is the single source of truth** for both Claude and ChatGPT. If anything
> conflicts with `docs/20_day_plan.md`, **this file wins** (the older plan is superseded;
> see [STATE.md](STATE.md)).

20-day private bootcamp to prepare for a ByteDance/TikTok-style recommendation /
ML-engineering role. **Manual-first**, synthetic data only, single RTX 5070 Ti (16 GB).

## Phase boundaries (the firm sync points)

| Phase | Days | Theme |
|------:|:----:|-------|
| 1 | **1–5** | Transformer + PyTorch foundations |
| 2 | **6–11** | Recommender-system foundations |
| 3 | **12–16** | Sequential / transformer-based recommendation |
| 4 | **17–20** | GPU, serving, evaluation, deployment, capstone |

## Proposed per-day topics

These day-level topics are a working plan; **phase boundaries above are the contract**
between the two assistants. Adjust day contents freely within a phase.

### Phase 1 — Transformer + PyTorch foundations (Days 1–5)
- **Day 1** — Scaled dot-product attention + causal mask (✅ done). Plus an e-commerce
  behavior-sequence warmup (events, leave-one-out split, popularity/recency baselines,
  hit@k) — landed in `src/recsys/` (see STATE: out-of-phase, kept as warmup).
- **Day 2** — Multi-head attention ← **current**.
- **Day 3** — Transformer block: embeddings, residual, LayerNorm, position-wise FFN;
  positional encodings (sinusoidal → RoPE).
- **Day 4** — Tiny transformer training loop on CUDA; loss goes down; intro mixed precision.
- **Day 5** — Consolidation: tests + profiling; benchmark vs
  `F.scaled_dot_product_attention`.

### Phase 2 — Recommender-system foundations (Days 6–11)
- Data model & synthetic e-commerce generation; sequence datasets.
- Retrieval (two-tower), ranking (MLP), CTR/CVR framing.
- Negative sampling, cold start, exploration.
- Metrics: AUC, GAUC, NDCG, Recall@K, calibration (formalize beyond the Day-1 hit@k).

### Phase 3 — Sequential / transformer-based recommendation (Days 12–16)
- SASRec (causal next-item), BERT4Rec (masked-item / Cloze), BST (rich features).
- Tie the Phase-1 transformer block to recsys objectives.

### Phase 4 — GPU, serving, evaluation, deployment, capstone (Days 17–20)
- KV cache, batching, quantization, inference memory on 16 GB.
- Distributed-training **concepts** (DDP/TP/PP/ZeRO/FSDP) — simulated only.
- Final capstone design doc + Claude/ChatGPT workflow pack.

## Hard rules (both assistants must honor)
- **Manual-first.** The human writes foundational code (attention, transformer, losses,
  metrics, samplers, KV math). Assistants review, hint, quiz, suggest tests — no full
  rewrites unless explicitly requested.
- **Synthetic data only.** No real users/logs/secrets/confidential architecture.
- **Hardware:** single RTX 5070 Ti, 16 GB. No H100/A100/multi-node assumptions.

## Future direction (post-bootcamp — recorded, NOT yet in scope)

> This is a forward-looking note, not a competing plan. The 20-day bootcamp above remains
> the active contract. Do **not** start building the platform until the learning phase
> matures (roughly **after Day 9–11**) and the human explicitly greenlights it. See also
> memory `platform-after-bootcamp`.

Long term, this repo evolves from a manual-first bootcamp into a **compact single-GPU
ML/recsys training playground platform** for reproducible experiments. Target capabilities:
- synthetic e-commerce datasets;
- retrieval → ranking → re-ranking pipelines;
- SASRec / BERT4Rec / BST-style sequence recommenders;
- negative-sampling comparisons;
- AUC / GAUC / NDCG / Recall@K / calibration / ECE;
- train/eval configs;
- per-run artifacts: `metrics.json`, checkpoints, loss curves, `eval_report.md`;
- GPU memory & throughput benchmarks.

**Reference (do not copy):** use **Zerui18/zlab** as a benchmark for experiment-management
ideas, config design, and platform direction. **Differentiation:** don't try to
out-*breadth* zlab — out-**discipline** it, out-**test** it, out-**evaluate** it, and
out-**domain** it for recsys.
