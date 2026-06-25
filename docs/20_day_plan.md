# 20-Day Plan

A focused ramp from transformer fundamentals → sequence recsys → GPU/systems →
distributed concepts → modern model reports + Claude workflow capstone.

**Conventions**
- Each day: read → plan note (`notes/dayNN_*.md`) → implement manually → Claude review →
  test → GPU run (where noted) → commit.
- GPU = single **RTX 5070 Ti (16 GB)**. Scale seq length / batch, not param count.
- Synthetic data only.

---

## Part I — Transformer fundamentals (Days 1–3)

### Day 1 — Attention + e-commerce behavior sequences
- **Paper:** Attention Is All You Need
- **Code:** scaled dot-product attention; causal mask
- **GPU:** CPU first, then move tensors to CUDA and compare timing

### Day 2 — Transformer block from scratch
- **Code:** embeddings, multi-head attention, MLP, residual, LayerNorm
- **GPU:** train a tiny model on CUDA

### Day 3 — RoPE and positional encodings
- **Code:** sinusoidal positions and RoPE
- **GPU:** compare memory and speed across sequence lengths

## Part II — Sequence recommendation (Days 4–9)

### Day 4 — SASRec next-item recommendation
- **Paper:** SASRec
- **Code:** toy next-item recommender
- **GPU:** train on synthetic sessions

### Day 5 — BERT4Rec masked-item modeling
- **Paper:** BERT4Rec
- **Code:** masked item prediction
- **GPU:** compare causal vs masked training speed

### Day 6 — Behavior Sequence Transformer
- **Paper:** BST (Behavior Sequence Transformer)
- **Code:** action / category / brand / price embeddings
- **GPU:** train a feature-rich sequence model

### Day 7 — Retrieval → ranking → re-ranking
- **Code:** two-tower retrieval + MLP/transformer ranker
- **GPU:** benchmark ranking batch sizes

### Day 8 — Metrics: AUC, GAUC, NDCG, calibration
- **Code:** implement metrics manually
- **GPU:** not required

### Day 9 — Negative sampling, cold start, exploration
- **Code:** random negatives vs impression negatives
- **GPU:** train comparison runs

## Part III — GPU & systems (Days 10–14)

### Day 10 — Local GPU setup and memory hierarchy
- **Code:** `gpu_info`, `benchmark_matmul`
- **GPU:** inspect VRAM, utilization, memory allocation

### Day 11 — Tensor Cores and mixed precision
- **Code:** FP32 vs AMP/BF16/FP16 training comparison
- **GPU:** memory and throughput table

### Day 12 — FlashAttention / SDPA
- **Paper:** FlashAttention
- **Code:** naive attention vs `torch.nn.functional.scaled_dot_product_attention`
- **GPU:** sequence-length benchmark

### Day 13 — FlashAttention-3 / hardware-aware kernels
- **Paper:** FlashAttention-3
- **Code:** attention benchmark sweeps
- **GPU:** profile which shapes are fast/slow

### Day 14 — KV cache, GQA/MQA, inference batching
- **Code:** KV-cache memory calculator, batching simulator
- **GPU:** simulate local inference constraints under 16 GB VRAM

## Part IV — Distributed concepts (Days 15–16)

### Day 15 — Distributed training concepts
- **Paper:** Megatron-LM
- **Code:** conceptual tensor splitting and communication diagrams
- **GPU:** single-GPU simulation only

### Day 16 — ZeRO / FSDP / NCCL
- **Paper:** ZeRO
- **Code:** memory budget calculator for 1B / 7B / 70B
- **GPU:** explain what can't be done on one GPU and what can be simulated

## Part V — Modern models & capstone (Days 17–20)

### Day 17 — Qwen3 + DeepSeek-V3
- **Papers:** Qwen3 Technical Report, DeepSeek-V3
- **Code:** architecture comparison table
- **GPU:** optional small-model local inference test if feasible

### Day 18 — DeepSeek-R1 + post-training
- **Papers:** DeepSeek-R1; DPO / RLHF / RLVR overview
- **Code:** tiny DPO-style preference loss
- **GPU:** small preference-training toy example

### Day 19 — Long-context methods
- **Papers:** LongRoPE, MInference, KV-cache optimization
- **Code:** long-context cost calculator
- **GPU:** benchmark sequence-length impact

### Day 20 — Gemini/Gemma/Qwen-Coder + Claude workflow capstone
- **Reports:** Gemini 2.5, Gemma 3, Qwen3-Coder / Qwen3-Omni summaries
- **Code:** no new major code
- **Output:** final capstone design doc + Claude workflow pack

---

## Tracking

| Day | Topic | Note | Code touched | GPU run | Done |
|----:|-------|------|--------------|---------|:----:|
| 1 | Attention + sequences | | | | ☐ |
| 2 | Transformer block | | | | ☐ |
| 3 | RoPE | | | | ☐ |
| 4 | SASRec | | | | ☐ |
| 5 | BERT4Rec | | | | ☐ |
| 6 | BST | | | | ☐ |
| 7 | Retrieval→rank→rerank | | | | ☐ |
| 8 | Metrics | | | | ☐ |
| 9 | Neg sampling / cold start | | | | ☐ |
| 10 | GPU setup / memory | | | | ☐ |
| 11 | Tensor Cores / mixed precision | | | | ☐ |
| 12 | FlashAttention / SDPA | | | | ☐ |
| 13 | FlashAttention-3 | | | | ☐ |
| 14 | KV cache / batching | | | | ☐ |
| 15 | Distributed concepts | | | | ☐ |
| 16 | ZeRO / FSDP / NCCL | | | | ☐ |
| 17 | Qwen3 / DeepSeek-V3 | | | | ☐ |
| 18 | DeepSeek-R1 / post-training | | | | ☐ |
| 19 | Long context | | | | ☐ |
| 20 | Capstone | | | | ☐ |
