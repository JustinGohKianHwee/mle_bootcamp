# Canonical Bootcamp Roadmap

> **This is the single source of truth** for both Claude and ChatGPT. If anything
> conflicts with `docs/20_day_plan.md`, **this file wins** (the older plan is superseded;
> see [STATE.md](STATE.md)).

**23-day** private bootcamp (20 core + **3 added on the Day-10A coverage review**: content-to-
commerce **intent mining**, **generative retrieval / semantic IDs**, and a dedicated
**mixed-precision GPU** day) to prepare for a ByteDance/TikTok-style recommendation /
ML-engineering role. **Manual-first**, synthetic data only, single RTX 5070 Ti (16 GB).

## Phase boundaries (the firm sync points)

| Phase | Days | Theme |
|------:|:----:|-------|
| 1 | **1–5** | Transformer + PyTorch foundations |
| 2 | **6–11** | Recommender-system foundations |
| 3 | **12–18** | Sequential / transformer-based + LLM-semantic recommendation |
| 4 | **19–23** | GPU, serving, calibration, evaluation, capstone |

> **Phase-range revision (Day-10A review, 2026-07-06):** phase *themes* are unchanged, but
> Phase 3 extended 12–16 → **12–18** and Phase 4 17–20 → **19–23** to (a) add generative
> retrieval / semantic IDs and content-to-commerce intent as their own days, and (b) give
> mixed precision its own GPU day. See "Coverage decision" note at the bottom.

## OneTrans north-star framing

_Added 2026-07-09. Docs/framing only — no day contents rewritten below yet; see the proposal._

- **This roadmap remains the single source of truth.** OneTrans framing does **not** override
  any day, phase boundary, or the manual-first / synthetic-only / 16 GB rules.
- **OneTrans is now the personally/team-relevant north-star model** (repo owner's internship
  team + expected FT team). See [../papers/onetrans_master_note.md](../papers/onetrans_master_note.md).
- **Every remaining day should include a OneTrans mapping** (added to
  [DAY_TEMPLATE.md](DAY_TEMPLATE.md)): which OneTrans part the concept explains, which
  adaptation/debugging failure mode it helps diagnose, which repo module connects, and what to
  ask the team.
- **Goal is intuition, not reproduction.** We are **not** reproducing production OneTrans (a 16 GB
  toy cannot, and claiming so would be dishonest). The goal is fluency at **adapting/debugging
  OneTrans-style unified rankers**.
- **The capstone (Day 23) should become a toy _OneTrans-lite_ design + debugging playground** —
  a small unified sequence-token + feature-token transformer to *exercise the debugging
  checklist* and measure offline + latency/memory tradeoffs. Design/debugging, not production.

### Recommendation: **light restructuring (Option B)** — preserve the track, re-anchor 4 days

Rationale: the roadmap is already OneTrans-shaped (sequence Days 12–14; feature interaction
Day 19; user-side cache Day 21; calibration/GMV Day 22). The one gap vs OneTrans is that its
thesis is **unification**, yet the plan currently keeps sequence modeling and feature interaction
as **separate** days — the exact pooled-vector pipeline OneTrans replaces. So instead of a pure
mapping overlay (Option A, too passive) or a OneTrans-only sprint (Option C — loses the
comparative grounding, breadth, and manual-first pacing, and invites over-claiming), we keep the
track and add a **sequence–feature cross-interaction / unification through-line** plus 4 targeted
reframes.

**Proposed day-description changes (apply on approval; not yet applied):**
- **Day 14 (User memory / LMN):** add framing that user memory is a **durable-preference token /
  user-side representation** feeding a unified backbone (and a cache-reuse source, forward-linking
  Day 21) — vs a bolt-on memory beside a pooled vector.
- **Day 19 (RankMixer / feature interaction):** the pivot. Reframe as the **feature-interaction
  half of OneTrans** and explicitly pose the unification question — _what if feature tokens and
  sequence tokens shared one Transformer with cross-attention?_ Add a small "unified vs separate"
  comparison (toy: sequence tokens + feature tokens in one block) as the OneTrans intuition core.
- **Day 21 (UG-Separation serving):** add OneTrans's **user-side KV/cache reuse + p99 + sequence-
  shrinking/pyramid-compression** systems pillar; connect the staleness knob to train/serve skew.
- **Day 23 (Capstone):** becomes the **OneTrans-lite** design + debugging-playground capstone
  (unify the pieces built across Phase 3–4; run the debugging checklist; report offline + latency/
  memory). Do **not** build the production platform.

**Kept as supporting background (mapped, not re-centered):** Day 15 (multimodal offline features),
Day 16 (intent features), Day 17 (semantic IDs / generative **retrieval** — a different family
from OneTrans **ranking**; keep as comparison), Day 18 (data discipline), Day 20 (mixed precision —
systems enabler), Day 22 (calibration discipline).

**Already contributes (done):** Day 13 `candidate_attention_pool` is the first partial
**sequence-feature cross-interaction** primitive; Day-13 compression is the **sequence-shrinking**
intuition.

> Anything OneTrans-architecture-specific in the note/mapping that isn't public is marked
> **TODO: verify with paper/team** — do not invent internals.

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
Done: **Day 6** synthetic e-commerce data; **Day 7** retrieval→ranking→rerank funnel;
**Day 8** metrics (AUC/GAUC/NDCG/Recall@K/calibration/ECE); **Day 9** negative sampling +
cold start + exploration; **Day 10A** backtest debugging harness (slice metrics + diagnosis).
Remaining: **Day 10B**, **Day 11** (below).

---

## Explicit day-by-day plan (Days 10B–23)

> **Grounding:** repo state + canonical phase boundaries + the two repo PDFs
> (`docs/llm_recsys_tiktok_shop_deep_study_guide.pdf`,
> `docs/Latest LLM Research for TikTok Shop Recommendation Engineering.pdf`). This section is
> the **detailed working plan** and supersedes the old Phase-2/3/4 bullet summaries. Phase
> boundaries above remain the contract; day contents may shift within a phase but must stay
> this concrete (no vague "Day N — serving" rows). Hardware: single RTX 5070 Ti, 16 GB,
> synthetic data only. Don't pull AMP/Tensor-Cores/FlashAttention/KV-cache/distributed
> earlier than their assigned days.

### Day 10B — Sparse-feedback integration + GPU-aware training run
- **Objective:** end-to-end experiment — train one tiny CTR scorer twice (random negatives vs
  impression negatives), evaluate with Day-8 metrics, emit `PredictionRow`s, run them through
  the Day-10A slice harness, apply Day-9 cold-start fallback + exploration rerank, and record
  GPU stats.
- **Anchors:** DataComp-LM (negative/data mixture as a lever); study guide ch.16 (fork debug).
- **Code:** `scripts/run_day10b_sparse_feedback.py`; a small training loop reusing
  `RankerMLP`, `sampling/`, `cold_start/`, `reranking/`, `metrics/`, `debugging/`.
- **Tests/profiling:** loss-decreases + finite smoke test; record `device`, wall-clock,
  `torch.cuda.memory_allocated/reserved`; optional batch-size sweep table.
- **Metrics to inspect:** global AUC/uAUC + **per-slice** AUC (history, item_age,
  negative_source), regression table random-vs-impression.
- **Failure modes:** train/serve negative mismatch; sparse-user & cold-item regressions
  hidden by global AUC; OOM at large batch.
- **TikTok relevance:** sparse feedback + hard negatives are the core of feed/Shop ranking.
- **Manual-first:** training loop, sampler wiring, metric reads, GPU-memory reasoning.
- **Claude/scaffold:** run script IO, `metrics.json`/`slice_metrics.json`/`eval_report.md`
  emission, comparison table.
- **Deferred:** AMP/bf16, torch.compile, multi-epoch tuning, uAUC-per-slice.

### Day 11 — Experiment workflow consolidation + Phase 2 closeout
- **Objective:** turn Day-10B's ad-hoc run into a repeatable **run-folder** workflow; close
  Phase 2; light structure review toward the future platform (learning-first, not a platform).
- **Anchors:** DataComp-LM (reproducible experiment discipline); study guide ch.19 (repo
  experiments).
- **Code:** `run(config)` helper writing `outputs/<run_id>/{config.json, metrics.json,
  slice_metrics.json, eval_report.md}`; `scripts/compare_runs.py`.
- **Tests/profiling:** run-folder IO tests; deterministic report; compare_runs on two runs.
- **Metrics:** cross-run global + slice deltas (reuse Day-10A comparison).
- **Failure modes:** irreproducible runs, config drift, silent metric changes.
- **TikTok relevance:** offline experiment hygiene before online A/B.
- **Manual-first:** decide what defines a "run" + metric contract.
- **Claude/scaffold:** config schema, run-folder IO, compare_runs, cleanup/refactor.
- **Deferred:** dashboards/servers/queues (post-bootcamp); true config framework (Hydra).

### Day 12 — BERT4Rec masked-item (Cloze) sequence model
- **Objective:** implement the masked-item objective (fills the `MaskedItemDataset` stub);
  contrast bidirectional Cloze vs Day-3/4 causal next-item.
- **Anchors:** BERT4Rec; OneRec/HSTU (study guide ch.11) as generative-rec context.
- **Code:** `data/sequence_dataset.py::MaskedItemDataset`; a masked-LM head reusing the
  Phase-1 transformer block (no causal mask).
- **Tests/profiling:** masking ratio correctness, no future-leak semantics for Cloze,
  loss-decreases on CUDA; tiny train time/memory.
- **Metrics:** masked-item Recall@K/NDCG@K vs causal next-item on the same synthetic sessions.
- **Failure modes:** mask/label misalignment, train/eval masking mismatch, padding leakage.
- **TikTok relevance:** bidirectional context for session/feed modeling.
- **Manual-first:** masking strategy, loss, head, train/eval parity.
- **Claude/scaffold:** dataset tests, eval harness wiring.
- **Deferred:** long-history scaling (Day 13), user memory (Day 14).

### Day 13 — BST-style rich features + LONGER-style long history
- **Objective:** feature-rich behavior-sequence transformer (action/category/brand/price),
  then stress **long user histories** and truncation/recency behavior.
- **Anchors:** BST; **LONGER** (ByteDance long-sequence transformer, study guide ch.6).
- **Code:** feature embeddings summed into sequence tokens; a long-history variant + truncation
  policy; reuse Phase-1 block.
- **Tests/profiling:** shape/feature-fusion tests; seq-length sweep (128→…) time & memory on
  16 GB; where it OOMs.
- **Metrics:** AUC/NDCG overall **and on `history=heavy`** (Day-10A slice) vs sequence length.
- **Failure modes:** truncation dropping signal, padding-mask bugs, memory blow-up at long T.
- **TikTok relevance:** long-history modeling is a first-order Shop/feed lever.
- **Manual-first:** feature fusion, truncation/recency, memory reasoning.
- **Claude/scaffold:** benchmark harness, slice reports.
- **Deferred:** FlashAttention/AMP (Day 17), explicit user memory (Day 14).

### Day 14 — User memory / long-term preference (Large Memory Network)
- **Objective:** a compact **user-memory** module (long-term preference vector/slots) on top
  of the sequence encoder; measure lift on heavy-history + returning users.
- **Anchors:** **Large Memory Network** (Douyin user memory, study guide ch.9); LONGER.
- **Code:** `models/` user-memory read/write module; integrate with Day-13 encoder.
- **Tests/profiling:** memory read/write shape + determinism tests; memory footprint of the
  memory table on 16 GB.
- **Metrics:** AUC/NDCG on `history=heavy` and repeat-user slices vs no-memory baseline;
  memory-size ablation.
- **Failure modes:** stale memory, memory-capacity/latency tradeoff, train/serve memory skew.
- **TikTok relevance:** long-term preference + user memory drive retention.
- **Manual-first:** memory module math, capacity reasoning.
- **Claude/scaffold:** ablation runner, slice comparison.
- **Deferred:** serving-side caching of user compute (Day 18 UG-Separation).

### Day 15 — Multimodal + item-item (I2I) cold-start features (LEMUR, ItemRAG, LLM-I2I)
- **Objective:** synthetic **offline** multimodal/semantic item features + an **item-item
  similarity graph** feeding the ranker to fix cold-start/long-tail items. LLMs/multimodal as
  **offline feature generators, not online rankers**.
- **Anchors:** **LEMUR**/Gemma 3 (multimodal, ch.10); **ItemRAG**/**LLM-I2I** (item graphs /
  long-tail, ch.13).
- **Code:** synthetic item-embedding generator + I2I neighbor/graph fallback in a features module.
- **Tests/profiling:** deterministic embedding tests; I2I neighbor correctness.
- **Metrics:** AUC/Recall on `item_age=new` + long-tail slices vs ID-only baseline.
- **Failure modes:** semantic-feature label leakage; offline/online feature skew; treating LLM
  as an online ranker (explicitly avoided).
- **TikTok relevance:** cold-start + long-tail item discovery.
- **Manual-first:** feature design, leakage reasoning, I2I fallback.
- **Claude/scaffold:** embedding/graph IO, slice eval.
- **Deferred:** real multimodal models; intent mining (Day 16).

### Day 16 — Content-to-commerce intent mining (AIR, RecGPT) — **[ADDED]**
- **Objective:** derive **intent** signals (content→purchase intent) as offline features and
  bias candidates toward intent-matched Shop items. Distinct from Day-15 similarity features.
- **Anchors:** **AIR** (Atomic Intent Reasoning, ch.12); **RecGPT / RecGPT-V2 / RecGPT-Mobile**.
- **Code:** synthetic intent-tag generator + intent-conditioned candidate boosting into the
  Day-9 exploration/rerank stage.
- **Tests/profiling:** deterministic intent assignment; intent boost changes ranking as expected.
- **Metrics:** AUC/NDCG on intent-matched slices; a content→commerce conversion proxy (CVR-like).
- **Failure modes:** intent leaking from labels; intent inflating CTR but not CVR; intent drift.
- **TikTok relevance:** **content-to-commerce intent is the defining TikTok Shop mechanism.**
- **Manual-first:** intent feature design, leakage discipline, CTR-vs-CVR reasoning.
- **Claude/scaffold:** intent-generator IO, slice eval.
- **Deferred:** real online LLM intent extraction.

### Day 17 — Generative retrieval + semantic IDs (OneRec, HSTU, PinRec) — **[ADDED]**
- **Objective:** build **semantic item IDs** (quantized/hierarchical codes over item
  embeddings) and a **toy generative-retrieval** head that decodes the next item as a sequence
  of semantic-ID tokens; contrast with Day-7 two-tower dot-product retrieval.
- **Anchors:** **OneRec** (ByteDance), **HSTU**, **PinRec** (ch.11).
- **Code:** semantic-ID codebook builder (k-means / residual quantization on synthetic item
  embeddings) + a generative decoder reusing the Phase-1 transformer block.
- **Tests/profiling:** codebook determinism + collision handling; generative-decode shapes;
  Recall@K vs two-tower; decode time/memory on 16 GB.
- **Metrics:** Recall@K/NDCG generative vs two-tower; codebook usage/coverage; decode latency.
- **Failure modes:** semantic-ID collisions, decoding exposure bias, train/serve decode mismatch.
- **TikTok relevance:** generative retrieval + semantic IDs is a **first-order ByteDance
  direction** (OneRec is production).
- **Manual-first:** semantic-ID construction, decoder objective, retrieval reasoning.
- **Claude/scaffold:** codebook IO, eval harness, comparison tables.
- **Deferred:** large-scale generative serving; beam-search tuning.

### Day 18 — Data curation & Phase-3 closeout (DataComp-LM lens)
- **Objective:** treat **data mixture / filtering / dedup / leakage** as a first-class lever on
  the synthetic corpus; connect data quality to per-slice metrics; close Phase 3.
- **Anchors:** **DataComp-LM** (ch.4).
- **Code:** dedup + leakage-check + mixture-reweighting utilities over synthetic sessions;
  a "clean vs dirty" data comparison run.
- **Tests/profiling:** dedup correctness, time-order leakage detector tests.
- **Metrics:** slice metrics under clean vs leaky/duplicated data (where global hides it).
- **Failure modes:** train/test leakage, dedup removing signal, mixture over-tilting a slice.
- **TikTok relevance:** data quality often beats model changes for CTR/CVR.
- **Manual-first:** leakage reasoning, dedup logic, split discipline.
- **Claude/scaffold:** utilities, comparison runner, Phase-3 consolidation doc.
- **Deferred:** real-scale curation.

### Day 19 — RankMixer / GPU-era ranking + feature interaction (DeepSeek-V3 MoE concept)
- **Objective:** richer **feature-interaction** ranking head (RankMixer-style token-mixing /
  MoE-lite gating), capacity vs latency; DeepSeek-V3 MoE/MLA as a **capacity concept** (not a
  full impl). *(Mixed precision moved to its own Day 20.)*
- **Anchors:** **RankMixer** (ch.7); **DeepSeek-V3** (ch.2, concept).
- **Code:** feature-interaction ranker head; optional MoE-lite gating toy.
- **Tests/profiling:** shape/parity tests; params & throughput vs the Day-7 MLP baseline.
- **Metrics:** AUC vs MLP baseline; ms/step; peak memory; **which slices capacity helps**.
- **Failure modes:** capacity-vs-latency, segment overfit, MoE load imbalance (concept).
- **TikTok relevance:** ranking capacity under GPU/latency budgets.
- **Manual-first:** model/loss, feature-interaction reasoning.
- **Claude/scaffold:** benchmark harness, tables.
- **Deferred:** mixed precision (Day 20), FlashAttention kernels, multi-GPU.

### Day 20 — Mixed precision & GPU efficiency (AMP / BF16 / Tensor Cores) — **[ADDED]**
- **Objective:** the dedicated GPU-precision day — FP32 vs **AMP/BF16** training, Tensor-Core
  utilization, throughput/memory tradeoffs on the RTX 5070 Ti, and numerical stability.
- **Anchors:** **DeepSeek-V3** (bf16/fp8 training notes, concept); research brief efficiency
  section.
- **Code:** an AMP/bf16 training path on the Day-19 ranker (and/or the Phase-1 transformer).
- **Tests/profiling:** AMP parity (finite / close to fp32); **FP32-vs-BF16 throughput +
  memory + examples/s** table.
- **Metrics:** AUC parity FP32 vs BF16; ms/step; peak memory; speedup.
- **Failure modes:** BF16/FP16 NaNs/overflow, loss-scaler issues, silent precision drift.
- **TikTok relevance:** precision is the main lever for throughput/cost on a fixed GPU budget.
- **Manual-first:** precision/stability reasoning, memory math.
- **Claude/scaffold:** benchmark harness, results tables.
- **Deferred:** FP8, FlashAttention kernels, multi-GPU.

### Day 21 — UG-Separation serving + train/serve mismatch + caching (KV/vLLM concepts)
- **Objective:** separate reusable **user-side compute** from item-side scoring; simulate
  cached user encoder vs pairwise recompute; quantify staleness/latency/memory. Introduce
  KV-cache / paged-attention concepts (vLLM/FlashInfer) at the level a 16 GB card allows.
- **Anchors:** **UG-Separation** (ch.8); **vLLM/FlashInfer** (serving).
- **Code:** `serving/` sim: precompute+cache user encoder, score candidates; a staleness knob.
- **Tests/profiling:** cache-hit correctness; top-K overlap cached vs recomputed; latency &
  memory of both paths.
- **Metrics:** **top-K overlap, AUC/uAUC/NDCG cached vs fresh, latency, memory, cache
  staleness** curve.
- **Failure modes:** train/serve mismatch, stale-cache quality loss, memory vs latency tradeoff.
- **TikTok relevance:** user-side caching is how large user models stay servable.
- **Manual-first:** caching/staleness reasoning, latency/memory math.
- **Claude/scaffold:** serving-sim harness, overlap/latency tables.
- **Deferred:** real inference server, distributed serving.

### Day 22 — Calibration & reward/objective tradeoffs (pCTR/pCVR/GMV; DPO/DCPO/R1)
- **Objective:** multi-task CTR/CVR + **calibration** (reliability, ECE per slice) and how
  reward/preference objectives shift calibration; connect to GMV.
- **Anchors:** **DPO / DCPO / DeepSeek-R1** (ch.3); calibration chapters.
- **Code:** CVR head + multi-task loss; per-slice ECE/reliability in the report; a tiny
  DPO-style preference-loss toy (`losses.dpo_preference_loss`).
- **Tests/profiling:** ECE correctness per slice; multi-task loss shape; DPO-loss sign/stability.
- **Metrics:** pCTR/pCVR **calibration/ECE overall and on `price_bucket=high`**; AUC vs
  calibration tradeoff.
- **Failure modes:** good AUC / bad calibration, GMV miscalibration on high-price, reward
  hacking.
- **TikTok relevance:** calibrated pCTR·pCVR·price drives ranking/bidding/GMV.
- **Manual-first:** calibration reasoning, multi-task loss, DPO math.
- **Claude/scaffold:** ECE-per-slice reporting, plots.
- **Deferred:** full RLHF/RLVR pipelines.

### Day 23 — Capstone: end-to-end design doc + boss briefing + platform bridge
- **Objective:** synthesize the bootcamp into a TikTok-Shop-relevant design doc + a
  **boss-facing briefing** (fold in the boss-fluency **reading radar** below); map to the
  future single-GPU platform (do **not** build it).
- **Anchors:** study guide ch.15 (sprint), ch.17 (boss briefing), ch.20 ("why would this
  work?"); research brief exec summary; **fluency-only:** Qwen3 (adaptive compute), DeepSeek-V3
  MoE internals, vLLM/FlashInfer kernels, 128K→4M long context, Gemma 3 — **concept only**.
- **Code:** none major; a capstone `run` exercising data→train→slice-eval→report end to end.
- **Tests/profiling:** full-suite green; capstone run produces a complete run-folder.
- **Metrics:** the full offline panel (global + slice AUC/uAUC/NDCG/Recall@K/ECE).
- **Failure modes:** offline↔online gap; over-claiming from offline metrics.
- **TikTok relevance:** the whole stack — content-to-commerce, long history, cold start,
  generative retrieval, calibration, serving cost, LLM-as-offline-feature.
- **Manual-first:** the design narrative + tradeoff reasoning.
- **Claude/scaffold:** capstone doc, workflow pack, platform-bridge notes (see "Future
  direction").
- **Deferred:** the platform build itself (post-bootcamp; memory `platform-after-bootcamp`).

## Coverage decision (Day-10A review, 2026-07-06)

Extended 20 → **23 days** (Option C + D), grounded in the two repo PDFs, **objective-** not
paper-count-driven:
- **Added Day 16** (content-to-commerce intent, AIR/RecGPT) — split from the overloaded old
  Day 15; intent is a core Shop mechanism that was only folded in.
- **Added Day 17** (generative retrieval + semantic IDs, OneRec/HSTU/PinRec) — was a mention
  only; it's a first-order ByteDance direction.
- **Added Day 20** (mixed precision / GPU efficiency) — split from the overloaded old Day 17
  so both the ranking architecture and AMP/BF16 get real room.
- **Boss-fluency-only, NO implementation day** (post-bootcamp reading radar + Day-23 briefing):
  Qwen3 adaptive compute, DeepSeek-V3 MoE internals, vLLM/FlashInfer kernels, 128K→4M long
  context, Gemma 3 multimodal, agentic system cards.
- Kept as concept (not new days): vLLM/FlashInfer (in Day 21), DeepSeek-V3 MoE (in Day 19).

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
