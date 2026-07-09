# OneTrans Master Note

> **North-star model for the back half of this bootcamp.** OneTrans =
> _"OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in
> Industrial Recommender"_ (ByteDance).
>
> **Sourcing discipline:** this note uses (a) the high-level working context the repo owner
> provided, (b) general, publicly-known transformer-ranker concepts, and (c) the existing repo.
> It deliberately does **not** invent paper internals or any private/internal details.
> Anything architecture-specific that isn't nailed down is marked **TODO: verify with
> paper/team**. This is a *mental-model + mapping* doc, not a claim to have reproduced OneTrans.
> Detailed per-paper reading notes (2-sentence core idea, architecture sketch, one limitation)
> still belong in `notes/papers/` per [paper_reading_plan.md](../paper_reading_plan.md).

---

## Why this matters personally

- OneTrans is directly related to the team the repo owner interned with and expects to return
  to full-time; the internship work involved researching/adapting models in this architecture
  direction.
- The internship mentor (Haolei) was involved with this work/team. (Context only — no private
  details recorded here.)
- Practical consequence for prep: the goal is **not** generic paper reading. It is to become
  fluent at **understanding, adapting, and debugging OneTrans-style unified rankers** — the
  actual day-to-day skill on that team.
- Framing rule for the rest of the bootcamp: for each remaining concept, ask _"how does this
  help me understand, adapt, debug, or improve a OneTrans-style model?"_

## Problem OneTrans solves

Industrial ranking has historically split two things into separate modules:

1. **User behavior sequence modeling** — a sequence encoder (SASRec/BERT4Rec/BST/DIN-style)
   turns the user's history into a representation.
2. **Non-sequential feature interaction** — a feature-crossing ranker (DCN/DeepFM/RankMixer-
   style) crosses user/item/context features into a CTR/CVR score.

The classic pipeline is **"sequence encoder → pooled user vector → concatenate with features →
feature-crossing MLP."** The pooling step is a bottleneck: the sequence is compressed into one
vector *before* it can interact with the non-sequential features, so **sequence ↔ feature cross
interactions are lost or only crudely approximated**.

OneTrans's core idea: **use one Transformer backbone over a unified token set** so that
behavior-sequence tokens and non-sequential feature tokens can attend to each other directly —
sequence modeling, feature interaction, and **sequence-feature cross interaction** happen in the
same attention stack instead of in siloed stages.

> The important production insight is **model-systems co-design**, not "just use a Transformer."
> A unified backbone is more expressive but more expensive, so the architecture is designed
> alongside the serving constraints (compression, cache reuse, efficient attention, latency).

## Architecture mental model

Think of the input to one shared Transformer as a **heterogeneous token sequence**:

- **Behavior-sequence tokens** — one token per past event, each a *fusion* of item + side
  features (action, category, brand, price, time), exactly the BST-style token this repo builds
  in `rich_sequence_dataset.py` / `bst.py`.
- **Non-sequential feature tokens** — user profile, context (time/device/geo), candidate item,
  and cross features, each tokenized into the same embedding space.
- **Unified interaction** — self-attention over the concatenation lets:
  - sequence tokens attend to each other (sequence modeling),
  - feature tokens attend to each other (feature interaction),
  - **sequence tokens ↔ feature tokens attend (cross interaction)** — the part the pooled-vector
    pipeline cannot do well.

Contrast with the pipeline this repo already built (the baseline OneTrans improves on):

```
Day-13 baseline (separate):
  history tokens --[transformer]--> pooled vector --concat[h, cand, h*cand]--> MLP -> score
                                    ^ pooling bottleneck: sequence is squashed before crossing

OneTrans (unified):
  [seq tokens | feature tokens | candidate token] --[one transformer]--> readout -> score
                                    ^ sequence & features cross *inside* attention
```

> The repo's Day-13 `candidate_attention_pool` (candidate as attention query over history) is a
> **first, partial step** toward sequence-feature cross interaction: it lets the candidate
> feature attend into the sequence. OneTrans generalizes this to *all* feature tokens ↔ all
> sequence tokens in a shared stack. **TODO: verify with paper/team** the exact tokenization,
> position/segment scheme, and how the candidate/target is injected.

## Production / systems mental model

A unified backbone over (long sequence + many feature tokens) is **quadratic in total token
count**, so naive unification is too expensive for online ranking. The systems co-design levers:

- **Pyramid compression / sequence shrinking** — progressively reduce the number of sequence
  tokens through the depth of the network (coarser representations deeper), so cross interaction
  stays affordable. Ties to this repo's Day-13 **compression** work (summary token / older-history
  shrinking). **TODO: verify with paper/team** the exact shrinking schedule/mechanism.
- **User-side KV / cache reuse** — the user-side representation (history + user features) is
  expensive but changes slowly and is shared across all candidate items in a request; cache and
  reuse it, recompute only the item-dependent part. This is the Day-21 **UG-Separation** idea.
  **TODO: verify with paper/team** what exactly is cached and its freshness policy.
- **Efficient attention (FlashAttention) / mixed precision (BF16/FP16) / recomputation** —
  standard throughput/memory levers so the unified stack fits latency+memory budgets. Days
  20 (AMP/BF16) and 21 (efficient-attention concepts) in this repo.
- **p99 latency, not just mean** — ranking must return within a tight budget for (nearly) every
  request; tail latency governs feasibility. A model that is faster on average but has a bad p99
  can be un-shippable.
- **Train/serve consistency** — caching, compression, and precision each introduce a risk that
  the served computation differs from training (stale cache, shrink applied differently,
  precision drift). Train/serve skew is a first-class failure mode.

## Evaluation mental model

Offline metrics are necessary but **not sufficient** — the north star is online business impact.

- **Offline:** AUC, **uAUC / GAUC** (per-user grouping — this repo's `metrics/auc.py`),
  NDCG/Recall@K, **calibration / ECE** (per slice), plus **latency and memory** as first-class
  numbers.
- **Online:** **CTR, CVR, GMV** (and order/retention), measured via A/B — the metrics that
  actually decide a launch.
- **Slice / segment metrics:** heavy vs sparse users, mature vs cold-start items,
  high vs low price — a global AUC win that regresses a key slice is often a **net loss**
  (this repo's Day-10A slice-debugging harness is exactly this discipline).
- **Offline↔online gap:** treat offline AUC as a *screen*, not a verdict; calibrated
  pCTR·pCVR·price is what connects a model to **GMV** and bidding.

## Debugging checklist for failed OneTrans adaptations

When a OneTrans variant regresses, localize *where* before *why*:

- **Representation:** did the change alter the **sequence** representation (tokenization,
  ordering, positions, truncation)?
- **Feature interaction:** did it change **non-sequential feature** crossing (which features are
  tokens, how they attend)?
- **Cross interaction:** did it change **sequence ↔ feature** cross attention (the OneTrans
  differentiator)?
- **Compression:** did it change **sequence-shrinking / pyramid compression** behavior (dropping
  signal, or shrinking at the wrong depth)?
- **Cache / serve:** did it create a **cache or train/serve mismatch** (stale user KV, compression
  applied differently online, precision drift)?
- **Slice regression:** did it help **global AUC but hurt a key slice** (sparse users, cold items,
  high price)?
- **Calibration:** did it worsen **pCTR / pCVR / GMV calibration** even if ranking AUC held?
- **Systems:** did **latency / p99 / memory** regress past budget?
- **Population skew:** did it help **heavy users but hurt sparse users**, or **mature items but
  hurt cold-start** items?

> Rule of thumb: a "representation" bug moves offline AUC on a slice; a "serving" bug moves the
> online↔offline gap without moving offline AUC. Distinguishing the two is the core skill.

## Mapping table

| OneTrans concept | Bootcamp day / topic | Existing / planned repo module | Why it matters |
|---|---|---|---|
| Sequence tokens / behavior history | Day 12–13 (BERT4Rec, BST) ✅ | `data/sequence_dataset.py`, `data/rich_sequence_dataset.py`, `models/bst.py` | The sequence half of the unified backbone |
| Feature tokens / rich item-user-context features | Day 13 (feature fusion) ✅, Day 19 (RankMixer) | `data/rich_sequence_dataset.py`; planned feature-interaction head | The non-sequential half that OneTrans fuses in |
| Sequence–feature **cross** interaction | Day 13 candidate-attention ✅ (partial), Day 19 + unification | `models/bst.py::candidate_attention_pool`; planned unified block | **The OneTrans differentiator** vs pooled-vector pipeline |
| Long history / compression (shrinking) | Day 13 (LONGER) ✅ | `data/long_history.py`, `data/long_history_dataset.py` | Pyramid-compression / sequence-shrinking intuition |
| User memory (durable preference) | Day 14 (Large Memory Network) | planned `models/` user-memory | Long-term preference token(s) + cache-reuse source |
| Multimodal item features | Day 15 (LEMUR, ItemRAG) | planned features module | Offline feature tokens (cold-start), not online ranker |
| Content-to-commerce intent | Day 16 (AIR, RecGPT) | planned intent generator | Intent feature tokens; CTR-vs-CVR reasoning |
| Semantic IDs / generative retrieval | Day 17 (OneRec, HSTU) | planned codebook + decoder | Adjacent ByteDance direction (**retrieval**, not ranking) |
| Feature-interaction ranking | Day 19 (RankMixer) | planned RankMixer head | The feature-cross capacity OneTrans unifies |
| User-side cache / serving | Day 21 (UG-Separation, KV/vLLM) | planned `serving/` sim | User KV reuse + p99 feasibility |
| Calibration / GMV | Day 22 (pCTR/pCVR, DPO) | planned CVR head + per-slice ECE | Connects the model to online GMV/bidding |
| Data curation / leakage | Day 18 (DataComp-LM) | planned dedup/leakage utils | Data quality + train/serve/eval discipline |

## Questions for Haolei / team

(Thoughtful, non-sensitive — to sharpen judgment on return, not to extract internals.)

- Which OneTrans **adaptation failure modes** are most common in practice — representation,
  cross-interaction, compression, or serving/cache?
- How does the team distinguish a **representation failure** from a **serving / train-serve
  mismatch** when a variant regresses?
- Which **slices** matter most when a OneTrans variant regresses (sparse users, cold items,
  high-price, new content)?
- How much should I weight **offline AUC / uAUC** vs **online GMV / order** metrics when
  screening ideas?
- Where is the current **biggest bottleneck** — sequence length, feature interaction, cache
  freshness, latency/p99, or calibration?
- How is **sequence-feature cross interaction** actually realized (segment embeddings, attention
  masking between token types, a specific fusion block)? _(maps to a TODO above)_
- What does **pyramid compression / sequence shrinking** look like in production — fixed schedule
  vs learned, and how is train/serve parity kept? _(maps to a TODO above)_

## Open TODOs (verify with paper/team; do not guess)

- Exact **tokenization** of feature tokens vs sequence tokens and the segment/position scheme.
- The **sequence-shrinking / pyramid compression** mechanism and schedule.
- What is cached in **user-side KV reuse** and the **freshness/staleness** policy.
- How the **candidate/target** is injected into the unified stack.
- Any reported **online CTR/CVR/GMV** and **latency** numbers (cite the paper; don't paraphrase
  from memory).
