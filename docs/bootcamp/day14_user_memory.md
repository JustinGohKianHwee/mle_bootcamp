# Day 14 — Explicit user memory (Large Memory Network-style)

_Phase 3 (Sequential / transformer-based + LLM-semantic recommendation). Date: 2026-07-09._

Manual-first, synthetic-only. Follows [DAY_TEMPLATE.md](DAY_TEMPLATE.md). A **simplified bootcamp
version**, not a production LMN reproduction.

---

## 1. Goal

Separate a user's timeline into two representations and let the candidate query both:

- **recent history** — short-term / current session intent (small window).
- **older memory** — durable long-term preference (older events before the recent window).
- **candidate item** — queries recent history *and* memory via candidate-conditioned attention.

Then ablate memory to test whether the memory pathway actually changes ranking quality. This is
directly relevant to TikTok/ByteDance-style ranking, where long-term user memory and scalable
user-side representation matter (forward-links to Day-21 UG-Separation caching and the OneTrans
north-star's user-side representation).

## 2. Architecture (text diagram)

```
recent_{item,action,category,brand,price}_ids (B,T)   memory_{...}_ids (B,S)   candidate_{item,category,brand,price}_id (B,)
        |  per-field Embedding (padding_idx=0), summed        |  same embed tables            |  item+cat+brand+price embed (no action)
        v                                                     v                               v
   recent_tokens (B,T,D)  * recent_mask                 memory_tokens (B,S,D) * memory_mask   candidate_repr (B,D)
        |                                                     |                               |
        |   candidate_attention_pool(candidate, recent) ------+-- CandidateMemoryRead(candidate, memory)
        v                                                     v
   recent_repr (B,D)                                     memory_repr (B,D)
        \__________________________  concat  ________________________/
                 [candidate_repr, recent_repr, memory_repr,
                  candidate_repr*recent_repr, candidate_repr*memory_repr]   -> (B, 5D)
                                        |
                                   MLP scorer (5D -> hidden -> 1)
                                        v
                                   logits (B,)   --BCEWithLogits-->  loss
```

Both reads are **dot-product attention with the candidate as the query** over the (recent or
memory) tokens, scaled by `1/sqrt(D)`, masked to real tokens, softmax, weighted sum.

## 3. Recent history vs memory

- Same token construction for both (item+action+category+brand+price embeddings summed into one
  `D`-dim behavior token), but **different roles**: recent = last `recent_window` events (current
  intent); memory = older events before that, capped at `memory_window` (durable preference).
- They are read by **two separate attention heads** and combined late in the scorer, so the model
  can weight short-term vs long-term signal per candidate.
- This mirrors LMN's idea of a durable user memory distinct from the live sequence — here kept
  deliberately simple (raw older events as memory slots, not learned/compressed slots yet).

## 4. Dataset leakage rules

For a candidate event at index `i` (timestamp `t`) in a user's time-ordered timeline:
- `past_events = user_events[:i]`; candidate = `user_events[i]` — **candidate is never in recent or
  memory**.
- `recent_events = past_events[-recent_window:]`; `memory_events = past_events[:-len(recent)]`
  capped to `memory_window` most-recent — recent and memory **do not overlap**.
- Every recent/memory event is asserted **strictly before** the candidate timestamp. Synthetic
  timestamps are a single global monotonic counter, so per-user timestamps are unique and the
  assert never false-fires.
- **Train/eval split is per-user chronological** (earlier candidate indices → train, later → eval),
  so we never train on a user's future and evaluate on their past.

## 5. Masking / PAD handling

- **PAD id = 0**, reserved. Every embedding uses `padding_idx=0` (PAD → zero vector), and behavior
  tokens are additionally multiplied by their mask after summation.
- **ID normalization:** item_id is already 1-based (raw, no shift). Synthetic category/brand/price
  buckets are **0-based → shifted `+1`** to 1..N in the dataset. Actions are mapped to **1..4**
  (already positive, **not** shifted). Candidate fields must be **≥ 1** (validated `allow_zero=False`).
- **Empty memory (cold-ish users) is NaN-safe:** the read computes `has_memory = mask.any()`; for
  users with no valid slot it softmaxes over a temporarily-all-valid mask (finite) and then zeroes
  the attention weights via `torch.where`, giving `memory_repr = 0`. Recent history is never empty
  (candidate index ≥ 1 guarantees ≥1 past event). Masked PAD positions provably do not affect
  outputs (tested).

## 6. Why the candidate queries memory

Ranking is candidate-specific: the same user history is positive for some candidates and negative
for others. A **candidate-conditioned** read lets the model retrieve the *relevant* slice of
long-term preference for the item being scored, instead of collapsing memory into one
candidate-agnostic vector (which mean-pooling would do — the Day-13 washout lesson). The `h*c`
cross terms in the scorer make the interaction explicit.

## 7. Why the memory ablation is needed

Unit tests prove the model *runs*; they don't prove the **memory branch matters**. The ablation
evaluates the *same trained model* with memory ON vs memory zeroed. If AUC and logits don't move,
the branch is dead weight. (Caveat in §10: this is an *input ablation of a memory-trained model*,
not a separately-trained no-memory baseline — §9 adds that.)

## 8. Experiment results

Config unless noted: `n_users=128, n_items=500, n_categories=20, n_brands=50, n_price_buckets=5,
avg_events_per_user=30, dim=32, hidden=64, lr=1e-3, batch=64, epochs=5, holdout=0.25`. AUC is
rank-based on **logits**; loss is `BCEWithLogitsLoss` (no sigmoid before loss). `logit_Δ` =
mean_abs_logit_delta from removing memory. Driver reused the reviewed script's own functions.

### 8a. Seed stability (recent=4, memory=12)

| seed | train | eval | ON loss | ON AUC | OFF loss | OFF AUC | AUC Δ (ON−OFF) | loss Δ (OFF−ON) | logit_Δ |
|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| 0 | 3789 | 1256 | 0.6045 | 0.7409 | 0.6149 | 0.7153 | **+0.0256** | +0.0104 | 0.63 |
| 1 | 3544 | 1178 | 0.5952 | 0.7545 | 0.6063 | 0.7246 | **+0.0299** | +0.0111 | 0.75 |
| 2 | 3540 | 1172 | 0.5929 | 0.7546 | 0.5758 | 0.7493 | **+0.0053** | −0.0170 | 0.79 |
| 3 | 3501 | 1167 | 0.5827 | 0.7648 | 0.6154 | 0.7073 | **+0.0575** | +0.0326 | 0.81 |
| 4 | 3250 | 1081 | 0.5812 | 0.7727 | 0.6053 | 0.7298 | **+0.0429** | +0.0241 | 0.74 |
| **mean** | | | | **0.7575** | | **0.7253** | **+0.0322** | +0.0122 | 0.74 |

Memory ON > OFF in **all 5 seeds**. Lift is noisy (+0.005 … +0.058) but always positive. Loss Δ is
smaller and one seed is negative — see §11.

### 8b. Memory-window sweep (recent=4)

| seed | memory | ON AUC | OFF AUC | AUC Δ | logit_Δ |
|----:|----:|----:|----:|----:|----:|
| 0 | 4  | 0.7356 | 0.7182 | +0.0175 | 0.58 |
| 0 | 8  | 0.7348 | 0.7151 | +0.0197 | 0.59 |
| 0 | 12 | 0.7409 | 0.7153 | +0.0256 | 0.63 |
| 0 | 24 | 0.7533 | 0.7127 | +0.0405 | 0.69 |
| 1 | 4  | 0.7386 | 0.7283 | +0.0103 | 0.66 |
| 1 | 8  | 0.7486 | 0.7229 | +0.0257 | 0.75 |
| 1 | 12 | 0.7545 | 0.7246 | +0.0299 | 0.75 |
| 1 | 24 | 0.7691 | 0.7223 | +0.0469 | 0.82 |

**Monotone:** bigger memory window → bigger lift (more durable signal available). logit_Δ rises too.

### 8c. Recent-window sweep (memory=12, seed 0)

| recent | ON AUC | OFF AUC | AUC Δ |
|----:|----:|----:|----:|
| 2 | 0.7447 | 0.7092 | +0.0355 |
| 4 | 0.7409 | 0.7153 | +0.0256 |
| 8 | 0.7479 | 0.7278 | +0.0200 |

**Inverse:** smaller recent window → bigger memory lift. Memory is **complementary** to recent —
when recent context is thin, memory contributes more marginal signal.

### 8d. Larger data (n_users=256, avg_events=40, recent=4, memory=12, seed 0)

| train | eval | ON AUC | OFF AUC | AUC Δ | logit_Δ |
|----:|----:|----:|----:|----:|----:|
| 9781 | 3253 | 0.7794 | 0.7425 | +0.0369 | 0.76 |

More data → higher absolute AUC and a healthy, stable lift.

> **Low-memory slice was empty in every run** (`low_n = 0`): chronological eval puts all eval
> candidates late in each user's timeline, so they all have full memory. `avg_memory_count ≈
> memory_window` and the "heavy" slice ≈ the whole eval set (heavy AUC Δ ≈ overall AUC Δ). This
> experiment validates **heavy-history / repeat-user** behavior, **not** cold-start / low-memory.

### 8e. Separately-trained no-memory baseline (Task 4)

Stronger than the input ablation: **Model A** is trained with memory and evaluated memory ON;
**Model B** is a *separate* model trained with memory zeroed every batch (consistent train/serve)
and evaluated memory OFF. Same data / split / eval set (rec=4, mem=12).

| seed | A: mem-trained, ON — AUC | B: no-mem-trained — AUC | **fair lift A−B** | (input-ablation lift for reference) |
|----:|----:|----:|----:|----:|
| 0 | 0.7409 (loss 0.6045) | 0.7332 (loss 0.5956) | **+0.0078** | +0.0256 |
| 1 | 0.7545 (loss 0.5952) | 0.7364 (loss 0.5994) | **+0.0182** | +0.0299 |
| 2 | 0.7546 (loss 0.5929) | 0.7378 (loss 0.5890) | **+0.0169** | +0.0053 |
| **mean** | **0.7500** | **0.7358** | **+0.0143** | +0.0203 |

**Two things to read here.** (1) Memory helps even against a properly-trained no-memory model —
the fair lift is **positive in all 3 seeds (~+0.014)**. (2) The **input ablation overstates** the
benefit: Model B (0.7332–0.7378) is clearly stronger than the ablation-OFF numbers (0.7153–0.7246
for seeds 0–1), because a from-scratch no-memory model **compensates by leaning harder on recent
history**, whereas zeroing memory inputs on a memory-trained model does not let it re-learn. So
the honest memory contribution is **smaller than the ablation suggests, but real**.

## 9. Interpretation: AUC vs BCE loss

AUC measures **ranking order** (does the model rank positives above negatives?); BCE measures
**probability quality / calibration**. They can move in opposite directions: memory can sharpen
*ordering* (AUC ↑) while leaving or worsening the *absolute probabilities* (BCE mixed) — e.g.
seed 2 has AUC Δ +0.0053 but loss Δ −0.0170. So the consistent, positive **AUC** lift is the
right headline for a ranking objective; the mixed BCE deltas are expected and not a contradiction.

## 10. Caveats

- **Input ablation, not (only) a trained baseline.** §8a–d ablate a memory-trained model's input.
  §8e adds the stronger separately-trained comparison; treat §8e as the fairer signal.
- **Heavy-history regime only.** The empty low-memory slice means cold-start / new-user behavior is
  untested here.
- **Memory = raw older events, not learned slots.** No compression/learned memory table yet (LMN
  proper compresses lifetime behavior into fixed slots).
- **Small synthetic data, single-seed sweeps for 8b/8c.** Deltas are directionally consistent but
  noisy; not tuned benchmarks.
- **Memory recomputed per example in the dataset** — fine for learning; production would cache a
  user memory keyed by `user_id` (Day-21 UG-Separation).

## 11. Key lessons / misconceptions corrected

- **Embedding summation ≠ integer addition.** I first read `item_id=3 + category_id=3` as `6`.
  Correct: each ID indexes a **separate learned embedding table**, so `item_id=3` and
  `category_id=3` are *different learned vectors*; we sum the **vectors**.
- Summing the 5 field embeddings yields **one D-dimensional behavior-event token**, not a
  5D-dimensional token. (Concatenation + projection would be more expressive but heavier — a
  deliberate simplicity/cost tradeoff.)
- **Candidate attention** compares `candidate_repr` against each recent/memory token via **dot
  product**, so the read is candidate-specific.
- **AUC can improve while BCE worsens** — ordering vs calibration measure different things.
- The **memory ablation proves the pathway affects behavior** (logit_Δ ≈ 0.6–0.8), but **not** that
  memory beats a *separately-trained* no-memory model — hence §8e.

## OneTrans mapping
> North-star anchor — see [../papers/onetrans_master_note.md](../papers/onetrans_master_note.md).
- **Which part of OneTrans?** The **durable user-memory / long-term user-side representation** — a
  distinct token source alongside the live behavior sequence, and (via candidate-conditioned reads)
  an early form of **sequence/feature ↔ candidate cross interaction**.
- **Which failure mode does this help diagnose?** *Representation* bugs (memory tokenization,
  recent/memory split), and — forward to Day 21 — *cache / train-serve mismatch* when the user
  memory is cached and reused.
- **Repo module / toy experiment:** `models/user_memory.py`, `models/user_memory_ranker.py`,
  `scripts/day14_memory_ablation.py`.
- **Ask the team:** how is durable user memory represented and refreshed in a OneTrans-style model,
  and how is train/serve parity kept when it's cached? _(TODO: verify with paper/team.)_

## 12. Deferred / next steps
- Learned/compressed memory slots (LMN proper); memory keyed+cached by `user_id` (Day 21).
- A cold-start / low-memory eval slice (needs a split that surfaces early candidates, or a
  synthetic generator with returning-vs-new users).
- Multi-head / MLP-based (DIN local-activation) reads instead of single dot-product.
- Calibration-aware reporting (per-slice ECE) — Day 22.

## 13. Explain-back answers
1. **Why does the candidate query memory instead of pooling it?** The relevant long-term signal is
   candidate-specific; a candidate-agnostic pool washes it out (Day-13 lesson).
2. **Why no NaN for users with no memory?** `has_memory` gate softmaxes over a temporarily-valid
   mask then zeroes the weights → `memory_repr = 0`.
3. **Why is AUC up but BCE mixed?** AUC = ranking, BCE = calibration; they can diverge.
4. **Why is the input ablation not enough?** It measures whether memory *affects* a memory-trained
   model, not whether memory *beats* a model trained without it (§8e).

## 14. Commit status
Reviewed — **no correctness bugs**; Day-14 tests (51) + full suite (459) green; ablation matrix +
separately-trained baseline recorded. Ready to commit. Suggested message:
`day14: user-memory ranker + candidate memory read + memory ablation`.
