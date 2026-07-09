# Day 13 — BST-style rich behavior features + LONGER-style long history

_Phase 3 (Sequential / transformer-based + LLM-semantic recommendation). Date: 2026-07-09._

Manual-first, synthetic-only. Follows [DAY_TEMPLATE.md](DAY_TEMPLATE.md).

---

## 1. Objective

Build a **feature-rich fixed-history ranking model** (BST-style) and use it to probe the
**LONGER** question: is longer raw user history worth its cost, and can a cheap **compressed
older-history summary** recover long-term signal that a short recent window misses?

Concretely:
- Rich behavior tokens: item / action / category / brand / price_bucket per event.
- Recent-window sequence-length sweep (raw recent-only).
- A compressed older-history summary-token dataset.
- Compare **recent-only**, **raw long-history**, and **compressed older + recent** on
  quality (AUC), GPU memory, and wall-clock.

## 2. Fixed-history ranking vs next-item prediction (the core distinction)

Day 12 (BERT4Rec) and Day 4 (SASRec) are **sequence prediction**: predict the next / a masked
item *from within the sequence itself*. Day 13 is **fixed-history candidate scoring**:

    (past behavior history)  +  (candidate item)  ->  P(positive)

- Next-item prediction → good for **pretraining**, **retrieval / candidate generation**, and
  **generative recommendation** objectives.
- Fixed-history ranking → the production **CTR / CVR / GMV ranker**: the candidate comes from
  an upstream retrieval stage; the model scores it against the user's history.
- **Bidirectional attention over the history is fine here** (`causal=False`), because the
  target/candidate is **not a position inside** the history sequence. Leakage in this setting
  means putting the **candidate or a future event into the history** — *not* letting past
  events attend to one another.

## 3. Architecture — `RichHistoryRanker` (`src/bootcamp/models/bst.py`)

Each history position is a **single token** built by summing parallel feature embeddings
(BST-style feature fusion — the feature fields are *not* separate time steps):

    token_t = item_emb[i] + action_emb[a] + category_emb[c]
            + brand_emb[b] + price_emb[p] + pos_emb[t]

Then:

1. `TransformerEncoderBlock(causal=False)` × `num_layers`, **with the padding mask passed in**.
2. Zero PAD token states after the embedding sum and after the final `LayerNorm`.
3. **Masked mean-pool** over real tokens → history vector `h` (B, D).
4. Candidate embedding `c = item_emb[candidate]` (B, D).
5. Score `MLP( concat[h, c, h*c] )` → logit (B,). The `h*c` term is an explicit
   history×candidate interaction.

Shapes: inputs `(B, T)` per field + `candidate_item_id (B,)` → logits `(B,)`.

## 4. Dataset design

- `RichBehaviorSequenceDataset` (`data/rich_sequence_dataset.py`): one example per event with
  history `events[:i]`, candidate `events[i]`. History strictly before candidate timestamp
  (validated). Five feature fields left-padded with **PAD id 0**, aligned. `attention_mask`
  1=real / 0=PAD. Label = 1 for click/add_to_cart/purchase, 0 for impression. Truncation keeps
  the **most recent** `max_seq_len` events.
- `long_history.py` (pure data-side): `split_history` → older / recent; `compress_older_history`
  → `OlderHistorySummary` (dominant category/brand/price/action, count tables, num_events,
  num_positive_events, positive_rate; deterministic `(-count, key)` tie-break; raises on unknown
  item / non-positive metadata).
- `CompressedLongHistorySequenceDataset` (`data/long_history_dataset.py`): same output schema,
  but represents older history as **one summary token** (real token, `attention_mask=1`) followed
  by recent raw events. `summary_item_id` / `summary_action_id` are special ids that cannot
  collide with real ids or PAD; `num_items_for_model` / `num_actions_for_model` extend the model
  ranges to include them. `max_seq_len = recent_len + 1`. Candidate must remain a real item
  (≠ PAD, ≠ summary).

## 5. Padding & positioning fix (the bug that mattered)

The `TransformerEncoderBlock` already supported an additive padding mask (Day 12), but
`RichHistoryRanker` **initially did not pass `attention_mask` into the blocks** → PAD keys could
influence real tokens inside attention. Fixes:

- Pass `attention_mask` into every block; zero PAD rows after the embedding sum **and** after
  final norm.
- **Real-token-relative positions** instead of absolute `arange`:

      position_ids = attention_mask.long().cumsum(dim=1) - 1
      position_ids = position_ids.clamp_min(0)

  With **left padding**, absolute positions are padding-sensitive: the same real history would
  get different position ids depending on how much PAD precedes it, so a seq-len sweep would be
  comparing positions, not history length. Relative positions make identical real history receive
  identical positions regardless of `max_seq_len`.

## 6. Experimental fairness (both scripts)

`scripts/run_day13_bst_window_sweep.py` and `scripts/run_day13_long_history_comparison.py`:
same synthetic log, **same split indices** (derived once from a seq-len-independent reference
dataset), **seed reset per run**, seeded `DataLoader` shuffle generator, CUDA `synchronize()`
before/after timing, peak **allocated + reserved** memory reported, `safe_binary_auc` returns
`None` if a split has one class. The scripts are intentionally **standalone** (not folded into the
Day-11 experiment CLI yet).

## 7. Experiments & results

### 7.1 Recent-window sweep (durable-preference data)

Short-window sweep (num_users=128, events_per_user=80):

| seq_len | train_loss | eval_loss | eval_auc | sec | peak_alloc_MB | peak_reserved_MB |
|-------:|-----------:|----------:|---------:|----:|--------------:|-----------------:|
| 4  | 0.6160 | 0.6427 | 0.6467 | 5.00 | 19.7 | 25.2 |
| 8  | 0.5998 | 0.6357 | 0.6667 | 4.55 | 21.0 | 27.3 |
| 16 | 0.5798 | 0.6006 | 0.7027 | 5.13 | 23.9 | 29.4 |
| 32 | 0.5779 | 0.6001 | 0.7141 | 5.63 | 31.3 | 50.3 |
| 64 | 0.5759 | 0.5844 | 0.7320 | 6.05 | 57.8 | 77.6 |

Longer sweep on the **same** 80-events/user data (seq_len > ~80 is mostly PAD):

| seq_len | eval_auc | peak_alloc_MB | peak_reserved_MB |
|-------:|---------:|--------------:|-----------------:|
| 64  | 0.7123 | 57.9  | 98.6  |
| 128 | 0.7093 | 165.4 | 205.5 |
| 256 | 0.7031 | 581.8 | 658.5 |
| 512 | 0.7172 | 2219.9 | 2522.9 |

> **Caveat (a corrected misconception):** with `events_per_user=80`, `seq_len > ~80` adds mostly
> **PAD**, not real history. That sweep is a **padding/memory stress test**, not a long-history
> test. Longer `max_seq_len` is **not** automatically "more real history."

### 7.2 Real long-history sweep (events_per_user=700, num_users=32, bs=64, epochs=3)

| seq_len | train_loss | eval_loss | eval_auc | sec | peak_alloc_MB | peak_reserved_MB |
|-------:|-----------:|----------:|---------:|----:|--------------:|-----------------:|
| 64  | 0.5015 | 0.5298 | **0.7833** | 18.80 | 37.7   | 52.4   |
| 128 | 0.5008 | 0.5283 | 0.7830 | 21.90 | 91.4   | 123.7  |
| 256 | 0.5013 | 0.5272 | 0.7822 | 27.33 | 299.7  | 348.1  |
| 512 | 0.5051 | 0.5324 | 0.7773 | 39.57 | 1118.8 | 1273.0 |

**recent_only_64 is the best quality/cost point.** Raw 128/256 don't improve AUC; raw 512 is
worse **and** ~30× the memory of 64. On this data the recent 64 events already capture the user's
durable preference.

### 7.3 Compressed vs raw (durable-preference data)

| mode | eff_seq_len | eval_auc | sec | peak_alloc_MB | peak_reserved_MB |
|------|:-----------:|---------:|----:|--------------:|-----------------:|
| recent_only_64 | 64 | **0.7833** | 17.67 | 37.7 | 52.4 |
| raw_256 | 256 | 0.7822 | 27.52 | 299.7 | 348.1 |
| compressed_old_plus_recent_64 | 65 | 0.7781 | 43.52 | 38.2 | 50.3 |

- `raw_256` uses ~8× the peak alloc of `recent_only_64` for **no** AUC gain.
- `compressed` keeps memory ~= `recent_only_64` but is **lower AUC and much slower wall-clock** —
  because the summary is **recomputed in Python inside `__getitem__` every sample/epoch**. In
  production, older-history summaries would be **precomputed/cached**.

## 8. The generator was too easy — harder scenarios (item 13)

**Diagnosis.** The default generator gives each user one **durable** preferred category that
biases *every* timestep. So the recent window already contains the full-history signal; raw-long
and compressed variants have nothing extra to recover, and "recent_only wins" is **forced by
construction**, not discovered. It's a real finding (recency often suffices) but it can't test the
LONGER thesis, which is about older signal the recent window **lacks**.

**Harder generator** (`src/bootcamp/data/long_history_scenarios.py`, wired into the comparison
script via `--scenario` / `--recent-phase-len`; default `durable_preference` reproduces the old
behavior). Each user gets a durable `long_term_cat L` (revealed in the **older** region) and a
`recent_cat R` (revealed in the **recent tail**). Crucially `R` is **grouped so it does not
determine `L`** — otherwise a recent-only model could invert `R→L` and cheat.

| scenario | recent region shows | older region shows | label depends on | should win |
|---|---|---|---|---|
| `durable_preference` | L | L | L | recent_only |
| `older_preference_matters` | R (≠L) | L | L | compressed / raw-long |
| `recent_intent_shift` | R | L (stale) | R | recent_only |
| `mixed_long_short` | R | L | L **or** R | raw-long / compressed |
| `sparse_recent` | noise | L | L | compressed |

**Empirical result on the harder data (small fast configs, RTX 5070 Ti).** The scenarios are
verified at the **generator** level (unit tests: older region is L-dominant, recent is R-dominant
/ noise, labels correlate with the intended target, `R` not a function of `L`). But under the
**current mean-pool ranker**, none of the variants separate by more than ~0.007 AUC:

`older_preference_matters` (num_users=24, E=300, recent_phase_len=160, epochs=3):

| mode | eff_seq_len | eval_auc | peak_alloc_MB |
|------|:-----------:|---------:|--------------:|
| recent_only_32 | 32 | 0.7294 | 24.6 |
| raw_128 | 128 | 0.7352 | 91.4 |
| compressed_old_plus_recent_32 | 33 | 0.7296 | 25.5 |

Control: widening `recent_only` to seq_len **160** (its window now reaches into the L-phase) only
moves it to **0.7275** — barely different. So the ~0.73 ceiling is **not** a generator failure;
it's the model.

**Why it plateaus (the real Day-13 lesson):**
1. **Candidate-position dilution.** Every event is a candidate, so ~55% of candidates are early
   enough that their recent window still overlaps the L-phase — `recent_only` scores fine on
   those. A two-phase stream caps the "hard" fraction at ~45%.
2. **Mean-pool washout.** The ranker uses masked **mean** pooling, so the single summary token
   (or the few older L-tokens inside a raw window) is averaged against many recent R-tokens and
   disappears. Mean-pooling a bag of category embeddings can only recover the window's *dominant*
   category — it can't cleanly answer "does the candidate match **this user's** dominant historical
   category?" even with the `h*c` interaction term.

This is a stronger result than a rigged win: it **isolates the pooling/summary as the bottleneck**,
which is exactly the LONGER/compression nuance — *older history only helps if the encoder and the
summary preserve and expose the right signal.* **§8b resolves the plateau** by fixing the two
causes directly.

## 8b. Resolving the plateau — candidate-attention pooling + eval-filtering

Two changes (model + experiment protocol), both opt-in and backward-compatible:

1. **Candidate/target cross-attention pooling** (`RichHistoryRanker(pooling="candidate_attention")`,
   `models/bst.py::candidate_attention_pool`). DIN/BST-style: use the **candidate embedding as the
   attention query** over history token states, softmax over real tokens, weighted sum. This lets
   the model *up-weight the summary token / the older L-tokens for this candidate* instead of
   averaging them away. (`pooling="mean"` remains the default.)
2. **Eval-filtering** (`--min-eval-history N`): keep only eval candidates whose true history length
   ≥ N, so the metric is dominated by genuinely long-history candidates (recent window fully in the
   R-phase, older region carrying L). Training set is unchanged.

Data geometry: `older_preference_matters`, num_users=48, events_per_user=400, `recent_phase_len=120`
(so the last 120 steps are R-biased), `recent_seq_len=32`, `raw_long_seq_len=256`,
`compressed_recent_len=32`, `--min-eval-history 320`, epochs=6, bs=64.

| pooling | recent_only_32 AUC | raw_256 AUC | compressed_32 AUC | raw_256 peak_alloc | compressed peak_alloc |
|---|---:|---:|---:|---:|---:|
| `mean` | 0.5049 | **0.6000** | 0.5115 | 299.7 MB | 25.5 MB |
| `candidate_attention` | 0.5044 | **0.6205** | **0.5771** | 299.7 MB | 25.5 MB |

**Readings (the LONGER story, quantified):**
- **`recent_only_32` ≈ chance (~0.505) in both modes.** With the recent window fully inside the
  R-phase it is *structurally blind* to the durable L-signal the label depends on. This is the
  honest baseline the easy generator could never produce.
- **Long history helps: `raw_256` ≫ `recent_only`** (0.600 mean / 0.620 attn). Raw attention over a
  256-event window reaches back into the L-phase and recovers the signal — at **~12× the peak
  memory** (300 MB vs 25 MB).
- **Candidate-attention rescues the compressed summary: 0.5115 → 0.5771 (+0.066).** Mean-pool
  averages the single summary token against 32 recent R-tokens and washes it out; candidate
  attention weights it by relevance to the candidate. Compressed now captures **most of raw_256's
  benefit (0.577 vs 0.620) at ~1/12 the memory (25 MB vs 300 MB)** — the exact LONGER trade-off.
- The residual **compressed < raw** gap (0.577 vs 0.620) is the **compression loss** from a
  *dominant-only* summary (§10) — richer summary features would narrow it.

**Both interventions were necessary.** Without eval-filtering, position-dilution hides the effect
(§8). Without candidate attention, the compressed summary stays washed out (`mean` row above). The
plateau was a real model/protocol limitation, not a generator failure — and fixing the model, as
predicted in the Day-13 closeout, exhibits the benefit.

## 9. TikTok / ByteDance relevance

- BST-style **feature fusion** (item + side features per behavior token) is standard in
  industrial ranking; the candidate×history interaction is the DIN/BST idea.
- **LONGER**: lifetime user histories are huge; you cannot afford raw attention over all of it, so
  you compress/aggregate older behavior and keep recent raw. The quality/cost curve here mirrors
  that decision — and our plateau shows the compression is only as good as the summary + pooling.
- Fixed-history candidate scoring is the CTR/CVR/GMV **ranking** stage, not retrieval.

## 10. Failure modes / what would be productionized differently

- **Recompute in `__getitem__`** dominated wall-clock — precompute & cache older summaries per
  (user, cutoff) offline; serve them as features.
- **Mean pooling** is too weak for match-style signals — use **target/candidate cross-attention**
  (attend the candidate to history) instead of a symmetric mean. **Now implemented** as
  `pooling="candidate_attention"` (see §8b); it is what unlocks the compressed summary.
- **Dominant-only summary** discards distributional signal — carry `positive_rate`, top-k
  categories, counts, time-decayed stats, diversity.
- **Every-event-is-a-candidate** dilutes long-history evaluation — in a stress test, filter eval
  to candidates with enough older history.

## 11. Test / suite summary

- Day-13 suite (89): `test_rich_sequence_dataset`, `test_bst`, `test_day13_bst_training_smoke`,
  `test_long_history`, `test_long_history_dataset`, `test_compressed_long_history_training_smoke`.
- New: `test_long_history_scenarios.py` (12) — generator invariants for the harder scenarios.
- New candidate-attention pooling tests in `test_bst.py` (5): invalid-pooling rejection, forward
  shape + finite grads, convex combination over real tokens only, PAD-content irrelevance,
  candidate-dependence (unlike mean-pool).
- Review fixes (plumbing only, not model math): removed a duplicated nested dtype-validation loop
  and dead locals in `bst.py`. **No correctness bugs** found in the modeling code.
- **Full suite: 408 passed** (after the candidate-attention pooling addition).

## 12. Misconceptions corrected (jotted honestly)

- Blurred **fixed-history ranking** with **next-item prediction** — Day 13 is candidate scoring
  from a fixed past, and bidirectional attention over the past is fine because the candidate isn't
  in the sequence.
- Assumed **larger `max_seq_len` = more real history** — with small `events_per_user` it's mostly
  PAD compute.
- Forgot the BST ranker wasn't **passing `attention_mask`** into the transformer blocks.
- Learned why **left-padding + absolute positions** makes a seq-len sweep unfair.
- Learned that **GPU-memory savings can be erased by CPU/Python data-pipeline overhead**.
- Learned that **compression is not automatically better**: the summary representation must
  preserve the right signal *and* the encoder must be able to expose it (mean-pool can't).

## 13. Deferred / next steps

- ✅ **Candidate cross-attention pooling** — implemented (§8b); exhibits the LONGER benefit
  (compressed 0.512→0.577; raw_256 wins over chance-level recent-only).
- Precompute/cache compressed older summaries instead of recomputing in `__getitem__`
  (still dominates wall-clock).
- **Richer summary features** (positive_rate, top-k categories, time-decay, diversity) to close the
  residual compressed-vs-raw gap (0.577 vs 0.620).
- Make `candidate_attention` the default and/or a small local-activation MLP (DIN-style) instead of
  scaled dot-product; multi-head target attention.
- Optionally add `--scenario` / `--pooling` / eval-filtering to the window-sweep script too.
- Optionally route Day-13 runs through the Day-11 experiment CLI once mechanisms stabilize.
- **Next day (per ROADMAP): Day 14 — explicit user memory / Large Memory Network (LMN)** concepts.

## 14. Commit status

Ready. Suggested message:
`day13: BST ranker + long-history compression, harder scenarios + candidate-attention pooling`.
