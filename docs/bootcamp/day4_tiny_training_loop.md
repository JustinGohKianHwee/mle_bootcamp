# Day 4 — Tiny training loop on synthetic sessions (SASRec next-item)

_Phase 1 (Transformer + PyTorch foundations). Date: 2026-06-30._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)).

---

## 1. Concept notes

- First **end-to-end training loop**: synthetic sessions → `NextItemDataset` → `DataLoader`
  → `SequentialTransformerRecommender` → `next_item_loss` → AdamW → CUDA.
- **Teacher forcing / next-item shift:** for a session `[i₁…i_N]`, `input = i₁…i_{N-1}`,
  `target = i₂…i_N`. Position `t` sees `input[≤t]` and predicts `target[t]` (the next item).
- **Left padding to `max_len`**, `0 = PAD`. Real items occupy the **end** of each row, so the
  most-recent item is always at a fixed position and the sequence end is always real.
- **Two different masks (don't conflate them):**
  - *Loss mask* — `CrossEntropyLoss(ignore_index=0)` drops PAD **targets** from the loss. ✅ done.
  - *Attention padding mask* — would stop real queries from attending to PAD **keys**.
    ⛔ not done yet (deferred). Only the causal mask is applied inside the model.
- **Vocab = `n_items + 1`** because id `0` is reserved for PAD; real items are `1..n_items`.

## 2. SASRec paper notes → Day-4 mapping

> Kang & McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018.
> (Full architecture notes in [day3](day3_transformer_sequential_recommender.md).)
> Day 4 is the **data + objective + training** half of SASRec.

- **Problem:** predict the next item from a user's chronological history; learn long-range
  dependencies data-efficiently via self-attention.
- **Input sequence:** time-ordered item IDs, truncated to the most recent `n`, left-padded.
- **Why causal masking for next-item:** training predicts `i_{t+1}` from `i_{≤t}`; the mask
  prevents the target (and any later item) from leaking into the inputs.

| SASRec training concept | This repo (Day 4) |
|-------------------------|-------------------|
| sequence → (input, expected-next) pairs | `NextItemDataset`: `input=session[:-1]`, `target=session[1:]` |
| fixed length, truncate to recent `n`, pad | left-pad to `max_len`, `input[-max_len:]` |
| ignore padded positions in the objective | `next_item_loss(ignore_index=0)` |
| binary CE with **sampled negatives** | **simplified:** full-softmax `F.cross_entropy` over the whole vocab |
| held-out last item + ranking metrics | **deferred:** no HitRate@K / NDCG@K yet |

**Simplifications vs the paper:** full-softmax CE instead of sampled negatives; no
attention padding mask; no weight tying; synthetic category-preference signal rather than
real logs; no ranking-metric evaluation.

## 3. Implementation summary

Files: `src/bootcamp/data/sequence_dataset.py` (`NextItemDataset`),
`src/bootcamp/data/synthetic_ecommerce.py` (`EcommerceConfig`,
`generate_synthetic_sessions`), `src/bootcamp/training/losses.py` (`next_item_loss`),
`scripts/train_day4_next_item.py`.

- `NextItemDataset.__getitem__` → `{input_ids[max_len], target_ids[max_len],
  attention_mask[max_len] (bool)}`. Truncates to the last `max_len`, then left-pads;
  input/target truncated **identically** (no misalignment). Verified:
  `[11,12,13,14,15] → input [0,11,12,13,14], target [0,12,13,14,15]`.
- `generate_synthetic_sessions`: item IDs `1..n_items`, `0` never emitted; each session
  picks a preferred category and draws from it with prob `preferred_category_prob` (else
  uniform). Deterministic per `seed`. Thorough config validation.
- `next_item_loss(logits[B,T,V], target_ids[B,T], pad_id=0)`: shape-checked, flattens to
  `[B*T,V]`/`[B*T]`, `F.cross_entropy(ignore_index=pad_id)` (log-softmax → numerically stable).

## 4. Test / profiling summary

- `pytest tests/test_seq_data.py tests/test_synthetic_sessions.py tests/test_training_loss.py
  tests/test_day4_training.py -q` → **21 passed**.
- `pytest -q` (full) → **58 passed**.
- Independently verified: input/target shift has no target leakage; padding loss-mask works
  (perturbing logits at a PAD target leaves loss unchanged; perturbing a real target changes
  it); `forward(item_ids)` takes no attention mask (limitation confirmed).
- Tests are meaningful and non-flaky: explicit left-pad/truncation assertions, deterministic
  generator (seed equality/inequality), loss shape/finite/ignore-PAD checks, a one-step
  finite-loss smoke test, and a tiny **overfit** test (`final_loss < initial_loss`, the real
  proof of learning).

## 5. CUDA training result (manual run)

`python scripts/train_day4_next_item.py` (n_items=500, d_model=64, 2 layers, 4 heads,
max_len=30, batch=64, AdamW lr=3e-4, 5 epochs), torch `2.8.0+cu128`, RTX 5070 Ti:

| metric | value |
|--------|-------|
| first loss | 6.3606 |
| last loss | 6.2364 |
| CUDA mem allocated | ≈ 22.2 MB |
| CUDA mem reserved | ≈ 81.8 MB |

**Honest read:** `ln(vocab=501) ≈ 6.217`, so the loss only crept from ~random toward
uniform — this is a *plumbing sanity loop*, not a tuned run (few epochs, small lr, 500-way
softmax). Memory is tiny (well within 16 GB). The **overfit test** confirms the loop
actually learns when the task is easy.

## 6. Limitations / deferred topics

- `attention_mask` is produced by `NextItemDataset` but **not wired into the model's
  attention** — real positions can still attend to PAD keys (PAD has a zero item embedding
  but a real positional embedding, so it injects noise).
- PAD **targets** are ignored in CE, but PAD **keys** are not masked in attention.
- Full-softmax CE only — **no sampled softmax / negative sampling** (won't scale to large
  vocabularies).
- Synthetic signal is simple category preference, **not** realistic logging data.
- **No ranking metrics** (HitRate@K, Recall@K, NDCG@K) yet — loss alone isn't a quality bar.
- **No AMP, `torch.compile`, or detailed profiling** yet.
- No `model.eval()` path / train-eval split yet (tests use `dropout=0`, so no mismatch today).

## 7. Explain-back answers (Day 4)

1. **Why left-pad (not right-pad) for causal next-item models?** Real items stay contiguous
   at the **end**, so the final position is always a real item and "most recent" sits at a
   fixed index — convenient for reading the next-item prediction. With causal masking it
   keeps the real prefix order intact.
2. **Why is the target the input shifted by one?** Teacher forcing: at each position the
   model predicts the *next* item, giving a supervised label at every step.
3. **Why `ignore_index=0` in the loss?** PAD targets carry no signal; counting them would
   train the model to predict PAD and dilute the gradient on real items.
4. **Why `vocab_size = n_items + 1`?** Id `0` is reserved for PAD, real items are
   `1..n_items`, so the embedding table and output head need `n_items + 1` rows.
5. **Why predict every position instead of only the last item?** Dense supervision —
   one forward/backward yields up to `T-1` next-item labels per session, far more efficient
   than a single label.
6. **Is there target leakage with left-pad + causal mask?** No. The causal mask blocks
   position `t` from attending to `t+1`, where the target item lives; verified empirically.
7. **Why did the manual run's loss only reach ~`ln(V)`?** It's a short, untuned sanity loop
   over a 500-way softmax (5 epochs, lr 3e-4). Near-uniform loss = barely learned; the
   overfit test shows the loop *can* learn on an easy task.
8. **Loss mask vs attention padding mask — difference?** The loss mask (`ignore_index`)
   removes PAD **targets** from CE. An attention padding mask removes PAD **keys** from
   attention. We have the first, not the second.
9. **Why might attending to PAD hurt?** PAD has a zero item embedding but a *real*
   positional embedding, so real queries attending to PAD slots mix in meaningless,
   position-only signal — noise that grows with the number of padded slots.
10. **How would you add HitRate@K / NDCG@K?** Take logits at each session's last real
    position, rank items, and compare the top-K against the held-out next item (HitRate =
    in top-K; NDCG weights by rank). Needs a held-out split and PAD/seen-item handling.

## 8. Commit status

Implementation correct and verified; tests green; limitations documented. **Ready to commit.**
Suggested message: `day4: train sequential recommender on synthetic sessions`.
