# Day 12 — BERT4Rec masked-item (Cloze) sequence model

_Phase 3 (Sequential / transformer-based + LLM-semantic recommendation). Date: 2026-07-09._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). Manual-first,
synthetic-only. **Begins Phase 3.**

---

## 1. Concept notes

- **BERT4Rec / Cloze objective:** randomly replace some sequence positions with a `MASK`
  token and reconstruct the original item at those positions using **bidirectional** context
  (no causal mask). Contrast with SASRec's left-to-right next-item prediction.
- **Token convention (repo-wide):** `0 = PAD`, `1..num_items = real items`,
  `mask_token_id = num_items + 1` (default). Vocab = `num_items + 2`.
- **Two different "masks" (do not conflate):** the **MASK token** hides an item's identity at
  a real position; the **attention mask** marks PAD vs real positions for attention.
- **Padding attention mask** is **additive**: `0` = allowed, a large negative value = blocked
  before softmax. Only PAD *keys* are blocked, and only for *real query* rows.
- **Loss** is cross-entropy over the whole vocab, computed **only on supervised positions**
  (`labels != ignore_index`); PAD and unmasked positions are `ignore_index = -100`.

## 2. Paper / report connections

- **BERT4Rec** (Sun et al., 2019) — the Cloze masked-item objective implemented here.
- **HSTU / OneRec** (study guide ch.11) — generative/bidirectional sequence recommendation
  context; forward link to Day-17 generative retrieval + semantic IDs.
- Ties the Phase-1 transformer block (now with a padding mask) to a recsys objective — the
  bridge Phase 3 is about.

## 3. Implementation summary

- `data/sequence_dataset.py::MaskedItemDataset` — left-pad/truncate-to-recent to
  `max_seq_len`; deterministic per-index masking via `random.Random(seed + idx)`; mask real
  positions with prob `mask_prob`, **guaranteeing ≥1 masked position**; `input_ids[pos]=MASK`,
  `labels[pos]=original` (else `-100`); `attention_mask` = 1 for real (incl. MASK), 0 for PAD.
  Strong `_validate_example` invariants (PAD/MASK never labels; every supervised label has a
  MASK input; MASK never on a PAD position).
- `training/losses.py::masked_item_loss` — shape/dtype checks, requires ≥1 supervised label,
  `F.cross_entropy(..., ignore_index=-100)` over flattened `(B·T, V)`.
- `models/transformer.py` — `padding_attention_mask(attention_mask, dtype)` → additive
  `(B,1,T,T)` blocking PAD keys **only for real queries**; `TransformerEncoderBlock` accepts
  `attention_mask`, sums causal + padding masks, and **zeroes PAD hidden states** after
  attention and after the FFN. `SequentialTransformerRecommender` now also accepts/derives a
  padding mask and zeroes PAD positions.
- `models/bert4rec.py::BERT4Rec` — item+position embeddings, `causal=False` encoder blocks,
  final norm, linear head → `(B,T,vocab_size)`; derives `attention_mask` from `input_ids` when
  not given; validates token range, dtype, seq_len, and mask values.

## 4. Test / profiling summary

- Day-12 tests → **52 passed**: `test_masked_item_dataset.py` (shapes, left-pad, truncation,
  never-mask-PAD, ≥1 masked guarantee, supervised==MASK, determinism, rejections),
  `test_masked_item_loss.py` (matches manual CE on supervised positions, ignores unmasked,
  custom ignore_index, rejections), `test_bert4rec.py` (shape, default==explicit mask, finite
  backward grads, blocks are bidirectional, PAD-value irrelevance, rejections),
  `test_transformer_padding_mask.py` (exact additive matrix incl. PAD-query-not-blocked,
  **left-padded causal finiteness**, PAD-hidden zeroing, PAD-value irrelevance),
  `test_bert4rec_training_smoke.py` (loss decreases, params update, finite grads over 80 steps).
- **Full suite → 302 passed.**
- No profiling (tiny synthetic; CPU/GPU agnostic).

## 5. Day 12 lesson notes / misconceptions resolved

**A. BERT4Rec vs SASRec.** SASRec is **causal next-item** prediction: each position attends
only to the past. BERT4Rec is **masked-item reconstruction**: it removes the causal mask and
uses **bidirectional** context. "BERT4Rec" does **not** mean "ignore masking" — it means *no
future-blocking causal mask*, but it still needs **padding masks** and **masked-item labels**.

**B. MASK token vs attention mask.** The **MASK token** is a real input token used to hide an
item's identity. The **attention mask** is about PAD vs real positions. A MASK position should
have `attention_mask = 1` because the model must produce a hidden state there and predict the
original item. Do **not** confuse "masked item" (hidden identity, still attended) with "masked
out of attention" (PAD).

**C. The attention mask is additive, not multiplicative.** `0` means allowed / no change; a
very negative value means blocked before softmax. Adding `0` to a blocked position would block
nothing — that's why we `masked_fill(block, finfo(dtype).min)` rather than multiplying by 0.

**D. Why zeroing PAD hidden states is still needed.** The padding attention mask stops *real*
tokens from reading PAD *keys*. It does **not** make PAD *query* hidden states zero — PAD query
rows still compute outputs (deliberately, to avoid all-masked softmax rows). So we zero PAD
hidden states after attention, after the FFN, and after the final norm. Zeroing alone is **not**
a replacement for the padding attention mask (without it, real tokens would still spend softmax
probability mass on PAD keys).

**E. The NaN issue.** `softmax(all -inf)` is `NaN`. It happens when a query row has *every* key
blocked. In left-padded **causal** attention, an early PAD query row may only be *causally*
allowed to see PAD keys, and a naive padding mask would then block all of them → NaN. The safe
bootcamp implementation blocks PAD keys **only for real query rows**, leaving PAD query rows
free to attend (their outputs are zeroed afterward), so no row is ever all-masked.

**F. Left vs right padding.** Right padding often sidesteps the causal all-masked-row problem
(PAD queries come *after* real tokens and can still attend to earlier real keys), but it does
**not** remove the need for padding masks. This repo uses **left padding** because fixed-length
recsys histories align the most-recent events at the end — so the implementation is explicitly
built to be safe for **left-padded causal** sequences (verified by the `[0,0,0,1,1]` test).

**G. What the training smoke test means.** Passing unit tests isn't enough. The smoke test
exercises the full chain: `MaskedItemDataset → BERT4Rec → masked_item_loss → backward →
optimizer step`, with finite grads and **decreasing loss** on a tiny synthetic set. That's a
*sanity check that the wiring learns*, **not** proof of production-quality modeling.

## 6. Limitations / deferred topics

- **100% MASK replacement** at selected positions — no BERT 80/10/10 (mask/random/keep)
  corruption. Simpler; teaches the mechanism but is easier than the paper.
- **Deterministic per-index masking** (`seed + idx`) — the same example masks identically every
  epoch (no dynamic re-masking). Fine for a reproducible bootcamp; real training re-masks.
- **Synthetic smoke test only** — not a benchmark (no HitRate@K / NDCG@K evaluation yet).
- **Doubly-blocked positions** (causal `min` + padding `min`) sum to `-inf` in fp32; harmless
  (already-blocked; never a whole row), but worth knowing if precision changes.
- No AMP/bf16, no `torch.compile` (Phase-4 GPU days).

## 7. Explain-back answers (Day 12)

1. **Why is BERT4Rec's encoder `causal=False`?** Cloze reconstruction uses both past and future
   context to predict a hidden item; a causal mask would throw away the future half.
2. **Why does a MASK position keep `attention_mask=1`?** The model must compute a hidden state
   there to predict the original item — it's a real position with a hidden identity.
3. **Why additive `-inf`, not multiply-by-0?** Masking happens *before* softmax; adding 0
   changes nothing, a large negative makes `exp(...) → 0`.
4. **Why can left-padded causal attention NaN, and how is it avoided?** An early PAD query may
   be causally allowed to see only PAD keys; blocking those would leave an all-`-inf` row →
   NaN. We block PAD keys only for *real* queries and zero PAD outputs afterward.
5. **Why zero PAD hidden states if the padding mask already exists?** The mask stops real
   queries reading PAD keys; it doesn't zero the PAD queries' own outputs, which LayerNorm can
   re-inflate — so we zero them explicitly.
6. **What does the smoke test prove and not prove?** Proves the end-to-end loop runs, grads are
   finite, and loss drops on a toy set; proves nothing about real ranking quality.

## 8. Commit status

Reviewed — **no correctness bugs found**; all mechanics verified against the checklist; Day-12
tests (52) and full suite (302) green. Ready to commit. Suggested message:
`day12: BERT4Rec masked-item model + padding attention mask`.
