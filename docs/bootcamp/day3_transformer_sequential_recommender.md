# Day 3 — Transformer-based Sequential Recommender (SASRec-style)

_Phase 1 (Transformer + PyTorch foundations). Date: 2026-06-29._

This is the first day to follow the **standard daily doc pattern**
(see [DAY_TEMPLATE.md](DAY_TEMPLATE.md)): concept notes → paper notes → implementation
summary → test/profiling summary → explain-back → limitations → commit status.

---

## 1. Concept notes

- A **sequential recommender** consumes a user's time-ordered history `[i₁, i₂, …, i_T]`
  and predicts the **next item** at each position. We model it as language-model-style
  next-token prediction over the item vocabulary.
- Architecture = **pre-norm causal Transformer**:
  `item_emb + pos_emb → dropout → N×[ x+Attn(LN(x)); x+FF(LN(x)) ] → final LN → Linear → logits`.
- **Pre-norm** (`x + Sublayer(LN(x))`) trains more stably than post-norm at depth: the
  residual path stays an identity highway, so gradients flow cleanly.
- **Causal mask** makes position `t` attend only to `≤ t`. Without it, the model sees the
  answer (future items) → leakage → useless at serving time.
- Output is `[B, T, num_items]`: a full next-item distribution at **every** position, so one
  forward pass yields `T` training signals per sequence (dense supervision).

## 2. Paper reading notes — SASRec (Self-Attentive Sequential Recommendation)

> Kang & McAuley, ICDM 2018. The canonical "transformer for next-item rec" paper.

1. **Problem.** Predict the next item a user will interact with from their interaction
   history. Bridges two prior families: Markov Chains (good with sparse data, only recent
   context) and RNNs (use long context but need lots of data). SASRec uses self-attention
   to get **both** long-range context **and** data efficiency.
2. **Input sequence.** A user's chronologically-ordered item IDs (implicit feedback). Fixed
   to the most recent `n` items via left-padding/truncation. The target at step `t` is the
   item at `t+1`.
3. **Why self-attention.** It adaptively weighs which past items matter for the next
   prediction (a few relevant items, not a fixed window), captures long-range dependencies
   in O(1) sequential steps, and parallelizes over positions (unlike RNNs).
4. **Why causal masking.** Training predicts item `t+1` from items `≤ t`. The attention
   must be masked so position `t` cannot peek at `t+1…T`; otherwise the target leaks into
   the input and offline metrics are fraudulently high.
5. **Why positional embeddings.** Self-attention is permutation-invariant — without
   position info the model can't tell order, but recommendation is inherently sequential
   (recency and order matter). SASRec adds a **learned** positional embedding.
6. **Mapping paper → my implementation.**
   | SASRec | This repo |
   |--------|-----------|
   | item embedding `M` | `self.item_emb = nn.Embedding(num_items, d_model, padding_idx=0)` |
   | learned positional embedding `P` | `self.pos_emb = nn.Embedding(max_seq_len, d_model)` |
   | self-attention blocks (causal) | `TransformerEncoderBlock(..., causal=True)` ×`num_layers` |
   | point-wise FFN | `FeedForward` (Linear→GELU→Linear) |
   | next-item scores | `self.out_proj: Linear(d_model, num_items)` → `[B,T,num_items]` |
7. **What my implementation simplifies vs the paper.**
   - **Scoring head:** SASRec scores via the **shared item embedding** (dot product `F·Mᵀ`,
     weight tying). I use a separate `out_proj` Linear (untied). Simpler; more params.
   - **Loss:** SASRec uses **binary cross-entropy with one sampled negative** per position.
     I use full-vocabulary `CrossEntropyLoss` (fine for a toy vocab; doesn't scale).
   - **Padding:** SASRec masks padded positions in attention and ignores them in the loss.
     I support `padding_idx=0` (zero embedding) but **do not** mask padded keys/queries yet.
   - **Activation/norm details, dropout placement** differ slightly; not material here.
8. **Production/research caveats to revisit.**
   - Negative sampling / **sampled softmax** for large item vocabularies.
   - **Padding attention masks** + loss masking (`ignore_index`).
   - Ranking metrics: **HitRate@K, Recall@K, NDCG@K** (not raw CE).
   - **Sequence truncation** policy (keep most-recent `n`).
   - Large item vocab → embedding-table memory; tied weights help.
   - Efficient GPU training: mixed precision, `torch.compile`, batching.
9. **What I learned (my voice — draft, edit freely).**
   > Self-attention rec clicked once I saw it's just causal next-token prediction with items
   > as tokens. The mask is doing the real work: flip `causal=False` and earlier outputs
   > start moving when I perturb future tokens — that's the leakage I'd never catch from
   > accuracy alone. Predicting at every position (not just the last) is a free `T×` boost
   > in supervision. The thing I underestimated is padding: a zero *item* embedding still
   > gets a *positional* embedding and still participates in attention, so "padding works"
   > is only true until I add real batches.
10. **Follow-up questions for later days.**
    - How much does weight tying (shared item embedding as the scoring head) help vs a
      separate Linear, on the same toy data?
    - With sampled softmax, how do I correct for sampling bias (log-Q correction)?
    - How do HitRate@K / NDCG@K move vs CE loss — do they ever disagree?
    - BERT4Rec: how does bidirectional + Cloze masking change the leakage story?

## 3. Implementation summary

Files: `src/bootcamp/models/transformer.py`, `tests/test_transformer.py`,
`scripts/debug_day3_model.py`.

- `FeedForward`: `Linear(d_model,d_ff) → GELU → Dropout → Linear(d_ff,d_model) → Dropout`.
- `TransformerEncoderBlock`: **pre-norm**, `causal` flag builds the mask from
  `x.device/x.dtype` per forward; residual around attention and FFN.
- `SequentialTransformerRecommender`: item+positional embeddings → dropout → `num_layers`
  causal blocks → final LayerNorm → `out_proj` → logits `[B,T,num_items]`; raises
  `ValueError` when `seq_len > max_seq_len`.
- Architecture reviewed as **correct** (pre-norm placement, residuals, causal default,
  no off-by-one in positions). Verified on GPU.

## 4. Test / profiling summary

- `pytest -q` → **37 passed** (9 new transformer tests + 28 prior).
- Independently verified (not just via the suite):
  - Full-**model** causal property: perturbing the last input token changes earlier-position
    logits by **0.0**.
  - `item_emb.weight[0]` (padding) is an exact zero vector.
  - Padded slots still receive a non-zero positional embedding (motivates padding mask).
- `scripts/debug_day3_model.py`: params + inputs + outputs all on `cuda:0`; 32,292 trainable
  params for the toy config. Env: torch `2.8.0+cu128`, RTX 5070 Ti.
- No throughput/memory profiling yet (deferred to Phase 4).

## 5. Limitations / deferred topics

- **No padding attention mask** — padded positions attend and are attended to. Honest
  limitation; smoke-tested only (`padding_idx=0` doesn't crash).
- **No loss masking** — CE currently counts padded target positions; needs
  `ignore_index=0`.
- **Full-softmax CE** over the whole vocab — won't scale to large item sets (need sampled
  softmax / negatives).
- **No weight tying** between item embedding and output head (paper ties them).
- **No real DataLoader / training loop / eval metrics** yet.
- Causal mask is rebuilt every block (minor; could cache per forward).

## 6. Commit status

Ready to commit (see suggested message in the review). No critical issues outstanding.
