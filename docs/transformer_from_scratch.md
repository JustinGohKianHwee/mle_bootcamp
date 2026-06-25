# Transformer From Scratch — Progressive Implementation Plan

We build the transformer **incrementally**, manual-first (you write, Claude reviews).
Each step is small, testable, and shape-annotated. Do not jump ahead — the point is that
each layer is fully understood before the next is added.

> Reminder: for these foundational pieces, Claude gives **hints and review**, not full
> solutions, unless you explicitly ask. See [CLAUDE.md](../CLAUDE.md).

---

## Step ladder

### Step 1 — Scaled dot-product attention (Day 1)
- `softmax(QKᵀ / √d_k) · V`
- Shapes: `Q,K,V: (B, H, T, d_k)` → out `(B, H, T, d_k)`; scores `(B, H, T, T)`.
- **Causal mask:** upper-triangular `-inf` before softmax.
- Numerical stability: subtract row max before exp (PyTorch `softmax` handles this).
- Test: output shape; causal mask zeros future contribution; equals reference on a small
  hand-checked case.

### Step 2 — Multi-head attention (Day 2)
- Linear projections to Q/K/V, split into `H` heads, attend, concat, output projection.
- Watch the reshape/transpose: `(B, T, D) → (B, H, T, d_k)` and back.
- Test: shape; `H=1` reduces to single-head; permutation of heads doesn't change output
  after concat+proj only in the trivial sense — instead test against a reference impl.

### Step 3 — Position-wise feed-forward (MLP) (Day 2)
- `Linear(D, d_ff) → activation(GELU) → Linear(d_ff, D)`, typically `d_ff = 4D`.
- Test: shape preserved; applied independently per position.

### Step 4 — Residuals + normalization (Day 2)
- **Pre-norm** block (modern default): `x + Sublayer(Norm(x))`.
- Discuss pre-norm vs post-norm stability.
- Test: residual path preserves shape; identity-init sublayer ≈ input.

### Step 5 — Full transformer block (Day 2)
- Compose: `x = x + MHA(Norm(x)); x = x + MLP(Norm(x))`.
- Stack `N` blocks; add embedding + (later) positional info.
- GPU: train a tiny model end-to-end on CUDA.

### Step 6 — Positional encodings & RoPE (Day 3)
- Sinusoidal absolute encoding first (intuition).
- **RoPE:** rotate Q/K by position-dependent angles → relative positional info in the dot
  product. Implement the rotate-half trick; verify dot products are position-shift aware.
- GPU: compare memory/speed across sequence lengths.

### Step 7 — Efficient attention (Days 12–13)
- Swap naive attention for `torch.nn.functional.scaled_dot_product_attention`.
- Understand FlashAttention: tiling + online softmax → no materialized `(T, T)` matrix →
  memory linear in `T`. Benchmark naive vs SDPA across seq lengths.

### Step 8 — Inference path: KV cache (Day 14)
- Cache K/V per layer; generate one token at a time; size the cache with the calculator.
- Understand GQA/MQA: share K/V heads to shrink the cache.

---

## Recsys reuse

The same block powers the sequence recommenders:
- **SASRec** = causal (left-to-right) self-attention over a behavior sequence → next item.
- **BERT4Rec** = bidirectional self-attention with masked-item prediction (Cloze).
- **BST** = transformer over a behavior sequence with rich item features
  (action/category/brand/price embeddings summed into the token representation).

So once Steps 1–6 are solid, Days 4–6 are mostly *wiring* this block to recsys data and
objectives.

## Shape-annotation discipline

Every tensor-handling function gets a docstring like:

```python
def attention(q, k, v, mask=None):
    """
    q, k, v: (B, H, T, d_k)
    mask:    (B, 1, T, T) or (1, 1, T, T), additive (-inf to block)  [optional]
    returns: (B, H, T, d_k)
    """
```

Use `src/bootcamp/utils/shapes.py` helpers to assert shapes in tests.
