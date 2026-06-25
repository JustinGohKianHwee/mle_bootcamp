# Day 01 — Attention + e-commerce behavior sequences

**Date:**
**Plan ref:** [docs/20_day_plan.md](../docs/20_day_plan.md) · Day 1

## Goals
- [ ] Read: *Attention Is All You Need* (focus: §3.2 scaled dot-product & multi-head)
- [ ] Implement (manual-first): `scaled_dot_product_attention` + causal mask in
      `src/bootcamp/models/attention.py`
- [ ] Claude review using: `prompts/claude_no_autopilot_review.md`
- [ ] Test: extend `tests/test_shapes.py` with an attention output-shape + causal-mask test
- [ ] GPU run: CPU first, then move Q/K/V to CUDA and compare timing (warmup + synchronize)

## Key concepts / notes
- `Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V`
- Why `1/√d_k`: keeps dot-product variance ~1 so softmax doesn't saturate.
- Causal mask: set future positions to `-inf` *before* softmax.
- Tie to recsys: a behavior sequence is just tokens; causal attention = "predict next
  action/item from past behavior".

## What I implemented
- Files touched:
- Shapes / interfaces: `Q,K,V: (B,H,T,d_k)` → out `(B,H,T,d_k)`; scores `(B,H,T,T)`

## Bugs I hit & fixes
| Bug | Root cause | Fix | Test that catches it |
|-----|-----------|-----|----------------------|
|     |           |     |                      |

## GPU results
| Device | Seq | Batch | Time (ms) |
|--------|----:|------:|----------:|
| CPU    |     |       |           |
| CUDA   |     |       |           |

## Claude quiz answers (self-check)
- Q: Why subtract the max inside softmax?
  A:
- Q: What breaks if you forget `√d_k`?
  A:

## Open questions / follow-ups
- 

## Commit(s)
- 
