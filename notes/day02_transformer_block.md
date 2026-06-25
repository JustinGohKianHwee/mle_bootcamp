# Day 02 — Transformer block from scratch

**Date:**
**Plan ref:** [docs/20_day_plan.md](../docs/20_day_plan.md) · Day 2

## Goals
- [ ] Read: revisit *Attention Is All You Need* §3.1, §3.3, §5 (block structure, FFN)
- [ ] Implement (manual-first): embeddings, multi-head attention, MLP, residual, LayerNorm
      → full block in `src/bootcamp/models/transformer_block.py`
- [ ] Claude review using: `prompts/claude_no_autopilot_review.md`
- [ ] Test: block preserves shape; identity-init sublayer ≈ input
- [ ] GPU run: train a tiny model on CUDA; confirm loss goes down

## Key concepts / notes
- Pre-norm block: `x = x + MHA(Norm(x)); x = x + MLP(Norm(x))`.
- LayerNorm normalizes over the feature dim per token (not batch).
- FFN: `Linear(D, 4D) → GELU → Linear(4D, D)`.
- Residuals = gradient highway; pre-norm trains more stably than post-norm at depth.

## What I implemented
- Files touched:
- Shapes / interfaces: `(B, T, D)` in/out throughout the block

## Bugs I hit & fixes
| Bug | Root cause | Fix | Test that catches it |
|-----|-----------|-----|----------------------|
|     |           |     |                      |

## GPU results
| Setting | Params | Time/step (ms) | VRAM (MB) | Final loss |
|---------|-------:|---------------:|----------:|-----------:|
|         |        |                |           |            |

## Claude quiz answers (self-check)
- Q: Pre-norm vs post-norm — which is more stable and why?
  A:
- Q: Over which dimension does LayerNorm compute statistics here?
  A:

## Open questions / follow-ups
- 

## Commit(s)
- 
