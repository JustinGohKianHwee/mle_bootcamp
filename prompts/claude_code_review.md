# Prompt — General Code Review

> For non-foundational / plumbing code where a direct review is fine. For foundational
> math/model code, use `claude_no_autopilot_review.md` instead.

---

Review this code for correctness, clarity, and the bootcamp's standards.

```python
<paste code>
```

What it's supposed to do: **<description>**.

Check, in order:
1. **Correctness** — logic bugs, edge cases, off-by-one.
2. **Tensor shapes** — annotate expected shapes; flag broadcasting surprises.
3. **Numerical stability** — softmax/log/eps/precision.
4. **Train/eval mismatch & data leakage** (if relevant).
5. **Memory** — anything that won't fit in 16 GB or scales badly with batch×seq.
6. **Readability** — prefer simple, explicit PyTorch.

Output: a short prioritized list (most important first), each with *why* it matters and a
concrete suggestion. End with one **test** I should add.
