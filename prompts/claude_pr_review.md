# Prompt — PR Review

> Simulates a senior reviewer on a pull request. Good practice even on a solo repo.

---

Review this change as if it were a PR. Here is the diff (or branch summary):

```diff
<paste git diff or describe the change>
```

PR intent: **<what this PR accomplishes>**.

Review like a senior ML engineer:
1. **Does it do what it claims?** Any correctness gaps vs the stated intent.
2. **Tensor shapes, masks, numerical stability, train/eval, leakage, metrics** — the
   CLAUDE.md checklist, where relevant.
3. **Tests** — are the right cases covered? What's missing?
4. **Memory/perf** — fits 16 GB? scales with batch×seq sanely?
5. **Readability & scope** — is the diff focused? naming/docstrings/shape annotations?
6. **Commit message** — does it follow the repo's style?

Output: **blocking issues**, then **non-blocking suggestions**, then a verdict
(approve / request changes). For foundational logic, point me at problems rather than
rewriting unless I ask.
