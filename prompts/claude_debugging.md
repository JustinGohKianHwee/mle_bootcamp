# Prompt — Debugging Helper

> Mentor mode: help me **diagnose**, don't just hand me the fix (unless I ask).

---

I have a bug. Here's the context:

- **Symptom:** <error message / wrong numbers / NaN / loss not decreasing / OOM>
- **What I expected:** <expected behavior>
- **Minimal repro / code:**
  ```python
  <paste>
  ```
- **Environment:** RTX 5070 Ti 16 GB, <precision>, batch=<>, seq=<>.

Please:
1. List the **most likely causes ranked by probability**, with the reasoning for each.
2. Tell me the **fastest diagnostic** to confirm each (print shapes? check `.device`?
   `torch.isfinite`? reduce batch? toggle `.eval()`?).
3. Point me to the **suspect line(s)** — but let me attempt the fix first.

If it's a classic class of bug (shape mismatch, mask sign, train/eval, leakage, AMP NaN,
OOM, async timing), name it so I learn the pattern.
