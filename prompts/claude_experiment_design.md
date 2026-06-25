# Prompt — Experiment Design

---

Help me design a clean experiment (single 16 GB GPU, synthetic data only).

- **Question/hypothesis:** <e.g. "BF16 training matches FP32 quality at higher throughput">
- **Models/components involved:** <>
- **What I can vary:** <seq length / batch / precision / negatives / model size>

Please:
1. State the **hypothesis** crisply and the **metric(s)** that would confirm/refute it
   (offline metric + a systems metric like ms/step or VRAM).
2. Define **controls and variables** — what to hold fixed (seed, data, steps) vs sweep.
3. Propose a **minimal sweep** that fits in 16 GB and runs quickly.
4. Note **confounders / pitfalls** (warmup, `cuda.synchronize`, caching, variance across
   seeds, leakage).
5. Specify the **results table** columns and what a "win" looks like.

Keep it small and decisive. Don't write the full training code unless I ask — an outline
is fine.
