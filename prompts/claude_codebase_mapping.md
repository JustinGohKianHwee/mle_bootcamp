# Prompt — Codebase Mapping / Exploration

> For quickly orienting in an unfamiliar ML codebase (this repo as it grows, or external
> code you're studying).

---

Help me build a mental map of this codebase: **<repo/path>**.

1. **High-level structure** — what are the main packages/modules and their
   responsibilities? Draw the dependency flow in text.
2. **Entry points** — where does training start? inference? data loading? config?
3. **Data path** — trace a batch from raw/synthetic data → model input → loss.
4. **Model path** — where are the core components (attention, blocks, heads) and how are
   they composed?
5. **The 5 files I should read first** to understand it, in order, and why.
6. **Conventions** — shapes, naming, device handling, config patterns.
7. **Unknowns / risks** — what looks confusing, under-tested, or likely to bite me.

Be concrete with `file:line` references. Don't summarize everything — prioritize what
gets me productive fastest.
