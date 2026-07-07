# Day 11 — Experiment workflow consolidation + Phase 2 closeout

_Phase 2 (Recommender-system foundations). Date: 2026-07-08._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). **Closes Phase 2.**
Claude-scaffolded (workflow/IO/config/reports), reusing the Day-8 metrics and Day-10A slicing.

---

## 1. Concept notes

- **Config-driven experiment workflow:** an experiment is now a **JSON config** (data, model,
  sampler, train, eval, output, seed, device), not hardcoded constants. One command runs it;
  the config is snapshotted with the results so a run is reproducible from its own folder.
- **Run-folder contract:** each run writes a self-describing directory
  `outputs/<run_id>/` with `config.json` (resolved snapshot), `metrics.json` (global),
  `slice_metrics.json` (per-slice), `eval_report.md` (human-readable), and optional
  `predictions.jsonl`. One stable format → any later reader/comparer/dashboard parses it.
- **Baseline vs candidate comparison:** `compare_runs` reads two run folders and reports
  **candidate − baseline** global deltas plus the Day-10A worst-slice regressions — the
  standard "did my change actually help, and where did it hurt?" question.
- **Why this matters for Forge/backtest-style ML engineering:** real model forks are judged
  by *reproducible* offline experiments — same config → same numbers, diffed against a
  baseline, read at the slice level. This day builds exactly that loop (config → run folder →
  compare report) so an experiment is auditable, not a one-off script run.
- **A thin slice of the future platform, not the platform:** this is the smallest useful
  foundation the [future training-playground platform](ROADMAP.md#future-direction) needs —
  configs + run folders + comparison — with named seams (`predictions.jsonl`, reserved
  artifact names) but **no** framework, server, or registry.

## 2. Paper / report connections

- **DataComp-LM lens (study guide ch.4):** DataComp-LM's core lesson is that **data mixture,
  filtering, and sampling are first-class experiment variables** — often mattering more than
  the model. So the config makes `data`, `sampler` (random vs impression negatives), and
  `eval` explicit, versioned inputs, and the run folder records exactly which ones produced a
  number. Reproducibility is a prerequisite for trusting any data/sampling comparison.
- **Study guide ch.16 (debugging a failed fork/backtest):** production ML debugging needs
  **metrics + slices + reports + data discipline**, not a single global number. Day 11
  operationalizes that: every run emits slice metrics and a report; every comparison surfaces
  slice regressions with deterministic ordering.

## 3. Implementation summary

`src/bootcamp/experiment/` (new package):
- `config.py` — stdlib-JSON, torch-free. Nested frozen dataclasses
  (`Data/Model/Sampler/Train/Eval/Output` + `ExperimentConfig`), strict validation
  (enums, positive ints, ranges, **unknown-key rejection**), `to_dict()` snapshot. Reserved
  future seams (`data.path`, `model.checkpoint_path`, `eval.holdout_frac`) are rejected until
  implemented.
- `pipeline.py` — the Day-10B training/eval logic **promoted out of the script** (behavior
  preserved; signatures generalized to primitives; `POSITIVE_ACTIONS` hoisted to a constant).
  `build_examples_for_negative_source`, `featurize_examples`, `build_ranker`, `train_ranker`
  (returns per-epoch losses), `predict_scores`, `make_prediction_rows`, `group_rows_all_slices`,
  and `train_and_evaluate(...) -> TrainEvalResult`.
- `run_folder.py` — pure IO: `write_run_folder` / `read_run_folder`, `SliceMetrics`
  (de)serialization (handles `auc=None`). Reserved-but-unwritten: `checkpoints/`,
  `loss_curve.csv`, `gpu_profile.json`.
- `runner.py` — `run_experiment(config) -> run_dir`: resolve device, seed, generate data,
  `train_and_evaluate`, compute slice metrics, render a per-run report, snapshot resolved config.
- `compare.py` — `compare_run_folders(baseline, candidate)` (read-only, candidate − baseline
  global deltas + Day-10A slice comparison/diagnosis, deterministic ties) + `render_compare_report`.
- Scripts: `scripts/run_day11_experiment.py --config …`;
  `scripts/compare_runs.py --baseline … --candidate … [--out] [--top-k]`.
- Configs: `configs/day11_random.json`, `configs/day11_impression.json` (differ only in
  `sampler.negative_source`).
- **Day-10B script is now a thin wrapper** around the promoted pipeline (original two-run
  comparison behavior preserved). A small torch-free slice registry
  (`SLICE_KEY_FNS`/`KNOWN_SLICES`) was **added** to `debugging/experiment_slices.py` (an
  addition, not a move) so config-validation and pipeline share one source of truth.

## 4. Test / profiling summary

- New tests → **22 passed**: `test_experiment_config.py` (load/validate, defaults,
  unknown-key/enum/range rejection, `to_dict` round-trip), `test_run_folder.py` (IO round-trip,
  `auc=None`, optional predictions, expected files), `test_compare_runs.py` (candidate−baseline
  deltas, **deterministic tie order**, report sections, **no mutation**),
  `test_experiment_reproducibility.py` (same seed → identical `metrics.json` on CPU; run-folder
  files written; resolved device recorded).
- **Full suite → 250 passed.**
- CLI smoke (tiny config): both `run_day11_experiment.py` runs produced complete run folders
  (all five artifacts) and `compare_runs.py` produced global deltas + `compare_report.md`.
- **`outputs/` remains git-ignored** (`.gitignore: outputs/*`), so no generated run folders are
  committed; `configs/` is tracked (source).

## 5. Limitations / deferred topics

- **No shared held-out eval yet** — per-run evaluation is still **in-sample** (Day-10B
  behavior). The shared fixed held-out set is a **deferred, manual-first modeling fix**; the
  run-folder + `predictions.jsonl` seam is designed to receive it.
- **No Hydra/OmegaConf** — JSON is the Day-11 **schema prototype**; a richer config engine is a
  future platform decision, not now.
- **No `checkpoints/` / `loss_curve.csv` / `gpu_profile.json`** artifacts (names reserved only).
- **No dashboard / server / queue / model registry / real dataset ingestion / multi-GPU.**
- **`debugging/` → `evaluation/` rename deferred** (naming-only decision recorded in STATE).

## 6. Explain-back Q&A

1. **Why JSON now?** It's dependency-free (stdlib), strict, trivially diffable, and doubles as
   the run-folder `config.json` snapshot. Good enough for the Day-11 schema.
2. **Why not Hydra yet?** Hydra/OmegaConf is a heavy config framework; adopting it now would be
   overengineering a workflow that has one model type and a flat schema. JSON prototypes the
   schema so a future engine can adopt it.
3. **Why promote pipeline logic out of scripts?** Scripts aren't importable/testable cleanly;
   moving the Day-10B logic into `experiment/pipeline.py` lets both the Day-10B wrapper and the
   Day-11 runner share one implementation and gives it unit tests.
4. **Why snapshot the resolved config?** So a run folder is self-describing and reproducible —
   including the *resolved* device (`auto → cpu/cuda`) and seed — without needing the original
   config file.
5. **Why `predictions.jsonl`?** It's the seam a future **shared held-out eval** and any
   re-analysis plug into; per-row scores let you recompute slices/metrics without retraining.
6. **Why compare candidate − baseline?** Negative deltas = regressions, so "most negative first"
   directly surfaces what a change broke; it's the natural fork-vs-baseline framing.
7. **Why do slice metrics matter more than global AUC alone?** A global gain can hide segment
   regressions (sparse users, cold items, high-price); the slice report is where a fork's real
   cost shows up (Day-10A lesson).
8. **What makes this platform-aligned but not overengineered?** It ships the platform's stable
   primitives (config, run folder, compare) with reserved seams, but adds no framework, storage,
   UI, or abstraction the bootcamp doesn't need yet.

## 7. Commit status

Ready. No core-logic changes beyond the approved pipeline promotion; full suite green
(**250 passed**); outputs git-ignored. **Day 11 complete — Phase 2 closed.** Next: Day 12
(BERT4Rec masked-item / Cloze). Suggested message: `day11: add config-driven experiment workflow`.
