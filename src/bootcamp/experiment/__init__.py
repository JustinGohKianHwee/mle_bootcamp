"""Experiment workflow: config -> run -> run-folder artifacts -> run-vs-run comparison.

Small, explicit, JSON-configured foundation (Day 11). Not an MLOps framework — see
docs/bootcamp/ROADMAP.md "Future direction" for what this may become post-bootcamp.

Import submodules explicitly (they pull torch): e.g. `from bootcamp.experiment.runner
import run_experiment`. `config` and `run_folder` are torch-free.
"""
