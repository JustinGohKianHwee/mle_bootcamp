"""GPU & systems tooling: device info, memory/KV-cache calculators, batching, profiling.

Pure-math calculators (memory_budget, kv_cache_calculator) need no GPU. gpu_info and
gpu_profiler use torch when available. See docs/gpu_training_and_serving_plan.md.
"""
