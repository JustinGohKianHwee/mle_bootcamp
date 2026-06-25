# Prompt — Deployment / Serving Review

---

Review the **serving/inference** implications of this model or change (target: single 16 GB
GPU local serving; concepts should generalize to production).

```python
<paste model / inference code, or describe the setup>
```

Details: model size <>, context length <>, batch/concurrency <>, precision <>.

Analyze:
1. **Memory at inference** — params + KV cache + activations. Use the KV-cache math; will
   it fit in 16 GB at the target context/batch?
2. **Latency/throughput** — batching strategy, prefill vs decode, where the bottleneck is.
3. **KV-cache growth** — with context and concurrency; would GQA/MQA help?
4. **Precision/quantization** — options to shrink memory and their quality/calibration risk.
5. **Train/serve consistency** — any train/eval mismatch, calibration drift, or feature
   skew that would hurt online?
6. **Failure modes** — OOM under load, long-context blowup, cold start.

Give a prioritized list with concrete mitigations. Flag anything that looks fine offline
but would break online.
