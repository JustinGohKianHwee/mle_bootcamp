# Local GPU Setup — RTX 5070 Ti (16 GB)

Goal: a reliable single-GPU PyTorch environment for small training, profiling, and
inference experiments. **No multi-GPU/cluster assumptions.**

> The RTX 5070 Ti is a recent (Blackwell-class) consumer card. New GPUs often need a
> **recent CUDA build of PyTorch** and an up-to-date driver. Always pick the wheel from
> the official selector rather than copying a stale command.

---

## 1. OS choices

You can use any of these on Windows 11:

- **Native Windows + venv** — simplest; works well for single-GPU PyTorch. Recommended
  to start.
- **WSL2 (Ubuntu)** — closer to Linux tooling (NCCL, some profilers behave better).
  Install the NVIDIA driver on *Windows*; do **not** install a separate driver inside
  WSL. Install the CUDA toolkit inside WSL only if you need to compile kernels.
- **Native Linux** — most parity with production stacks.

For this bootcamp, native Windows is fine; switch to WSL2 if a tool misbehaves.

## 2. Python

- Use **Python 3.10+** (developed on 3.11). Create an isolated venv:

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# WSL/Linux:           source .venv/bin/activate
```

## 3. Install PyTorch (do this FIRST, before requirements.txt)

1. Open the **official selector**: <https://pytorch.org/get-started/locally/>
2. Choose: Stable · your OS · Pip · Python · the **CUDA** compute platform that matches
   (or is older-or-equal to) your installed driver.
3. Run the command it gives you. It looks like
   `pip install torch --index-url https://download.pytorch.org/whl/cuXXX`
   — **the `cuXXX` must come from the selector**, not from this doc.
4. Then: `pip install -r requirements.txt` and `pip install -e .`

> If a stable CUDA wheel doesn't yet support your card, you may need a **nightly** build
> (the selector has a "Preview (Nightly)" option). Try stable first.

## 4. Verify the driver

```bash
nvidia-smi
```

You should see the GPU name, driver version, CUDA *runtime* version, and VRAM. If this
fails, fix the driver before touching PyTorch.

## 5. Verify PyTorch sees the GPU

Run the bundled script (graceful if CUDA is missing):

```bash
python scripts/check_gpu.py
```

Or interactively:

```python
import torch
print(torch.__version__)
print(torch.version.cuda)                 # CUDA the wheel was built with
print(torch.cuda.is_available())          # must be True
print(torch.cuda.get_device_name(0))      # e.g. "NVIDIA GeForce RTX 5070 Ti"
props = torch.cuda.get_device_properties(0)
print(props)                              # total_memory, multi_processor_count, ...
print(props.major, props.minor)          # compute capability
```

## 6. Memory allocation sanity test

```python
import torch
x = torch.randn(4096, 4096, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("allocated MB:", torch.cuda.memory_allocated() / 1e6)
print("reserved  MB:", torch.cuda.memory_reserved() / 1e6)
del x, y
torch.cuda.empty_cache()
```

If this runs and reports memory, your stack is healthy.

---

## Troubleshooting

### PyTorch not detecting CUDA (`is_available()` is False)
- You likely installed a **CPU-only** wheel. Reinstall using the selector's CUDA command.
  Check with `python -c "import torch; print(torch.version.cuda)"` — `None` means CPU build.
- Verify the venv is the one you're running (`which python` / `where python`).

### Wrong CUDA wheel
- `torch.version.cuda` should be ≤ the CUDA runtime shown by `nvidia-smi`. If the wheel's
  CUDA is newer than your driver supports, upgrade the driver or pick an older wheel.

### Driver too old / unsupported card
- New cards (Blackwell) need recent drivers. Update via NVIDIA's site/GeForce Experience.
- If stable wheels lack support, use the **nightly** PyTorch build temporarily.

### CUDA out of memory (OOM)
- Reduce **batch size** and **sequence length** first (memory ≈ batch × seq² for attention).
- Use mixed precision (AMP/BF16) — see [gpu_training_and_serving_plan.md](gpu_training_and_serving_plan.md).
- `torch.cuda.empty_cache()` between experiments; delete tensors you no longer need.
- Inspect with `print(torch.cuda.memory_summary())`.
- Avoid accumulating history: wrap eval in `with torch.no_grad():`.

### Using CPU accidentally
- Check `next(model.parameters()).device` and your tensors' `.device`.
- Centralize a `device = "cuda" if torch.cuda.is_available() else "cpu"` and `.to(device)`
  everything; don't hardcode `cpu`.

### Mixed-precision instability (NaNs/Inf)
- Prefer **BF16** over FP16 on this card — wider dynamic range, usually no loss scaler.
- For FP16, use `torch.cuda.amp.GradScaler`.
- Keep reductions/softmax/loss in FP32; check for `inf`/`nan` with
  `torch.isfinite(loss).all()`.
- Lower the learning rate if AMP destabilizes early training.
