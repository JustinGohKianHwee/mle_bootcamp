"""GPU sanity check — allocate a tensor, run a matmul, report memory.

Fails *gracefully* with guidance if torch or CUDA is unavailable.

Run:  python scripts/check_gpu.py
"""

from __future__ import annotations


def main() -> int:
    try:
        import torch
    except ImportError:
        print("torch is not installed.")
        print("Install the CUDA build via the official selector:")
        print("  https://pytorch.org/get-started/locally/")
        return 1

    print(f"torch {torch.__version__} (built with CUDA {torch.version.cuda})")

    if not torch.cuda.is_available():
        print("\nCUDA is NOT available to PyTorch.")
        print("Likely causes:")
        print("  - a CPU-only torch wheel was installed (torch.version.cuda is None)")
        print("  - GPU driver missing/too old; check `nvidia-smi`")
        print("See docs/local_gpu_setup.md (Troubleshooting).")
        return 1

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"\nGPU            : {torch.cuda.get_device_name(dev)}")
    print(f"Compute cap.   : {props.major}.{props.minor}")
    print(f"Total VRAM     : {props.total_memory / 1024**3:.2f} GB")
    print(f"SM count       : {props.multi_processor_count}")

    # Small allocation + matmul to confirm the device actually works.
    x = torch.randn(2048, 2048, device=dev)
    y = x @ x
    torch.cuda.synchronize()
    print(f"\nmatmul OK      : {tuple(y.shape)} on {y.device}")
    print(f"mem allocated  : {torch.cuda.memory_allocated(dev) / 1e6:.1f} MB")
    print(f"mem reserved   : {torch.cuda.memory_reserved(dev) / 1e6:.1f} MB")

    del x, y
    torch.cuda.empty_cache()
    print("\nOK — GPU is usable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
