"""GPU device information (Day 10).

Diagnostic helper used by scripts/check_gpu.py. Imports torch lazily and degrades
gracefully when CUDA/torch is unavailable.
"""

from __future__ import annotations

from typing import Any, Dict


def get_gpu_info(device: int = 0) -> Dict[str, Any]:
    """Return a dict describing the CUDA device, or a reason it's unavailable.

    Keys when available: name, total_memory_gb, multi_processor_count,
    compute_capability, torch_version, cuda_version.
    """
    info: Dict[str, Any] = {"available": False}
    try:
        import torch
    except ImportError:
        info["reason"] = "torch not installed"
        return info

    info["torch_version"] = torch.__version__
    info["cuda_version"] = torch.version.cuda
    if not torch.cuda.is_available():
        info["reason"] = "torch.cuda.is_available() is False (CPU-only wheel or no GPU)"
        return info

    props = torch.cuda.get_device_properties(device)
    info.update(
        available=True,
        name=torch.cuda.get_device_name(device),
        total_memory_gb=round(props.total_memory / 1024**3, 2),
        multi_processor_count=props.multi_processor_count,
        compute_capability=f"{props.major}.{props.minor}",
    )
    return info
