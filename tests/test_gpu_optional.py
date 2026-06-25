"""GPU tests that skip gracefully when torch/CUDA are unavailable."""

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matmul_runs():
    dev = torch.device("cuda:0")
    x = torch.randn(256, 256, device=dev)
    y = x @ x
    torch.cuda.synchronize()
    assert y.shape == (256, 256)
    assert y.device.type == "cuda"


def test_gpu_info_is_graceful():
    # Should return a dict and never raise, with or without a GPU.
    from bootcamp.systems.gpu_info import get_gpu_info

    info = get_gpu_info()
    assert isinstance(info, dict)
    assert "available" in info
