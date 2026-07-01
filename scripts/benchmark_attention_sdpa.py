"""
Day 5 benchmark: manual attention vs torch.nn.functional.scaled_dot_product_attention.

Goal:
- Compare runtime across sequence lengths.
- Compare peak CUDA memory.
- Check output numerical closeness.
- Learn how attention cost scales with T.

This is a benchmark script, not a pytest file.
Run with:

    $env:PYTHONPATH="src"
    python scripts/benchmark_attention_sdpa.py
"""

import time

import torch
import torch.nn.functional as F

from bootcamp.models.attention import scaled_dot_product_attention, causal_mask


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

def make_qkv(batch_size, num_heads, seq_len, head_dim, device):
    
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    return q,k,v


def run_manual_attention(q, k, v, causal):
    seq_len = q.shape[2]
    if causal:
        mask = causal_mask(seq_len,device=q.device, dtype=q.dtype)
    else:
        mask = None
    
    return scaled_dot_product_attention(q,k,v,mask)


def run_sdpa_attention(q, k, v, causal):
    out = torch.nn.functional.scaled_dot_product_attention(
        query=q,
        key=k,
        value=v,
        is_causal=causal,
        dropout_p=0.0,
    )
    
    return out


def is_cuda_device(device):
    return torch.device(device).type == "cuda"


def synchronize_if_cuda(device):
    """
    If device is CUDA, wait until all queued GPU work is finished.
    """
    if is_cuda_device(device):
        torch.cuda.synchronize(device)


def reset_peak_memory_if_cuda(device):
    """
    Reset CUDA peak memory tracking before benchmarking one function.
    """
    if is_cuda_device(device):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_mb(device):
    """
    Return peak CUDA memory allocated since the last reset.
    """
    if is_cuda_device(device):
        return torch.cuda.max_memory_allocated(device) / 1e6

    return 0.0


def time_function(fn, device, warmup_steps, timed_steps):
    """
    Benchmark a no-argument function.

    Args:
        fn: callable with no args, e.g. lambda: run_manual_attention(q, k, v, causal)
        device: torch.device
        warmup_steps: number of untimed runs
        timed_steps: number of timed runs

    Return:
        average milliseconds per function call
    """
    for _ in range(warmup_steps):
        fn()
    synchronize_if_cuda(device)
    start_time = time.perf_counter()

    for _ in range(timed_steps):
        fn()

    synchronize_if_cuda(device)
    end_time = time.perf_counter()
    avg_seconds = (end_time - start_time) / timed_steps
    avg_ms = avg_seconds * 1000.0

    return avg_ms


def benchmark_one_shape(
    batch_size,
    num_heads,
    seq_len,
    head_dim,
    causal,
    device,
    warmup_steps,
    timed_steps,
):
    """
    Steps:
        1. Create q, k, v.
        2. Run manual attention once and SDPA once.
        3. Compute max_abs_diff.
        4. Measure manual runtime and peak memory.
        5. Measure SDPA runtime and peak memory.
        6. Return a dictionary with results.

    Suggested returned keys:
        "seq_len"
        "causal"
        "manual_ms"
        "sdpa_ms"
        "manual_peak_mem_mb"
        "sdpa_peak_mem_mb"
        "max_abs_diff"
    """
    q, k, v = make_qkv(batch_size,num_heads,seq_len,head_dim,device)
    manual_out = run_manual_attention(q,k,v,causal)
    sdpa_out = run_sdpa_attention(q,k,v,causal)
    max_abs_diff = (manual_out-sdpa_out).abs().max().item()
    del manual_out, sdpa_out
    reset_peak_memory_if_cuda(device)
    manual_fn = lambda: run_manual_attention(q,k,v,causal)
    manual_ms = time_function(manual_fn,device,warmup_steps,timed_steps)
    manual_peak_mem_mb = get_peak_memory_mb(device)
    reset_peak_memory_if_cuda(device)
    sdpa_fn = lambda: run_sdpa_attention(q,k,v,causal)
    sdpa_ms = time_function(sdpa_fn,device,warmup_steps,timed_steps)
    sdpa_peak_mem_mb = get_peak_memory_mb(device)
    return {
        "seq_len": seq_len,
        "causal":causal,
        "manual_ms":manual_ms,
        "sdpa_ms": sdpa_ms,
        "manual_peak_mem_mb":manual_peak_mem_mb,
        "sdpa_peak_mem_mb":sdpa_peak_mem_mb,
        "max_abs_diff":max_abs_diff
    }


def print_results(results):
    header = (
        f"{'seq_len':>8} | "
        f"{'causal':>6} | "
        f"{'manual_ms':>10} | "
        f"{'sdpa_ms':>10} | "
        f"{'manual_mem_MB':>14} | "
        f"{'sdpa_mem_MB':>12} | "
        f"{'max_abs_diff':>13}"
    )

    print(header)
    print("-" * len(header))

    for row in results:
        print(
            f"{row['seq_len']:>8} | "
            f"{str(row['causal']):>6} | "
            f"{row['manual_ms']:>10.4f} | "
            f"{row['sdpa_ms']:>10.4f} | "
            f"{row['manual_peak_mem_mb']:>14.2f} | "
            f"{row['sdpa_peak_mem_mb']:>12.2f} | "
            f"{row['max_abs_diff']:>13.6e}"
        )


def main():
    torch.manual_seed(0)

    device = get_device()

    # Keep these modest first. Increase only after the script works.
    batch_size = 8
    num_heads = 4
    head_dim = 32

    seq_lens = [64, 128, 256, 512]

    warmup_steps = 5
    timed_steps = 20

    results = []

    for causal in [False, True]:
        for seq_len in seq_lens:
            result = benchmark_one_shape(
                batch_size=batch_size,
                num_heads=num_heads,
                seq_len=seq_len,
                head_dim=head_dim,
                causal=causal,
                device=device,
                warmup_steps=warmup_steps,
                timed_steps=timed_steps,
            )
            results.append(result)

    print_results(results)


if __name__ == "__main__":
    main()