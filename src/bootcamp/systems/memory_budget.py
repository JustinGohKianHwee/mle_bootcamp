"""Training memory budget calculator (Days 10–11, 16).

MANUAL-FIRST. Estimate VRAM for training a transformer:
    total ≈ parameters + gradients + optimizer_state + activations

Rules of thumb (per parameter):
    - weights:        bytes_per_param (4 fp32, 2 bf16/fp16)
    - gradients:      bytes_per_param
    - Adam state:     2 * 4 bytes (m, v in fp32)  → 8 bytes
    => Adam fp32 ≈ 16 bytes/param;  mixed-precision varies.
Activations scale with batch * seq (and seq^2 for naive attention) — often dominant.

Use this to explain on Day 16 what fits for 1B/7B/70B on one 16 GB card (spoiler: not 7B
full fine-tune) and what ZeRO/FSDP would change.
"""

from __future__ import annotations


def training_memory_bytes(
    n_params: int,
    bytes_per_param: int = 4,
    optimizer: str = "adam",
    activation_bytes: int = 0,
):
    """Estimate total training memory in bytes.

    TODO(Day 11/16):
      - weights + gradients = 2 * n_params * bytes_per_param  (adjust for mixed precision)
      - optimizer: adam -> +8 bytes/param (fp32 m,v); sgd -> +0
      - add activation_bytes (estimate separately; see activation_memory_bytes)
    Return the components too, so the breakdown is visible.
    """
    raise NotImplementedError("TODO(Day 11/16): implement training_memory_bytes")


def activation_memory_bytes(batch, seq_len, d_model, n_layers, bytes_per_elem=2):
    """Rough activation-memory estimate for a transformer forward pass.

    TODO(Day 11): a simple proportional model (e.g. ~ batch*seq*d_model*n_layers*const).
    The point is the *scaling*, not exactness — vary batch/seq and watch it grow.
    """
    raise NotImplementedError("TODO(Day 11): implement activation_memory_bytes")
