"""Reproducible seeding across random / numpy / torch.

Torch and numpy are imported lazily/optionally so this module (and the package) can be
imported in a bare environment where only the stdlib is available.
"""

from __future__ import annotations

import os
import random


def seed_everything(seed: int = 42, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch RNGs.

    Parameters
    ----------
    seed:
        The seed value to use everywhere.
    deterministic:
        If True, also request deterministic cuDNN behavior (slower, more reproducible).

    Returns
    -------
    int
        The seed that was set (handy for logging).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
