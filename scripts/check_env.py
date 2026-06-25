"""Environment check — never crashes, even if torch (or anything optional) is missing.

Run:  python scripts/check_env.py
"""

from __future__ import annotations

import platform
import sys


def _ver(modname: str) -> str:
    try:
        mod = __import__(modname)
        return getattr(mod, "__version__", "(no __version__)")
    except Exception as exc:  # ImportError or anything else — stay graceful
        return f"NOT INSTALLED ({exc.__class__.__name__})"


def main() -> int:
    print("=" * 60)
    print("ml-recsys-bootcamp - environment check")
    print("=" * 60)
    print(f"Python   : {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform : {platform.platform()}")
    print(f"Machine  : {platform.machine()}")
    print("-" * 60)

    for mod in ["numpy", "pandas", "sklearn", "matplotlib", "tqdm", "rich", "pytest"]:
        print(f"{mod:12s}: {_ver(mod)}")

    print("-" * 60)
    torch_ver = _ver("torch")
    print(f"torch       : {torch_ver}")
    if not torch_ver.startswith("NOT INSTALLED"):
        try:
            import torch

            print(f"torch.cuda  : built-with CUDA {torch.version.cuda}")
            print(f"CUDA avail. : {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"GPU         : {torch.cuda.get_device_name(0)}")
        except Exception as exc:
            print(f"(torch present but probing CUDA failed: {exc})")
    else:
        print("  -> install via the official selector: https://pytorch.org/get-started/locally/")

    print("=" * 60)
    print("OK - environment check completed without crashing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
