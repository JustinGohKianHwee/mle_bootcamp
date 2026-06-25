"""Environment tests: the package and its pure-Python pieces import cleanly.

These must pass even when torch / numpy are not installed.
"""


def test_package_imports():
    import bootcamp

    assert isinstance(bootcamp.__version__, str)


def test_utils_import_and_seed():
    from bootcamp.utils import seed_everything

    # seed_everything works with only the stdlib present (torch/numpy optional).
    assert seed_everything(123) == 123


def test_subpackages_importable():
    # Importing the package modules should not require torch at import time.
    import importlib

    for mod in [
        "bootcamp.data",
        "bootcamp.models",
        "bootcamp.training",
        "bootcamp.metrics",
        "bootcamp.systems",
        "bootcamp.utils",
    ]:
        importlib.import_module(mod)
