"""Compatibility runner for evaluation modules moved under evals/."""
import importlib
import runpy
import sys


def dispatch(import_name: str, module: str) -> None:
    if import_name == "__main__":
        runpy.run_module(module, run_name="__main__")
    else:
        sys.modules[import_name] = importlib.import_module(module)
