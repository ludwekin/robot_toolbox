"""
Smoke test that the Python bindings of all robot_toolbox packages are importable.

This catches packaging issues for downstream packages that may use the bindings.
"""

import importlib

import pytest

BINDINGS_MODULES = [
    "robot_toolbox.cartesian_planning",
    "robot_toolbox.core",
    "robot_toolbox.example_models",
    "robot_toolbox.filters",
    "robot_toolbox.optimal_ik",
    "robot_toolbox.rrt",
    "robot_toolbox.simple_ik",
    "robot_toolbox.toppra",
]


@pytest.mark.parametrize("module", BINDINGS_MODULES)
def test_import_bindings(module: str) -> None:
    importlib.import_module(module)
