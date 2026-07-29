"""
Basic import checks for the core robot_toolbox package.
"""

import importlib
from importlib.metadata import PackageNotFoundError, version

import pytest
from packaging.version import parse


def test_import_robot_toolbox_core() -> None:
    assert importlib.util.find_spec("robot_toolbox.core")
    importlib.import_module("robot_toolbox.core")


def test_robot_toolbox_core_version_attr() -> None:
    import robot_toolbox.core

    ver = robot_toolbox.core.__version__
    assert ver == "0.5.1", "Incorrect robot_toolbox-core version in module attribute"


def test_robot_toolbox_core_version_metadata() -> None:
    # Distribution metadata only exists for pip/wheel installs. CMake/colcon
    # installs (e.g. pixi) place the package on the path without a .dist-info,
    # so skip rather than fail when no metadata is registered.
    try:
        meta_version = version("robot_toolbox-core")
    except PackageNotFoundError:
        pytest.skip(
            "robot_toolbox-core distribution metadata not available (non-wheel install)"
        )
    assert meta_version == "0.5.1", "Incorrect robot_toolbox-core version in metadata"


def test_import_pinocchio() -> None:
    assert importlib.util.find_spec("pinocchio")
    pinocchio = importlib.import_module("pinocchio")
    assert parse(pinocchio.__version__) >= parse("4.0.0")
