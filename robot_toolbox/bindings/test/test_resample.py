"""
Unit tests for uniform joint-path resampling.
"""

from pathlib import Path

import pytest
import numpy as np

from robot_toolbox.core import JointTrajectory, Scene
from robot_toolbox.example_models import get_install_prefix
from robot_toolbox.interpolation import resampleJointPathUniform, resampleJointTrajectoryUniform


@pytest.fixture
def test_scene() -> Scene:
    robot_toolbox_examples_dir = Path(get_install_prefix()) / "share"
    robot_toolbox_models_dir = robot_toolbox_examples_dir / "robot_toolbox_example_models" / "models"
    urdf_path = robot_toolbox_models_dir / "ur_robot_model" / "ur5_gripper.urdf"
    srdf_path = robot_toolbox_models_dir / "ur_robot_model" / "ur5_gripper.srdf"
    package_paths = [robot_toolbox_examples_dir]
    yaml_config_path = robot_toolbox_models_dir / "ur_robot_model" / "ur5_config.yaml"

    return Scene("test_scene", urdf_path, srdf_path, package_paths, yaml_config_path)


def test_resample_joint_path_uniform(test_scene: Scene) -> None:
    group_info = test_scene.getJointGroupInfo("arm")
    n_joints = group_info.q_indices.size

    # Dense path sweeping the first joint from 0.0 to 1.0 in small steps.
    dense = []
    for idx in range(21):
        q = np.zeros(n_joints)
        q[0] = idx * 0.05
        dense.append(q)

    resampled = resampleJointPathUniform(test_scene, dense, "arm", 5)

    assert len(resampled) == 5
    # Endpoints are preserved exactly.
    assert resampled[0][0] == pytest.approx(0.0)
    assert resampled[-1][0] == pytest.approx(1.0)
    # Interior points are evenly spaced in arc length.
    for idx in range(4):
        assert resampled[idx + 1][0] - resampled[idx][0] == pytest.approx(0.25)


def test_resample_joint_trajectory_uniform(test_scene: Scene) -> None:
    group_info = test_scene.getJointGroupInfo("arm")
    n_joints = group_info.q_indices.size

    trajectory = JointTrajectory()
    trajectory.joint_names = test_scene.getJointNames()
    trajectory.times = [float(idx) for idx in range(11)]
    trajectory.positions = [np.zeros(n_joints) for _ in range(11)]
    for idx, q in enumerate(trajectory.positions):
        q[0] = idx * 0.1

    resampled = resampleJointTrajectoryUniform(test_scene, trajectory, "arm", 3)

    assert len(resampled) == 3
    assert resampled[0][0] == pytest.approx(0.0)
    assert resampled[1][0] == pytest.approx(0.5)
    assert resampled[2][0] == pytest.approx(1.0)
