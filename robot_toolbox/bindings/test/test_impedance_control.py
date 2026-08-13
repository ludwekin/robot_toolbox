"""
Unit tests for the Cartesian impedance controller bindings.
"""

from pathlib import Path

import numpy as np
import pytest

from robot_toolbox.core import Scene
from robot_toolbox.control import ImpedanceControlOptions, ImpedanceController
from robot_toolbox.example_models import get_install_prefix


@pytest.fixture
def ur5_scene() -> Scene:
    robot_toolbox_examples_dir = Path(get_install_prefix()) / "share"
    robot_toolbox_models_dir = (
        robot_toolbox_examples_dir / "robot_toolbox_example_models" / "models"
    )
    urdf_path = robot_toolbox_models_dir / "ur_robot_model" / "ur5_gripper.urdf"
    srdf_path = robot_toolbox_models_dir / "ur_robot_model" / "ur5_gripper.srdf"
    package_paths = [robot_toolbox_examples_dir]
    yaml_config_path = robot_toolbox_models_dir / "ur_robot_model" / "ur5_config.yaml"

    return Scene("test_scene", urdf_path, srdf_path, package_paths, yaml_config_path)


def test_invalid_frame_raises(ur5_scene: Scene) -> None:
    with pytest.raises(RuntimeError):
        ImpedanceController(ur5_scene, "does_not_exist")


def test_zero_error_produces_gravity_torques(ur5_scene: Scene) -> None:
    controller = ImpedanceController(ur5_scene, "tool0")

    q = np.array([0.0, -np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0, -np.pi / 2.0, 0.0])
    v = np.zeros(6)
    desired_pose = ur5_scene.forwardKinematics(q, "tool0")

    tau = controller.computeTorques(q, v, desired_pose)

    assert tau.shape == (6,)
    assert np.linalg.norm(controller.getCartesianError()) < 1e-6
    # Only gravity compensation remains when the pose error vanishes.
    assert np.allclose(tau, controller.getGravityTorques())


def test_position_error_produces_stiffness_force(ur5_scene: Scene) -> None:
    options = ImpedanceControlOptions()
    options.translational_stiffness = np.eye(3) * 200.0
    controller = ImpedanceController(ur5_scene, "tool0", options)

    q = np.array([0.0, -np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0, -np.pi / 2.0, 0.0])
    v = np.zeros(6)
    desired_pose = ur5_scene.forwardKinematics(q, "tool0")
    desired_pose[0, 3] += 0.05  # 5 cm step along world +x

    force = controller.computeCartesianForce(q, v, desired_pose)

    np.testing.assert_allclose(force[:3], np.array([10.0, 0.0, 0.0]), atol=1e-6)
    np.testing.assert_allclose(force[3:], np.zeros(3), atol=1e-6)


def test_options_roundtrip(ur5_scene: Scene) -> None:
    controller = ImpedanceController(ur5_scene, "tool0")

    options = controller.getOptions()
    options.translational_stiffness = np.eye(3) * 500.0
    options.gravity_compensation = False
    controller.setOptions(options)

    updated = controller.getOptions()
    np.testing.assert_allclose(updated.translational_stiffness, np.eye(3) * 500.0)
    assert updated.gravity_compensation is False


def test_jacobian_and_pose_cached(ur5_scene: Scene) -> None:
    controller = ImpedanceController(ur5_scene, "tool0")

    q = np.array([0.0, -np.pi / 2.0, np.pi / 2.0, -np.pi / 2.0, -np.pi / 2.0, 0.0])
    v = np.zeros(6)
    desired_pose = ur5_scene.forwardKinematics(q, "tool0")

    controller.computeTorques(q, v, desired_pose)

    assert controller.getJacobian().shape == (6, 6)
    np.testing.assert_allclose(controller.getEndEffectorPose(), desired_pose, atol=1e-9)
    assert controller.getEndEffectorFrame() == "tool0"
