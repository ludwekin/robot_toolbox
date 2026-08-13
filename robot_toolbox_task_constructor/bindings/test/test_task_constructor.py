"""Smoke tests for the robot_toolbox.task_constructor package."""

import numpy as np
import pytest

from robot_toolbox.task_constructor import core, stages

# Imported lazily so tests that do not need the models still run when the
# example models package is unavailable.
_model_data = None


@pytest.fixture(scope="module")
def model_data():
    global _model_data
    if _model_data is None:
        import sys

        sys.path.insert(0, "robot_toolbox_examples/python")
        from common import get_model_data

        _model_data = get_model_data()["r1_pro_left"]
    return _model_data


def test_gripper_union_merge(model_data):
    """Gripper + arm stages merge into a single multi-joint trajectory."""
    task = core.Task(model_data=model_data, name="test", dt=0.01)
    task.add(stages.CurrentState("current"))
    task.add(stages.Gripper("open_gripper", "open", duration=0.5))
    task.add(stages.Gripper("close_gripper", "close", wait=0.3))
    task.plan()

    plan = task.result
    traj = plan.merged_trajectory()

    assert "left_gripper_finger_joint1" in traj.joint_names
    assert traj.positions[0].shape == (len(traj.joint_names),)
    # Gripper must actually move: open (0.05) then close (0.02).
    gi = traj.joint_names.index("left_gripper_finger_joint1")
    gripper = np.array(traj.positions)[:, gi]
    assert np.max(gripper) > 0.04
    assert np.abs(gripper[-1] - 0.02) < 1e-6


def test_export_gripper_npz(model_data, tmp_path):
    """Export produces a valid npz including the gripper joints."""
    task = core.Task(model_data=model_data, name="test", dt=0.01)
    task.add(stages.CurrentState("current"))
    task.add(stages.Gripper("open_gripper", "open", duration=0.5))
    task.plan()

    out = tmp_path / "task.npz"
    task.result.export(str(out))

    data = np.load(out)
    assert data["positions"].shape[1] == 9
    assert "left_gripper_finger_joint1" in list(data["joint_names"])


def test_arm_only_backwards_compatible(model_data):
    """An arm-only task still exports a group-space (7-joint) trajectory."""
    task = core.Task(model_data=model_data, name="test", dt=0.01)
    task.add(stages.CurrentState("current"))
    task.add(stages.MoveToJoint("jt", task.home_configuration().tolist()))
    task.plan()

    traj = task.result.merged_trajectory()
    assert len(traj.joint_names) == 7
    assert traj.positions[0].shape == (7,)
