#!/usr/bin/env python3
"""R1 Pro lawnmower Cartesian task, expressed as task-constructor stages.

Equivalent to ``example_cartesian_planning_r1pro.py`` but declares the task
declaratively instead of hand-writing the whole planning pipeline:

    task = core.Task(model_data=md, name="r1pro_lawnmower")
    task.initial_config = q_zero_full
    task.add(stages.CurrentState("current"))
    task.add(stages.MoveToJoint("approach", q_pattern_full))
    task.add(stages.MoveThroughPoses("lawnmower", pattern_poses))
    task.plan()

The framework handles: scene construction, per-stage geometric planning,
segment merging, TOPP-RA time parameterization, joint-limit validation,
.npz export, plotting and Viser playback.

Usage:
    PYTHONPATH="" pixi run python task_lawnmower.py
    PYTHONPATH="" pixi run python task_lawnmower.py --path-size 0.25 --path-plane y-z
"""

import sys

import tyro
import numpy as np
import pinocchio as pin

from common import get_model_data
from robot_toolbox.cartesian_planning import CartesianSpeedMode
from robot_toolbox.task_constructor import core, stages

_PATH_PLANE_DIRS = {
    "x-y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "x-z": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "y-z": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-y+z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "-y-z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
}

Q_ZERO = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def lawnmower_poses(
    anchor_pos: np.ndarray,
    path_size: float,
    path_num_passes: int,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    target_rot: np.ndarray,
) -> list[np.ndarray]:
    """Boustrophedon (lawnmower) waypoint poses in the ``base_link`` frame."""
    poses = []
    for i in range(path_num_passes):
        v = path_size * i / (path_num_passes - 1) if path_num_passes > 1 else 0.0
        u_values = (0.0, path_size) if i % 2 == 0 else (path_size, 0.0)
        for u in u_values:
            pose = np.eye(4)
            pose[:3, :3] = target_rot
            pose[:3, 3] = anchor_pos + u * u_dir + v * v_dir
            poses.append(pose)
    return poses


def main(
    out: str = "r1pro_lawnmower.npz",
    max_linear_speed: float = 0.05,
    max_angular_speed: float = 0.3,
    max_linear_acceleration: float = 0.5,
    max_angular_acceleration: float = 2.0,
    max_position_error: float = 0.02,
    max_orientation_error: float = 0.1,
    velocity_scale: float = 1.0,
    acceleration_scale: float = 1.0,
    dt: float = 0.01,
    path_plane: str = "-y+z",
    path_size: float = 0.20,
    path_num_passes: int = 5,
    approach_steps: int = 50,
    host: str = "localhost",
    port: str = "8000",
    visualize: bool = True,
):
    md = get_model_data()["r1_pro_left"]
    target_rot = pin.rpy.rpyToMatrix(0.0, -np.pi / 2, 0.0)

    task = core.Task(
        model_data=md,
        name="r1pro_lawnmower",
        dt=dt,
        velocity_scale=velocity_scale,
        acceleration_scale=acceleration_scale,
    )
    scene = task.scene
    group = task.group
    info = scene.getJointGroupInfo(group)

    # Zero configuration: pattern home config with the left arm set to zeros.
    q_pattern_full = task.home_configuration()
    q_zero_full = q_pattern_full.copy()
    for idx, val in zip(info.q_indices, Q_ZERO):
        q_zero_full[idx] = val
    task.initial_config = q_zero_full

    # Pattern anchored at the FK of the pattern (home) configuration.
    pattern_start_pos = scene.forwardKinematics(q_pattern_full, task.tip_frame, task.base_link)[:3, 3]

    if path_plane not in _PATH_PLANE_DIRS:
        print(f"Invalid --path-plane: {path_plane}. Choose from {list(_PATH_PLANE_DIRS)}")
        sys.exit(1)
    u_dir, v_dir = _PATH_PLANE_DIRS[path_plane]

    pattern_poses = lawnmower_poses(
        pattern_start_pos,
        path_size=path_size,
        path_num_passes=path_num_passes,
        u_dir=u_dir,
        v_dir=v_dir,
        target_rot=target_rot,
    )

    print(f"Zero config (arm): {np.round(Q_ZERO, 3)}")
    print(f"Pattern config (arm): {np.round([q_pattern_full[i] for i in info.q_indices], 3)}")
    print(f"Pattern start: [{pattern_start_pos[0]:.3f}, {pattern_start_pos[1]:.3f}, {pattern_start_pos[2]:.3f}]")
    print(f"Pattern waypoints: {len(pattern_poses)}")

    # --- Declare the task as stages ---
    task.add(stages.CurrentState("current"))
    task.add(
        stages.MoveToJoint(
            "approach",
            q_pattern_full,
            num_steps=approach_steps,
        )
    )
    task.add(
        stages.MoveThroughPoses(
            "lawnmower",
            pattern_poses,
            speed_mode=CartesianSpeedMode.TimeOptimal,
            max_linear_speed=max_linear_speed,
            max_angular_speed=max_angular_speed,
            max_linear_acceleration=max_linear_acceleration,
            max_angular_acceleration=max_angular_acceleration,
            max_position_error=max_position_error,
            max_orientation_error=max_orientation_error,
        )
    )

    # --- Run ---
    task.plan()
    if not task.solutions:
        sys.exit(1)

    plan = task.result
    plan.summary()

    traj = plan.export(out)
    if visualize:
        plan.plot(title="R1 Pro Left Arm — Lawnmower Task")
        viz, traj = plan.visualize(traj=traj, host=host, port=port)
        plan.playback(traj=traj, viz=viz, dt=dt)


if __name__ == "__main__":
    tyro.cli(main)
