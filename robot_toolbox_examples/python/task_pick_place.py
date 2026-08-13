#!/usr/bin/env python3
"""Pick-and-place Cartesian task, expressed as task-constructor stages.

A generic multi-phase pick-and-place built from a few reusable stages.
Replace the waypoint poses (and optionally the robot model) to define a new
task without rewriting the planning/validation/export/visualization boilerplate.

    task = core.Task(model_data=md, name="pick_place")
    task.add(stages.CurrentState("current"))
    task.add(stages.MoveTo("pre_task", target=t_pre))
    task.add(stages.MoveTo("grasp", target=t_grasp))
    task.add(stages.Gripper("close_gripper", "close", wait=0.5))
    task.add(stages.MoveTo("retreat", target=t_retreat))
    task.add(stages.MoveTo("place", target=t_place))
    task.add(stages.Gripper("open_gripper", "open"))
    task.plan()

Usage:
    PYTHONPATH="" pixi run python task_pick_place.py
    PYTHONPATH="" pixi run python task_pick_place.py --model ur5
    PYTHONPATH="" pixi run python task_pick_place.py --list-models
"""

import sys

import tyro
import numpy as np
import pinocchio as pin

from common import get_model_data
from robot_toolbox.task_constructor import core, stages


def main(
    model: str = "r1_pro_left",
    out: str = "pick_place.npz",
    max_linear_speed: float = 0.15,
    max_angular_speed: float = 1.0,
    max_linear_acceleration: float = 2.0,
    max_angular_acceleration: float = 8.0,
    max_position_error: float = 0.02,
    max_orientation_error: float = 0.1,
    velocity_scale: float = 1.0,
    acceleration_scale: float = 1.0,
    dt: float = 0.01,
    hold_duration: float = 0.5,
    grasp_depth: float = 0.10,
    lateral_offset: float = 0.08,
    host: str = "localhost",
    port: str = "8000",
    list_models: bool = False,
    visualize: bool = True,
):
    available_models = list(get_model_data().keys())
    if list_models:
        print("Available robot models:")
        for m in available_models:
            print(f"  {m}")
        return
    if model not in available_models:
        print(f"Unknown model {model!r}. Available: {available_models}")
        sys.exit(1)

    md = get_model_data()[model]
    task = core.Task(
        model_data=md,
        name="pick_place",
        dt=dt,
        velocity_scale=velocity_scale,
        acceleration_scale=acceleration_scale,
    )
    scene = task.scene

    # --- Target pose ---
    target_rot = pin.rpy.rpyToMatrix(0.0, -np.pi / 2, 0.0)
    home_pos = scene.forwardKinematics(
        task.home_configuration(), task.tip_frame, task.base_link
    )[:3, 3]

    # --- Waypoint poses ---
    t_pre = stages.make_tform(target_rot, home_pos + np.array([lateral_offset, 0.0, -0.10]))
    t_grasp = stages.make_tform(target_rot, home_pos + np.array([lateral_offset, 0.0, -grasp_depth]))
    t_retreat = t_pre
    t_place = stages.make_tform(target_rot, home_pos + np.array([0.0, -lateral_offset, -grasp_depth]))

    print("=== Target poses (world frame) ===")
    for label, t in [("pre_task", t_pre), ("grasp", t_grasp), ("retreat", t_retreat), ("place", t_place)]:
        print(f"  {label:<10s}: [{t[0, 3]:.3f}, {t[1, 3]:.3f}, {t[2, 3]:.3f}]")

    # --- Declare the task as stages ---
    task.add(stages.CurrentState("current"))
    task.add(stages.Gripper("open_gripper_start", "open", duration=0.5))
    task.add(
        stages.MoveTo(
            "pre_task",
            t_pre,
            max_linear_speed=max_linear_speed,
            max_angular_speed=max_angular_speed,
            max_linear_acceleration=max_linear_acceleration,
            max_angular_acceleration=max_angular_acceleration,
            max_position_error=max_position_error,
            max_orientation_error=max_orientation_error,
        )
    )
    task.add(stages.MoveTo("grasp", t_grasp))
    task.add(stages.Gripper("close_gripper", "close", wait=hold_duration))
    task.add(stages.MoveTo("retreat", t_retreat))
    task.add(stages.MoveTo("place", t_place))
    task.add(stages.Gripper("open_gripper", "open", wait=hold_duration))

    # --- Run ---
    task.plan()
    if not task.solutions:
        sys.exit(1)

    plan = task.result
    plan.summary()

    traj = plan.export(out)
    if visualize:
        plan.plot(title=f"{model} — Pick and Place Task")
        viz, traj = plan.visualize(traj=traj, host=host, port=port)
        plan.playback(traj=traj, viz=viz, dt=dt)


if __name__ == "__main__":
    tyro.cli(main)
