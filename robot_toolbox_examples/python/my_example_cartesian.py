#!/usr/bin/env python3
"""自定义圆形笛卡尔路径。"""
import time, tyro, xacro, sys
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer
from common import get_home_configuration, get_model_data
from robot_toolbox.core import Scene, JointConfiguration, CartesianPath
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner, CartesianPlannerOptions, CartesianSpeedMode,
)
from robot_toolbox.visualization import plotJointTrajectory, visualizeJointTrajectory

@tyro.cli
def main(
    model: str = "ur5",
    radius: float = 0.1,
    num_points: int = 60,
    speed_mode: CartesianSpeedMode = CartesianSpeedMode.TimeOptimal,
    dt: float = 0.01,
):
    md = get_model_data()[model]
    pkg = [get_package_share_dir()]
    urdf = xacro.process_file(md.urdf_path).toxml()
    srdf = xacro.process_file(md.srdf_path).toxml()
    scene = Scene("s", urdf=urdf, srdf=srdf, package_paths=pkg,
                  yaml_config_path=md.yaml_config_path)

    q_full = get_home_configuration(scene, md)
    scene.setJointPositions(q_full)

    # ── 自己造一个圆形路径 ──
    tip = md.ee_names[0]
    base = md.base_link
    start = scene.forwardKinematics(q_full, tip, base)
    center = start[:3, 3].copy()
    tforms = []
    for i in range(num_points + 1):
        theta = 2 * np.pi * i / num_points
        pose = start.copy()                    # 姿态保持初始
        pose[0, 3] = center[0] + radius * np.cos(theta)
        pose[1, 3] = center[1] + radius * np.sin(theta)
        tforms.append(pose)
    path = CartesianPath([base], [tip], [tforms])

    # ── 规划（这段永远不用改）──
    opts = CartesianPlannerOptions(
        group_name=md.default_joint_group, dt=dt,
        max_linear_speed=0.2, max_angular_speed=0.5,
        max_position_error=0.005, max_orientation_error=0.05,
        speed_mode=speed_mode,
    )
    planner = CartesianPathPlanner(scene, opts)
    q_start = JointConfiguration(); q_start.positions = q_full

    t0 = time.time()
    traj = planner.plan(path, q_start)
    print(f"规划耗时 {(time.time()-t0)*1e3:.1f} ms, 轨迹时长 {traj.times[-1]:.2f} s")

    # ── 可视化 ──
    pin_model = pin.buildModelFromXML(urdf, mimic=True)
    col_model = pin.buildGeomFromUrdfString(pin_model, urdf, pin.GeometryType.COLLISION, package_dirs=pkg)
    vis_model = pin.buildGeomFromUrdfString(pin_model, urdf, pin.GeometryType.VISUAL, package_dirs=pkg)
    viz = ViserVisualizer(pin_model, col_model, vis_model)
    viz.initViewer(open=True, loadModel=True)

    viz.display(q_full)

    visualizeJointTrajectory(viz, scene, traj, md.ee_names,
                             color=(220, 40, 40), name="/actual_path")

    import matplotlib.pyplot as plt
    plotJointTrajectory(traj, scene, group_name=md.default_joint_group)
    plt.ion()
    plt.show(block=False)
    plt.pause(0.2)

    print("播放轨迹，Ctrl+C 退出")
    try:
        while True:
            for group_positions in traj.positions:
                t_start = time.perf_counter()
                q_play = scene.toFullJointPositions(
                    md.default_joint_group, group_positions
                )
                viz.display(q_play)
                plt.gcf().canvas.flush_events()
                time.sleep(max(0.0, dt - (time.perf_counter() - t_start)))
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass