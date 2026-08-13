#!/usr/bin/env python3
"""
多段直线运动任务 demo.

流程:
  Home → [关节过渡] → Pose A → [Cartesian 直线, ~4s] → Pose B → [关节过渡] → Home

每条 Cartesian 直线用 Bounded 模式（梯形速度剖面），通过调节 max_linear_speed 控制时长。
关节过渡用 TOPP-RA（时间最优），仅作段间连接。

用法:
  python3 demo_pick_place.py --model ur5
  python3 demo_pick_place.py --model ur5 --place-duration 2.0 --export demo.npz
"""

import sys
import time
from pathlib import Path

import tyro
import xacro
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import get_home_configuration, get_model_data, ASSETS_DIR
from robot_toolbox.core import Scene, JointConfiguration, CartesianPath, JointPath
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner,
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
from robot_toolbox.toppra import PathParameterizerTOPPRA, TOPPRAOptions, SplineFittingMode
from robot_toolbox.visualization import plotJointTrajectory, visualizeJointTrajectory


def compute_velocities(positions: np.ndarray, dt: float) -> np.ndarray:
    v = np.zeros_like(positions)
    if len(positions) > 1:
        v[:-1] = (positions[1:] - positions[:-1]) / dt
        v[-1] = v[-2]
    return v


def add_adapter_plate(urdf_xml: str, dz: float = 0.01,
                      length: float = 0.14, width: float = 0.10) -> str:
    """在 galexea URDF 顶部插转接板，让 world 原点 = 桌面。"""
    import re
    robot_tag = re.search(r"<robot[^>]*>", urdf_xml).group(0)
    adapter = (
        f'<link name="adapter_base">'
        f'<visual><origin xyz="0 0 {dz/2}" rpy="0 0 0"/>'
        f'<geometry><box size="{length} {width} {dz}"/></geometry>'
        f'<material name="adapter_plate"><color rgba="0.2 0.8 0.2 1.0"/></material></visual>'
        f'</link>'
        f'<joint name="adapter_plate_joint" type="fixed">'
        f'<origin xyz="0 0 {dz}" rpy="0 0 0"/>'
        f'<parent link="adapter_base"/><child link="base_link"/></joint>'
    )
    return urdf_xml.replace(robot_tag, robot_tag + adapter, 1)


def main(
    model: str = "ur5",
    dt: float = 0.01,
    place_duration: float = 4.0,
    max_linear_acceleration: float = 0.5,
    host: str = "localhost",
    port: str = "8000",
    export: str = "",
):
    """
    多段直线运动任务 demo。

    Args:
        model: 机器人模型名 (ur5 / franka / galexea_left / kinova / so101)。
        dt: 轨迹采样周期 (s)。
        place_duration: Pose A → Pose B 的目标时长 (s)。
        max_linear_acceleration: Cartesian 线加速度上限 (m/s²)。
        host/port: Viser 可视化地址。
        export: 若指定路径，导出 npz 供 ROS2 播放器下发。
    """
    md = get_model_data().get(model)
    if md is None:
        print(f"未知模型: {model}"); sys.exit(1)

    group = md.default_joint_group
    base = md.base_link
    tip = md.ee_names[0]

    # ---- 构建 Scene ----
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    package_paths = [get_package_share_dir()]

    is_local = any(k in model for k in ("galexea", "r1_pro"))
    if is_local:
        package_paths += [str(ASSETS_DIR), str(ASSETS_DIR / f"{model.replace('_','_')}_description")]
        urdf_dir = str(ASSETS_DIR / f"{model.replace('_','_')}_description" / "urdf")
        if Path(urdf_dir).exists():
            package_paths.append(urdf_dir)
        if "galexea" in model:
            urdf_xml = add_adapter_plate(urdf_xml)

    scene = Scene("pick_place_scene", urdf=urdf_xml, srdf=srdf_xml,
                  package_paths=package_paths, yaml_config_path=md.yaml_config_path)

    info = scene.getJointGroupInfo(group)
    joint_names = info.joint_names
    q_indices = info.q_indices

    # ---- 定义 home 和目标位姿 ----
    q_home = get_home_configuration(scene, md)
    scene.setJointPositions(q_home)
    home_pose = scene.forwardKinematics(q_home, tip, base)  # 世界系下末端位姿

    # Pose A: home 前方偏下（比如一个抓取点）
    pose_a = home_pose.copy()
    pose_a[:3, 3] += np.array([0.25, 0.05, -0.20])

    # Pose B: A 右侧偏移（比如一个放置点），距离决定搬运速度
    offset_ab = np.array([0.0, 0.30, 0.0])
    pose_b = pose_a.copy()
    pose_b[:3, 3] += offset_ab

    # 计算搬运速度: v = d / t（梯形剖面下 加速+减速 会拉长时间，但数量级正确）
    distance_ab = np.linalg.norm(offset_ab)
    transport_speed = distance_ab / place_duration

    print("=== 目标位姿（末端 world 系位置）===")
    for name, pose in [("Home", home_pose), ("A", pose_a), ("B", pose_b)]:
        print(f"  {name}: [{pose[0,3]:.3f}, {pose[1,3]:.3f}, {pose[2,3]:.3f}]")
    print(f"  A→B 距离: {distance_ab:.3f} m,  搬运速度: {transport_speed:.3f} m/s")

    # ---- 规划各段 ----
    seg_trajs = []
    seg_labels = []

    # 段 1: Home → A（Cartesian 直线，用默认速度）
    print(f"\n--- 段 1: Home → A ---")
    path1 = CartesianPath([base], [tip], [[home_pose, pose_a]])
    planner = CartesianPathPlanner(scene, CartesianPlannerOptions(
        group_name=group, dt=dt, max_linear_speed=0.15, max_angular_speed=0.5,
        max_linear_acceleration=max_linear_acceleration, max_angular_acceleration=2.5,
        max_position_error=0.01, max_orientation_error=0.1,
        speed_mode=CartesianSpeedMode.Bounded,
    ))
    q_start1 = JointConfiguration()
    q_start1.positions = q_home
    traj1 = planner.plan(path1, q_start1)
    print(f"  {len(traj1.times)} 步, {traj1.times[-1]:.3f} s")
    seg_trajs.append(traj1); seg_labels.append("Home→A")

    # 段 2: A → B（Cartesian 直线，目标 ~place_duration 秒）
    print(f"--- 段 2: A → B（目标 {place_duration}s, v_max={transport_speed:.3f} m/s）---")
    path2 = CartesianPath([base], [tip], [[pose_a, pose_b]])
    q_after_a = scene.toFullJointPositions(group, np.array(traj1.positions[-1]))
    q_start2 = JointConfiguration()
    q_start2.positions = q_after_a
    planner2 = CartesianPathPlanner(scene, CartesianPlannerOptions(
        group_name=group, dt=dt,
        max_linear_speed=transport_speed, max_angular_speed=0.5,
        max_linear_acceleration=max_linear_acceleration, max_angular_acceleration=2.5,
        max_position_error=0.01, max_orientation_error=0.1,
        speed_mode=CartesianSpeedMode.Bounded,
    ))
    traj2 = planner2.plan(path2, q_start2)
    print(f"  {len(traj2.times)} 步, {traj2.times[-1]:.3f} s")
    seg_trajs.append(traj2); seg_labels.append("A→B")

    # 段 3: B → Home（关节空间过渡，时间最优）
    print(f"--- 段 3: B → Home（关节过渡）---")
    q_after_b = np.array(traj2.positions[-1])
    q_home_arm = q_home[q_indices]
    toppra = PathParameterizerTOPPRA(scene, group)
    num_interp = 8
    jp = JointPath()
    jp.joint_names = joint_names
    jp.positions = [q_after_b * (1.0 - s) + q_home_arm * s for s in np.linspace(0, 1, num_interp)]
    traj3 = toppra.generate(jp, TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic))
    print(f"  {len(traj3.times)} 步, {traj3.times[-1]:.3f} s")
    seg_trajs.append(traj3); seg_labels.append("B→Home")

    # ---- 拼接 & 导出 ----
    all_pos = np.vstack([np.array(t.positions) for t in seg_trajs])
    all_vel = compute_velocities(all_pos, dt)
    peak_v = float(np.max(np.abs(all_vel)))
    total_dur = len(all_pos) * dt

    print(f"\n{'='*50}")
    print(f"  轨迹总览")
    print(f"  总步数: {len(all_pos)}, 总时长: {total_dur:.1f} s")
    print(f"  峰值关节速度: {peak_v:.3f} rad/s")
    for label, traj in zip(seg_labels, seg_trajs):
        traj_pos = np.array(traj.positions)
        traj_vel = compute_velocities(traj_pos, dt)
        v_peak = float(np.max(np.abs(traj_vel)))
        n_cart_q = traj_pos.shape[1] if traj_pos.ndim == 2 else len(traj_pos[0])
        print(f"  {label:12s}: {len(traj.times):5d} 步, {traj.times[-1]:7.3f} s, "
              f"v_peak={v_peak:.3f} rad/s  ({n_cart_q} 关节)")
    print(f"{'='*50}")

    if export:
        np.savez(export, positions=all_pos, velocities=all_vel,
                 dt=np.array(dt), joint_names=np.array(joint_names),
                 peak_velocity=np.array(peak_v))
        print(f"已导出: {export}")

    # ---- 可视化 ----
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=package_paths)
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=package_paths)
    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_home)

    # 目标坐标轴
    for name, pose, rgb in [("A_green", pose_a, (40, 200, 40)),
                              ("B_blue", pose_b, (40, 40, 220))]:
        try:
            viz.viewer.scene().add_transform_controls(
                name, pin.SE3(pose), scale=0.06, line_width=2.0
            )
        except Exception:
            pass  # Viser API 差异

    colors = [(220, 40, 40), (40, 220, 40), (140, 80, 220)]
    for traj, color, label in zip(seg_trajs, colors, seg_labels):
        visualizeJointTrajectory(viz, scene, traj, [tip], color=color, name=f"/traj/{label}")

    plotJointTrajectory(traj2, scene, group_name=group,
                        title="A→B Transport — Joint Trajectory",
                        positions=True, velocities=True)

    import matplotlib.pyplot as plt
    plt.ion(); plt.show(block=False); plt.pause(0.2)

    print("\n播放完整轨迹。Ctrl+C 退出。")
    try:
        while True:
            for gp in all_pos:
                ts = time.perf_counter()
                viz.display(scene.toFullJointPositions(group, gp))
                time.sleep(max(0.0, dt - (time.perf_counter() - ts)))
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
