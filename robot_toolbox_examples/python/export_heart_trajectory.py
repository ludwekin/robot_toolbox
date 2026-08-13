#!/usr/bin/env python3
"""
离线规划爱心轨迹并导出 npz，供 ROS2 播放器下发真机。

纯离线、不下发任何命令：
  1. 只读 /hdas/feedback_arm_left 拿当前左臂关节角（当 transition0 起点，避免瞬移）
  2. 规划：过渡0 + 立面爱心（默认）；加 --desktop 再加桌面爱心 + 过渡1
  3. 碰撞校验（自碰撞）必须全绿
  4. 各段拼成一条连续时间线，导出 npz（positions、dt、joint_names、峰值速度）

速度/加速度/jerk 限值全部来自 left_arm_toolbox_config.yaml（命令行不再有任何 scale 参数）。
播放器按 relaxed_ik 范式流式下发 position+velocity，velocity 由位置有限差分算出，绝不为 0。
"""
import re
import subprocess
import sys
import time

import numpy as np
import tyro
import xacro

from common import get_home_configuration, get_model_data, ASSETS_DIR
from robot_toolbox.core import Scene, JointConfiguration
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner,
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
import my_heart_drawing as M

FEEDBACK_TOPIC = "/hdas/feedback_arm_left"
DEFAULT_OUT = "heart_traj.npz"


def read_current_arm_state(topic: str = FEEDBACK_TOPIC, timeout: int = 10) -> np.ndarray:
    """只读：subprocess 调 ros2 topic echo --once --field position，解析前 6 个关节角。"""
    cmd = (
        "source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID=1 && "
        f"timeout 6 ros2 topic echo --once --field position {topic} 2>/dev/null"
    )
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    out = proc.stdout
    m = re.search(r"\[\s*([0-9eE.,\s\-]+)\s*\]", out)
    if not m:
        raise RuntimeError(
            "无法从反馈解析当前关节角。请检查 ROS_DOMAIN_ID / 驱动是否运行，\n"
            "或用 --current-q 手动填当前 6 个关节角。\nraw:\n" + out
        )
    vals = [float(x) for x in m.group(1).split(",")]
    if len(vals) < 6:
        raise RuntimeError(f"反馈关节数不足 6：{vals}")
    return np.array(vals[:6])


def main(
    out: str = DEFAULT_OUT,
    desktop: bool = False,
    adapter_thickness: float = 0.01,
    plate_length: float = 0.14,
    plate_width: float = 0.10,
    desktop_height: float = 0.32,
    dt: float = 0.01,
    size: float = 0.12,
    num_points: int = 120,
    current_q: str = "",
) -> None:
    """离线导出爱心轨迹。

    速度/加速度/jerk 限值全部来自 left_arm_toolbox_config.yaml，无需命令行参数；
    改那一个文件即可调快慢。

    Args:
        out: 输出 npz 路径。
        desktop: 是否画桌面爱心。默认 False（只画立面爱心）——因为 gripper 朝下时
            桌面爱心最高只能到 z≈0.27，desktop_height 默认 0.32 够不到。想画桌面爱心
            需先 --desktop-height 调到 0.27 以下。
        adapter_thickness / plate_length / plate_width: 转接板参数。
        desktop_height: 桌面爱心距桌面高度（仅 desktop=True 时生效）。
        dt: 轨迹采样周期（= 厂家下发频率 100Hz）。
        size / num_points: 爱心几何。
        current_q: 手动指定当前 6 关节角（逗号分隔），留空则自动读反馈。
    """
    md = get_model_data()["galexea_left"]
    urdf_dir = str(ASSETS_DIR / "galexea_left_arm_description" / "urdf")
    pkg = [get_package_share_dir(), urdf_dir, str(ASSETS_DIR), str(ASSETS_DIR / "galexea_left_arm_description")]
    urdf_xml = M.add_adapter_plate(
        xacro.process_file(md.urdf_path).toxml(), adapter_thickness, plate_length, plate_width
    )
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        "heart_scene", urdf=urdf_xml, srdf=srdf_xml,
        package_paths=pkg, yaml_config_path=md.yaml_config_path,
    )
    world = "universe"

    group = md.default_joint_group
    tip = md.ee_names[0]
    q_indices = scene.getJointGroupInfo(group).q_indices
    q_seed = get_home_configuration(scene, md)

    # 当前位姿 = transition0 起点（避免开播瞬移）
    if current_q:
        cur_arm = np.array([float(x) for x in current_q.split(",")])
        if len(cur_arm) != 6:
            sys.exit("--current-q 需要 6 个值")
    else:
        print("读取当前左臂关节角 ...")
        cur_arm = read_current_arm_state()
    print(f"  当前左臂: {np.round(cur_arm, 4)}")

    q_boot = np.array(q_seed, dtype=float)
    q_boot[q_indices] = cur_arm  # 只覆盖 6 个臂关节，手指保持
    scene.setJointPositions(q_boot)

    wall_path = M.make_wall_heart(world, tip, np.array([0.24, 0.0, 0.40]), size, num_points)
    desktop_path = None
    if desktop:
        desktop_path = M.make_desktop_heart(
            world, tip, np.array([0.30, 0.0, desktop_height]), size, num_points
        )

    # 限值全部来自 yaml，scale 用默认 1.0（yaml 值即真实上限）
    options = CartesianPlannerOptions(
        group_name=group, dt=dt, max_linear_speed=0.15, max_angular_speed=0.6,
        max_position_error=0.01, max_orientation_error=0.1,
        speed_mode=CartesianSpeedMode.TimeOptimal, toppra_waypoint_spacing=0.01,
    )
    planner = CartesianPathPlanner(scene, options)

    # 规划各段（按播放顺序）：[过渡0, (桌面爱心, 过渡1), 立面爱心]
    seg_trajs = []
    seg_labels = []
    if desktop:
        traj_desktop = M.plan_heart(planner, desktop_path, q_seed, "桌面爱心")
        q_after_desktop = scene.toFullJointPositions(group, traj_desktop.positions[-1])
        traj_wall = M.plan_heart(planner, wall_path, q_after_desktop, "立面爱心")
        traj_t0 = M.plan_transition(
            scene, group, cur_arm, np.array(traj_desktop.positions[0]), dt
        )
        traj_t1 = M.plan_transition(
            scene, group,
            np.array(traj_desktop.positions[-1]), np.array(traj_wall.positions[0]), dt
        )
        seg_trajs = [traj_t0, traj_desktop, traj_t1, traj_wall]
        seg_labels = ["过渡0 开机→桌面", "桌面爱心", "过渡1 桌面→墙面", "立面爱心"]
    else:
        traj_wall = M.plan_heart(planner, wall_path, q_seed, "立面爱心")
        traj_t0 = M.plan_transition(
            scene, group, cur_arm, np.array(traj_wall.positions[0]), dt
        )
        seg_trajs = [traj_t0, traj_wall]
        seg_labels = ["过渡0 开机→立面", "立面爱心"]

    # 碰撞校验（自碰撞），任何碰撞即中止
    print("碰撞检测（自碰撞）:")
    for traj, label in zip(seg_trajs, seg_labels):
        M.check_collisions(scene, group, traj, label)

    # 拼成一条连续时间线（各段本就在 dt 上严丝合缝，端点连续）
    positions = np.vstack([np.array(t.positions) for t in seg_trajs])
    # velocity 用位置有限差分算（厂家 relaxed_ik 同款），末点保持
    velocities = np.zeros_like(positions)
    velocities[:-1] = (positions[1:] - positions[:-1]) / dt
    velocities[-1] = velocities[-2]
    peak_v = float(np.max(np.abs(velocities)))

    joint_names = list(seg_trajs[-1].joint_names)
    np.savez(
        out, positions=positions, velocities=velocities, dt=np.array(dt),
        joint_names=np.array(joint_names), peak_velocity=np.array(peak_v),
    )
    print(f"\n已导出 {out}")
    print(f"  采样点: {len(positions)}  dt: {dt}s  时长: {len(positions) * dt:.2f}s")
    print(f"  关节: {joint_names}")
    print(f"  峰值关节速度: {peak_v:.3f} rad/s  → 播放器 vel_limit 建议 {peak_v * 1.5:.3f}")
    print("  下一步：用 ROS2 播放器下发（先跑探针确认 velocity 语义！）")


if __name__ == "__main__":
    tyro.cli(main)
