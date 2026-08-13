#!/usr/bin/env python3
"""
用 galexea_right 画一个"8"字（∞ / Lissajous 1:2）。

核心思路：
  - 末端朝向恒为 RPY = [0, 0, 0]（world 对齐单位矩阵）。
  - 末端定义：gripper_link 的 x 方向偏移 8 cm。
  - 8 字在 world 的 y-z 平面里画（TCP 偏移中心后，8 字在 y-z 平面）。
  - 从 home（ready）位姿出发，运动到图案起点，再画 8 字。
  - 速度/加速度/jerk 上限来自 right_arm_toolbox_config.yaml（TOPP-RA 硬上限）。
  - 导出 npz（positions + velocity 有限差分），供 MIT 控制播放器流式下发。

两阶段使用：
  1. 离线：python my_figure8_right.py [--current-q ...]  → figure8_right.npz + 可视化
  2. 真机：python play_figure8_right.py figure8_right.npz   → MIT 流式下发

不带真机也能跑（--current-q 留空时使用 ready 位姿）。
"""
import sys
import time

import numpy as np
import tyro
import xacro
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
from robot_toolbox.toppra import (
    PathParameterizerTOPPRA,
    TOPPRAOptions,
    SplineFittingMode,
)
from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePositionTrace,
)

DEFAULT_OUT = "figure8_right.npz"


def figure8_local(t: np.ndarray, a: float, b: float):
    """Lissajous 1:2，返回 (u, v)：u=a*sin(t)（夹爪 y），v=b*sin(2t)（夹爪 z）。
    t∈[0,2π] 为一个闭合环，t=0/π/2π 处经过原点(中心)。"""
    return a * np.sin(t), b * np.sin(2.0 * t)


def make_figure8_path(
    base: str, tip: str, center_pos: np.ndarray, a: float, b: float, num: int
) -> CartesianPath:
    """TCP 在世界 y-z 平面画 8，姿态恒为单位矩阵（RPY = [0,0,0]）。

    末端定义: gripper_link 的 x 方向偏移 8cm。
    8 字中心在 center_pos（TCP 在世界系的位置）。
    每个 waypoint 的目标是 gripper_link 的位姿 = identity 旋转 + 位置（TCP 减去 x 偏移 8cm）。
    """
    R0 = np.eye(3)
    tcp_offset_x = 0.08
    t = np.linspace(0.0, 2.0 * np.pi, num + 1)
    u, v = figure8_local(t, a, b)
    tforms = []
    for ui, vi in zip(u, v):
        T = np.eye(4)
        T[:3, :3] = R0
        tcp_pos = center_pos + np.array([0.0, ui, vi])
        T[:3, 3] = tcp_pos - R0 @ np.array([tcp_offset_x, 0.0, 0.0])
        tforms.append(T)
    return CartesianPath([base], [tip], [tforms])


def plan_transition(
    scene: Scene, group: str, q_from: np.ndarray, q_to: np.ndarray, dt: float,
    num_interp: int = 12,
):
    """关节空间 TOPP-RA 过渡，端点严格等于输入。"""
    names = scene.getJointGroupInfo(group).joint_names
    waypoints = [
        np.array(q_from) * (1.0 - s) + np.array(q_to) * s
        for s in np.linspace(0.0, 1.0, num_interp)
    ]
    joint_path = JointPath()
    joint_path.joint_names = names
    joint_path.positions = waypoints
    toppra = PathParameterizerTOPPRA(scene, group)
    return toppra.generate(joint_path, TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic))


def check_collisions(scene, group, traj, label):
    bad = 0
    first_bad_t = None
    for i, gp in enumerate(traj.positions):
        q_full = scene.toFullJointPositions(group, gp)
        if scene.hasCollisions(q_full):
            bad += 1
            if first_bad_t is None:
                first_bad_t = traj.times[i]
    if bad == 0:
        print(f"  ✓ {label}: {len(traj.positions)} 点全无碰撞")
    else:
        print(f"  ✗ {label}: {bad}/{len(traj.positions)} 点碰撞（首次 @ t={first_bad_t:.3f}s）—— 切勿下发！")
        sys.exit(1)


def main(
    size_x: float = 0.10,
    size_z: float = 0.06,
    num_points: int = 160,
    dt: float = 0.01,
    loops: int = 1,
    max_linear_speed: float = 0.15,
    max_angular_speed: float = 0.6,
    current_q: str = "",
    export: str = DEFAULT_OUT,
    host: str = "localhost",
    port: str = "8000",
) -> None:
    """画 8 字（galexea_right），从 home 位姿出发。

    Args:
        size_x: 8 字半宽（m，world y 方向）。
        size_z: 8 字半高（m，world z 方向）。
        num_points: 一圈 8 字的采样点数。
        dt: 轨迹采样周期（s，= 真机控制周期参考）。
        loops: 连续画几个 8 字环。
        max_linear_speed / max_angular_speed: TOPP-RA 笛卡尔速度上限。
        current_q: 手动指定起点 6 关节角（逗号分隔）；留空则使用 ready 位姿。
        export: 导出 npz 路径；留空则不导出。
    """
    md = get_model_data()["galexea_right"]
    urdf_dir = str(ASSETS_DIR / "galexea_right_arm_description" / "urdf")
    pkg = [
        get_package_share_dir(),
        urdf_dir,
        str(ASSETS_DIR),
        str(ASSETS_DIR / "galexea_right_arm_description"),
    ]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        "figure8_scene",
        urdf=urdf_xml,
        srdf=srdf_path_safety(srdf_xml),
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    group = md.default_joint_group
    tip = md.ee_names[0]
    q_indices = scene.getJointGroupInfo(group).q_indices
    world = "universe"

    q_seed = get_home_configuration(scene, md)  # ready 位姿

    # ── 起点关节角：手动指定 → ready 位姿 ──
    if current_q:
        cur_arm = np.array([float(x) for x in current_q.split(",")])
        if len(cur_arm) != 6:
            sys.exit("--current-q 需要 6 个值")
        print(f"起点(手动): {np.round(cur_arm, 4)}")
    else:
        cur_arm = np.array(q_seed)[q_indices]
        print(f"起点(ready): {np.round(cur_arm, 4)}")

    q_cur = np.array(q_seed, dtype=float)
    q_cur[q_indices] = cur_arm
    scene.setJointPositions(q_cur)

    # ── TCP 定义: gripper_link 的 x 方向偏移 8cm ──
    T_gripper = scene.forwardKinematics(q_cur, tip)  # universe 系
    tcp_offset_local = np.array([0.08, 0.0, 0.0])
    center_pos = T_gripper[:3, 3] + T_gripper[:3, :3] @ tcp_offset_local
    print(f"末端朝向: RPY = [0, 0, 0] (world 对齐)")
    print(f"TCP 中心(home): {np.round(center_pos, 4)}")
    # home 位姿有 ~34° pitch，强制 identity 需额外关节空间，把中心往前上推开
    center_pos += np.array([0.18, 0.0, 0.10])
    print(f"TCP 中心(调整): {np.round(center_pos, 4)}")

    # ── 造 8 字路径 ──
    single = make_figure8_path(world, tip, center_pos, size_x, size_z, num_points)

    # ── 路径: 当前 gripper 位姿（IK 收敛保证）→ 8 字 ──
    T_start = scene.forwardKinematics(q_cur, tip)
    tforms_all = [T_start]
    for _ in range(loops):
        tforms_all.extend(single.tforms[0])
    path = CartesianPath([world], [tip], [tforms_all])

    # ── 规划（限值来自 yaml，scale 默认 1.0）──
    options = CartesianPlannerOptions(
        group_name=group, dt=dt,
        max_linear_speed=max_linear_speed, max_angular_speed=max_angular_speed,
        max_position_error=0.03, max_orientation_error=0.1,
        speed_mode=CartesianSpeedMode.TimeOptimal, toppra_waypoint_spacing=0.01,
        velocity_scale=0.5, acceleration_scale=0.5,
    )
    planner = CartesianPathPlanner(scene, options)
    q_start = JointConfiguration()
    q_start.positions = q_cur

    print(f"规划 8 字（{loops} 环，{len(tforms_all)} waypoint）...")
    t0 = time.time()
    traj = planner.plan(path, q_start)
    pv, pa = planner.compute_peak_limit_ratios(traj)
    print(
        f"  规划: {(time.time()-t0)*1e3:.0f} ms, {len(traj.times)} 步, "
        f"{traj.times[-1]:.2f} s, 峰值速度/限={pv:.2f} 加速度/限={pa:.2f}"
    )

    # 起点连续性：第一个规划点应≈当前关节角
    err0 = float(np.max(np.abs(np.array(traj.positions[0]) - cur_arm)))
    print(f"  起点偏差: {err0:.4f} rad" + (" ✓" if err0 < 0.05 else " ⚠ 偏大"))

    # ── 碰撞检测 ──
    print("碰撞检测:")
    check_collisions(scene, group, traj, "8字")

    # ── 导出 npz（MIT 流式下发用）──
    if export:
        positions = np.array(traj.positions)
        velocities = np.zeros_like(positions)
        velocities[:-1] = (positions[1:] - positions[:-1]) / dt
        velocities[-1] = velocities[-2]
        peak_v = float(np.max(np.abs(velocities)))
        np.savez(
            export, positions=positions, velocities=velocities, dt=np.array(dt),
            joint_names=np.array(traj.joint_names), peak_velocity=np.array(peak_v),
            loops=np.array(loops),
        )
        print(
            f"已导出 {export}: {len(positions)} 点, {len(positions)*dt:.2f}s, "
            f"峰值关节速度 {peak_v:.3f} rad/s"
        )

    # ── 可视化 ──
    pin_model = pin.buildModelFromXML(urdf_xml, mimic=True)
    col_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg
    )
    vis_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg
    )
    viz = ViserVisualizer(pin_model, col_model, vis_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_cur)

    # 参考路径（绿）
    visualizePositionTrace(
        viz, np.array([T[:3, 3] for T in path.tforms[0]]),
        trace_name="/ref/figure8", waypoint_root="/ref_wp",
        trace_color=(40, 180, 40), waypoint_color=(40, 180, 40),
        line_width=4.0, waypoint_radius=0.003, draw_waypoints=False,
    )
    # 实际轨迹（红）
    scene.setJointPositions(q_cur)
    visualizeJointTrajectory(viz, scene, traj, [tip], color=(220, 40, 40), name="/actual")

    import matplotlib.pyplot as plt
    fig = plotJointTrajectory(
        traj, scene, group_name=group, title="Right Arm Figure-8 — Joint Trajectory",
        positions=True, velocities=True,
    )
    plt.ion()
    plt.show(block=False)
    plt.pause(0.2)

    print("\n播放 8 字（Ctrl+C 退出）")
    def play(traj):
        for group_positions in traj.positions:
            ts = time.perf_counter()
            viz.display(scene.toFullJointPositions(group, group_positions))
            fig.canvas.flush_events()
            time.sleep(max(0.0, dt - (time.perf_counter() - ts)))
    try:
        while True:
            play(traj)
            time.sleep(0.4)
    except KeyboardInterrupt:
        pass


def srdf_path_safety(srdf_xml: str) -> str:
    """占位：保留扩展点（如运行时改 disable_collisions）。当前原样返回。"""
    return srdf_xml


if __name__ == "__main__":
    tyro.cli(main)
