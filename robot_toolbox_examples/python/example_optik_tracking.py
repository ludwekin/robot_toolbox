#!/usr/bin/env python3
"""
Optik 实时跟踪 demo —— 7-DOF Franka FR3

展示 Optik 的核心强项：
  1. 实时跟踪一个持续运动的 3D 目标（Lissajous 曲线），而非静态路点
  2. 多优先级任务：
       priority=1  FrameTask      末端 SE(3) 跟踪（绝不妥协）
       priority=2  ConfigurationTask  姿态正则化（只在 7-DOF 冗余自由度里活动）
  3. 硬约束：关节位置/速度/加速度限制
  4. CBF 安全屏障：末端工作空间盒（PositionBarrier）+ 自碰撞（SelfCollisionBarrier）

你会看到：末端丝滑地追逐移动目标，同时肘部利用冗余自由度自我调整到舒适姿态，
两者严格分层、互不干扰。
"""
import sys
import threading
import time

import tyro
import xacro
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import ASSETS_DIR, get_model_data
from robot_toolbox.core import Scene, CartesianConfiguration
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.optik import (
    AccelerationLimit,
    ConfigurationTask,
    ConfigurationTaskOptions,
    ConstraintAxisSelection,
    FrameTask,
    FrameTaskOptions,
    Optik,
    PositionBarrier,
    PositionLimit,
    SelfCollisionBarrier,
    SelfCollisionBarrierOptions,
    VelocityLimit,
)


def lissajous_target(center: np.ndarray, t: float, radius: float = 0.18) -> np.ndarray:
    """3D Lissajous 曲线上的一个点（持续运动的目标位置）。"""
    x = center[0] + radius * np.sin(0.5 * t)
    y = center[1] + radius * 0.7 * np.sin(1.0 * t)
    z = center[2] + radius * 0.5 * np.sin(0.5 * t + np.pi / 2)
    return np.array([x, y, z])


def look_at_rotation(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """构造 4×4 齐次变换矩阵，其 z 轴从 eye 指向 target（工具始终瞄准焦点）。"""
    z_axis = target - eye
    z_axis = z_axis / np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z_axis, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.eye(4)
    R[:3, 0] = x_axis
    R[:3, 1] = y_axis
    R[:3, 2] = z_axis
    return R


def main(
    model: str = "franka",
    control_freq: float = 100.0,
    task_gain: float = 1.0,
    lm_damping: float = 0.01,
    regularization: float = 1e-3,
    posture_weight: float = 0.05,
    track_radius: float = 0.18,
    look_at: bool = True,
    look_at_offset: float = 0.25,
    enable_self_collision: bool = True,
    enable_workspace_barrier: bool = True,
    enable_acceleration_limit: bool = True,
    host: str = "localhost",
    port: str = "8000",
) -> None:
    """
    Parameters:
        model: 机器人模型名（franka = 7-DOF FR3）。
        control_freq: 控制循环频率 (Hz)。
        task_gain: 末端跟踪增益 α（低通滤波，1.0 = 全速跟踪）。
        lm_damping: Levenberg-Marquardt 阻尼。
        regularization: QP Hessian 的 Tikhonov 正则化权重。
        posture_weight: priority=2 姿态正则化的关节权重（越小越柔和）。
        track_radius: Lissajous 目标轨迹的半径 (m)。
        look_at: 是否启用 look-at（工具 z 轴始终指向固定点）。
        look_at_offset: look-at 焦点低于 EE 中心的高度 (m)。
        enable_self_collision: 是否启用自碰撞 CBF 屏障。
        enable_workspace_barrier: 是否启用末端工作空间盒屏障。
        enable_acceleration_limit: 是否启用加速度硬约束。
        host: viser 可视化主机。
        port: viser 可视化端口。
    """
    model_data = get_model_data()[model]
    if model_data is None:
        print(f"Invalid model: {model}")
        sys.exit(1)

    package_paths = [get_package_share_dir(), str(ASSETS_DIR), str(model_data.urdf_path.parent)]

    urdf_xml = xacro.process_file(model_data.urdf_path).toxml()
    srdf_xml = xacro.process_file(model_data.srdf_path).toxml()

    scene = Scene(
        "tracking_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=model_data.yaml_config_path,
    )

    joint_names = scene.getJointGroupInfo(model_data.default_joint_group).joint_names
    print(f"\n=== {model} | {len(joint_names)}-DOF arm ===")
    for i, name in enumerate(joint_names):
        print(f"  {i}: {name}")

    q_full = np.array(model_data.starting_joint_config)
    if len(q_full) != len(scene.getCurrentJointPositions()):
        q_full = scene.getCurrentJointPositions()
    scene.setJointPositions(q_full)

    # ---- 可视化 ----
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=package_paths
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=package_paths
    )
    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_full)

    # ---- Optik 求解器 ----
    optik = Optik(scene, model_data.default_joint_group)
    nv = len(optik.v_indices)
    dt = 1.0 / control_freq
    ee_frame = model_data.ee_names[0]
    base_link = model_data.base_link
    print(f"  nv (group velocity dim) = {nv}  (冗余自由度 = {nv - 6})")
    print(f"  dt = {dt:.4f} s\n")

    scene_lock = threading.Lock()

    # ================================================================
    # 任务定义
    # ================================================================

    # priority=2: 姿态正则化 —— 把关节拉向起始（舒适）构型。
    # 因为 priority=2，它被投影进 FrameTask 的零空间：
    # 7-DOF 臂有 1 维冗余，姿态正则化只在那 1 维里活动，绝不干扰末端跟踪。
    config_task = ConfigurationTask(
        optik,
        q_full[optik.q_indices],
        np.full(nv, posture_weight),
        ConfigurationTaskOptions(task_gain=1.0, lm_damping=0.0, priority=2),
    )

    # priority=1: 末端 SE(3) 跟踪（最高优先级，绝不妥协）
    goal = CartesianConfiguration()
    goal.base_frame = base_link
    goal.tip_frame = ee_frame
    goal.tform = scene.forwardKinematics(q_full, ee_frame).copy()
    frame_task = FrameTask(
        optik,
        scene,
        goal,
        FrameTaskOptions(
            position_cost=1.0,
            orientation_cost=0.1,
            task_gain=task_gain,
            lm_damping=lm_damping,
            max_position_error=0.1,
            max_rotation_error=0.5,
        ),
    )
    tasks = [frame_task, config_task]

    # ================================================================
    # 硬约束（精确强制，不可违反）
    # ================================================================
    constraints = [PositionLimit(optik, gain=1.0)]
    v_max = np.hstack(
        [scene.getJointInfo(name).limits.max_velocity for name in joint_names]
    )
    constraints.append(VelocityLimit(optik, dt, v_max))
    accel_limit = None
    if enable_acceleration_limit:
        a_max = np.hstack(
            [scene.getJointInfo(name).limits.max_acceleration for name in joint_names]
        )
        accel_limit = AccelerationLimit(optik, dt, a_max)
        constraints.append(accel_limit)

    # ================================================================
    # CBF 安全屏障（平滑软约束）
    # ================================================================
    barriers = []

    # (a) 末端工作空间盒 —— 末端不能离开这个 AABB
    if enable_workspace_barrier:
        ee_pos = scene.forwardKinematics(q_full, ee_frame)[:3, 3]
        half = track_radius + 0.12
        p_min = ee_pos - half
        p_max = ee_pos + half
        barriers.append(
            PositionBarrier(
                optik, scene, ee_frame, p_min, p_max, dt,
                ConstraintAxisSelection(), gain=5.0,
                safe_displacement_gain=1.0, safety_margin=0.01,
            )
        )
        # 可视化安全盒
        viz.viewer.scene.add_box(
            "/workspace_box", dimensions=tuple(np.full(3, half * 2)),
            position=ee_pos, color=(0.0, 0.8, 0.2), opacity=0.08,
        )

    # (b) 自碰撞屏障 —— Franka 有标准碰撞网格，效果良好
    if enable_self_collision:
        barriers.append(
            SelfCollisionBarrier(
                optik, scene, dt=dt,
                options=SelfCollisionBarrierOptions(
                    n_collision_pairs=10, d_min=0.02, d_max=0.25,
                    gain=0.01, safe_displacement_gain=0.01,
                ),
            )
        )

    # ================================================================
    # 目标轨迹可视化（viser 中的运动球 + 拖尾）
    # ================================================================
    ee_home = scene.forwardKinematics(q_full, ee_frame)[:3, 3]
    target_handle = viz.viewer.scene.add_icosphere(
        "/target", radius=0.025, color=(1.0, 0.2, 0.2),
    )
    ee_handle = viz.viewer.scene.add_icosphere(
        "/ee_actual", radius=0.015, color=(0.2, 0.4, 1.0),
    )

    # look-at 焦点（世界系）+ 可视化
    look_at_point = ee_home - np.array([0.0, 0.0, look_at_offset]) if look_at else None
    if look_at_point is not None:
        viz.viewer.scene.add_icosphere(
            "/look_at_point", radius=0.02, color=(1.0, 1.0, 0.0),
            position=look_at_point,
        )

    # ================================================================
    # 控制循环
    # ================================================================
    running = True
    sim_time = 0.0
    trail_positions = []

    def control_loop():
        nonlocal sim_time
        delta_q = np.zeros(nv)
        delta_q_full = np.zeros(model_pin.nv)
        display_period = max(dt, 1.0 / 30.0)
        last_display = 0.0

        while running:
            loop_start = time.time()
            q_to_display = None

            with scene_lock:
                q_current = scene.getCurrentJointPositions()

                # ---- 生成持续运动的目标位姿（Lissajous 曲线） ----
                target_pos = lissajous_target(ee_home, sim_time, track_radius)
                base_T_world = np.linalg.inv(
                    scene.forwardKinematics(q_current, base_link)
                )
                current_ee = scene.forwardKinematics(q_current, ee_frame, base_link)
                target_pose = current_ee.copy()
                target_pose[:3, 3] = base_T_world[:3, :3] @ target_pos + base_T_world[:3, 3]
                # look-at: 工具 z 轴始终指向焦点（世界系 → base 系）
                if look_at_point is not None:
                    R_look = look_at_rotation(target_pos, look_at_point)
                    target_pose[:3, :3] = base_T_world[:3, :3] @ R_look[:3, :3]
                frame_task.setTargetFrameTransform(target_pose)

                # ---- 加速度约束需要上一步速度 ----
                if accel_limit is not None:
                    accel_limit.setLastVelocity(delta_q / dt)

                # ---- 求解 QP-IK（单步反应式） ----
                try:
                    optik.solveIk(
                        scene, tasks, constraints, barriers, delta_q, regularization
                    )
                except RuntimeError as e:
                    delta_q[:] = 0.0

                # ---- 散射到全模型 + 屏障后处理 ----
                delta_q_full[:] = 0.0
                delta_q_full[optik.v_indices] = delta_q
                if barriers:
                    optik.enforceBarriers(scene, barriers, delta_q_full, tolerance=0.01)

                # ---- 积分更新 ----
                q_next = scene.integrate(q_current, delta_q_full)
                scene.setJointPositions(q_next)

                # ---- 更新可视化标记 ----
                world_ee = scene.forwardKinematics(q_next, ee_frame)
                target_handle.position = target_pos
                ee_handle.position = world_ee[:3, 3]
                # look-at 瞄准线（从末端 → 黄色焦点）
                if look_at_point is not None:
                    viz.viewer.scene.add_line_segments(
                        "/aim_line",
                        points=np.array([[world_ee[:3, 3], look_at_point]]),
                        colors=(1.0, 1.0, 0.0),
                        line_width=2.0,
                    )
                trail_positions.append(world_ee[:3, 3].copy())
                if len(trail_positions) > 200:
                    trail_positions.pop(0)
                if len(trail_positions) > 2:
                    pts = np.array(trail_positions)
                    segments = np.stack([pts[:-1], pts[1:]], axis=1)
                    viz.viewer.scene.add_line_segments(
                        "/ee_trail",
                        points=segments,
                        colors=(0.2, 0.4, 1.0),
                        line_width=3.0,
                    )

                sim_time += dt
                q_to_display = q_next

            if q_to_display is not None and (
                loop_start - last_display
            ) >= display_period:
                viz.display(q_to_display)
                last_display = loop_start

            elapsed = time.time() - loop_start
            time.sleep(max(0.0, dt - elapsed))

    control_thread = threading.Thread(target=control_loop, daemon=True)
    control_thread.start()

    print("=" * 55)
    print("  Optik 实时跟踪 demo (7-DOF Franka FR3)")
    print("=" * 55)
    print(" 末端追踪红色球的 Lissajous 轨迹")
    if look_at:
        print(" 黄色球 = look-at 焦点，黄色线 = 工具始终瞄准它")
        print(" （朝向跟踪会增大位置滞后，对比 --no-look-at 看差异）")
    print(" 蓝色拖尾 = 实际末端轨迹")
    print(" 绿色半透明盒 = 工作空间安全屏障")
    print(" 肘部自我调整 = priority=2 零空间正则化")
    print(" Ctrl+C 退出")
    print("=" * 55 + "\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        running = False
        control_thread.join(timeout=1.0)


if __name__ == "__main__":
    tyro.cli(main)
