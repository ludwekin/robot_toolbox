#!/usr/bin/env python3
"""
Optik 障碍物规避 demo —— Galexea Left 6-DOF 臂

对比两种 IK 求解方式到达同一目标位姿:

  1. DLS-LM 基线 (Optik 无屏障):
       逐步减小末端位姿误差, 在关节空间里走"近似直线"逼近目标,
       完全不考虑障碍 —— 末端和连杆会直接穿过中间的障碍板.

  2. Optik + CBF 屏障 (SelfCollisionBarrier):
       把障碍物作为离散时间 Control Barrier Function 不等式约束
       直接加入 QP 求解过程. 每一步求解都强制保持 robot × obstacle
       最小距离 >= d_min, 因此原生得到一条绕开障碍板的关节解序列,
       最终仍能收敛到目标位姿.

这正是 Optik 相对传统 DLS-LM 的核心优势:
  - DLS-LM 只能解出"一个"目标关节角, 路径上是否撞障碍要事后检查,
    撞了还得另起 RRT 重规划.
  - Optik 把障碍嵌进求解器, 一步步生成"避开障碍的关节解序列",
    直接可用作执行轨迹, 无需 RRT 重规划.

模型: galexea_left (6-DOF)
起点: home 关节构型 (starting_joint_config)
目标位姿: [0.3, 0, 0.3, RPY 0, 0.1, 0] (base_link 系)
障碍: 起点和目标之间一块垂直板, 挡住直线轨迹.

Usage:
    pixi run python example_optik_obstacle_avoidance.py
    pixi run python example_optik_obstacle_avoidance.py --barrier-gain 5.0 --d-min 0.05
"""

import sys
import time
from dataclasses import dataclass, field

import tyro
import xacro

try:
    import coal
except ModuleNotFoundError:
    import hppfcl as coal

import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import ASSETS_DIR, ObstacleConfig, get_model_data
from robot_toolbox.core import Scene, CartesianConfiguration
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.optik import (
    FrameTask,
    FrameTaskOptions,
    Optik,
    PositionLimit,
    SelfCollisionBarrier,
    SelfCollisionBarrierOptions,
    VelocityLimit,
)


@dataclass
class IkTrajectory:
    """单次 IK 收敛过程中记录的关节轨迹和诊断信息."""

    name: str
    color: tuple  # (r, g, b) 用于 viser 可视化
    positions: list = field(default_factory=list)  # list[np.ndarray] 每步的 full q (model.nq)
    ee_positions: list = field(default_factory=list)  # list[np.ndarray] 每步的 EE 世界坐标
    pos_errors: list = field(default_factory=list)  # list[float] 每步的末端位置误差 (m)
    in_collision: list = field(default_factory=list)  # list[bool] 每步是否处于碰撞状态
    converged: bool = False
    final_error: float = float("inf")


def run_ik_convergence(
    *,
    scene: Scene,
    optik: Optik,
    frame_task: FrameTask,
    barriers: list,
    constraints: list,
    q_start_full: np.ndarray,
    target_pos_world: np.ndarray,
    target_rot_world: np.ndarray,
    nv: int,
    nv_full: int,
    v_indices: np.ndarray,
    base_link: str,
    ee_frame: str,
    dt: float,
    max_iters: int,
    pos_tolerance: float,
    regularization: float,
    name: str,
    color: tuple,
) -> IkTrajectory:
    """运行一次 IK 收敛, 记录轨迹和碰撞状态.

    每步: 求解 delta_q -> enforceBarriers 后处理 -> 积分 -> 记录 EE 位姿和碰撞状态.
    """
    # 重置场景到起点
    scene.setJointPositions(q_start_full)

    delta_q = np.zeros(nv)
    delta_q_full = np.zeros(nv_full)
    traj = IkTrajectory(name=name, color=color)
    traj.positions.append(q_start_full.copy())
    traj.ee_positions.append(scene.forwardKinematics(q_start_full, ee_frame)[:3, 3].copy())
    traj.in_collision.append(bool(scene.hasCollisions(q_start_full)))

    # 目标在 base 系下的位姿, 每步根据当前 base 位姿转换
    target_tform_world = np.eye(4)
    target_tform_world[:3, :3] = target_rot_world
    target_tform_world[:3, 3] = target_pos_world

    for i in range(max_iters):
        q_current = scene.getCurrentJointPositions()

        # FrameTask 需要 base 系下的目标位姿: T_base_target = T_base_world @ T_world_target
        base_T_world = np.linalg.inv(scene.forwardKinematics(q_current, base_link))
        frame_task.setTargetFrameTransform(base_T_world @ target_tform_world)

        # 求解一步 QP-IK: tasks + constraints + barriers
        try:
            optik.solveIk(scene, [frame_task], constraints, barriers, delta_q, regularization)
        except RuntimeError as e:
            delta_q[:] = 0.0
            print(f"  [warn] {name} solve failed at iter {i}: {e}")

        # 散射到全模型速度空间
        delta_q_full[:] = 0.0
        delta_q_full[v_indices] = delta_q

        # 屏障后处理: 用 FK 在候选构型上重新校验, 失败就把相关关节位移清零
        if barriers:
            optik.enforceBarriers(scene, barriers, delta_q_full, tolerance=0.01)

        # 积分更新
        q_next = scene.integrate(q_current, delta_q_full)
        scene.setJointPositions(q_next)

        # 记录诊断
        ee_pos = scene.forwardKinematics(q_next, ee_frame)[:3, 3]
        err = float(np.linalg.norm(ee_pos - target_pos_world))
        traj.positions.append(q_next.copy())
        traj.ee_positions.append(ee_pos.copy())
        traj.pos_errors.append(err)
        traj.in_collision.append(bool(scene.hasCollisions(q_next)))
        traj.final_error = err

        if err < pos_tolerance:
            traj.converged = True
            break

    return traj


def add_trajectory_lines(viz, traj: IkTrajectory):
    """在 viser 里画出 EE 轨迹线."""
    pts = np.array(traj.ee_positions)
    if len(pts) < 2:
        return
    segments = np.stack([pts[:-1], pts[1:]], axis=1)
    viz.viewer.scene.add_line_segments(
        f"/traj/{traj.name}",
        points=segments,
        colors=traj.color,
        line_width=4.0,
    )


def playback(viz, traj: IkTrajectory, dt: float, label: str):
    """在 viser 里逐帧回放一次 IK 收敛过程."""
    print(f"  回放 {label} ({len(traj.positions)} 步)...")
    for q in traj.positions:
        t_start = time.perf_counter()
        viz.display(q)
        time.sleep(max(0.0, dt - (time.perf_counter() - t_start)))


def main(
    target_pose: list[float] = [0.3, 0.0, 0.3, 0.0, 0.1, 0.0],
    obstacle_pos: tuple[float, float, float] = (0.33, 0.0, 0.40),
    obstacle_dims: tuple[float, float, float] = (0.02, 0.20, 0.15),
    d_min: float = 0.05,
    barrier_gain: float = 5.0,
    n_collision_pairs: int = 8,
    control_freq: float = 200.0,
    max_iters: int = 800,
    pos_tolerance: float = 5e-3,
    regularization: float = 1e-3,
    task_gain: float = 1.0,
    lm_damping: float = 0.01,
    orientation_cost: float = 0.1,
    host: str = "localhost",
    port: str = "8000",
) -> None:
    """
    Parameters:
        target_pose: 目标 EE 位姿 [x, y, z, roll, pitch, yaw] (base_link 系, m + rad).
        obstacle_pos: 障碍板中心位置 (x, y, z) 世界系 (m), 放在起点和目标之间.
            默认 (0.33, 0, 0.40) 恰好挡住起点 EE (0.359, 0, 0.511) 到目标
            (0.3, 0, 0.3) 的直线轨迹, 且不与起点构型碰撞.
        obstacle_dims: 障碍板尺寸 (厚度_x, 边长_y, 边长_z) (m), 法向沿 x 轴.
        d_min: SelfCollisionBarrier 强制的最小距离 (m).
        barrier_gain: CBF 屏障增益, 越大越"硬".
        n_collision_pairs: 每步约束的最近 collision pair 数量.
        control_freq: IK 控制频率 (Hz).
        max_iters: 单次 IK 收敛最大迭代步数.
        pos_tolerance: 收敛位置容差 (m).
        regularization: QP Hessian 的 Tikhonov 正则化权重.
        task_gain: FrameTask 增益 (低通滤波, 1.0 = 全速).
        lm_damping: Levenberg-Marquardt 阻尼.
        orientation_cost: 朝向跟踪权重 (位置权重恒为 1.0).
        host: viser 可视化主机.
        port: viser 可视化端口.
    """
    # ========================================================================
    # 1. 加载 galexea_left 模型 + 场景
    # ========================================================================
    model_key = "galexea_left"
    md = get_model_data()[model_key]
    package_paths = [
        get_package_share_dir(),
        str(ASSETS_DIR),
        str(md.urdf_path.parent),
    ]

    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        "obstacle_avoidance_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=md.yaml_config_path,
    )

    group = md.default_joint_group
    base_link = md.base_link
    ee_frame = md.ee_names[0]
    joint_names = scene.getJointGroupInfo(group).joint_names
    q_start_full = np.array(md.starting_joint_config)

    # ========================================================================
    # 2. 加一块障碍板 (起点 EE 和目标位姿之间)
    #    注意: 必须在构造 Optik 之前把障碍加进 Scene, 因为 Optik 在构造时会
    #    快照 scene 的 collision model 到内部的 CollisionContext, 后续
    #    SelfCollisionBarrier 直接在这个快照上做距离查询.
    # ========================================================================
    target_pos = np.array(target_pose[:3])
    target_rot = pin.rpy.rpyToMatrix(*target_pose[3:])
    start_ee_pos = scene.forwardKinematics(q_start_full, ee_frame)[:3, 3]

    # 障碍板: 法向沿 x 轴的薄板, 放在起点 EE 和目标位姿之间的直线轨迹上.
    obstacle_pos_arr = np.array(obstacle_pos)
    obstacle = ObstacleConfig(
        name="obstacle_board",
        geom=coal.Box(*obstacle_dims),
        parent_frame="universe",
        tform=pin.SE3(np.eye(3), obstacle_pos_arr).homogeneous,
        color=np.array([0.0, 0.3, 1.0, 0.5]),
    )
    obstacle.addToScene(scene)

    # 冗余 Pinocchio 模型 (带 mimic) 仅用于可视化
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=package_paths
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=package_paths
    )
    obstacle.addToPinocchioModels(model_pin, collision_model, visual_model)

    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_start_full)

    # ========================================================================
    # 3. 构造 Optik 求解器 (此时 scene 已含障碍, collision_context 会带上它)
    # ========================================================================
    optik = Optik(scene, group)
    nv = len(optik.v_indices)
    nv_full = model_pin.nv
    dt = 1.0 / control_freq
    print(f"\n=== {model_key} | nv(group)={nv} | dt={dt:.4f} s ===")

    # 硬约束: 关节位置限位 + 关节速度限位 (精确强制, 不可违反)
    v_max = np.hstack([scene.getJointInfo(n).limits.max_velocity for n in joint_names])
    constraints = [PositionLimit(optik, gain=1.0), VelocityLimit(optik, dt, v_max)]

    # CBF 屏障: SelfCollisionBarrier 扫描场景里所有 collision pair,
    # 包括 robot × obstacle_board. 每步取最近的 n_collision_pairs 对,
    # 强制 h(q) = dist - d_min >= 0 (QP 不等式约束).
    barrier = SelfCollisionBarrier(
        optik,
        scene,
        dt=dt,
        options=SelfCollisionBarrierOptions(
            n_collision_pairs=n_collision_pairs,
            d_min=d_min,
            d_max=0.5,
            gain=barrier_gain,
            safe_displacement_gain=0.01,
        ),
    )

    # FrameTask: 6D 位姿跟踪 (priority=1, 最高优先级)
    target_tform = np.eye(4)
    target_tform[:3, :3] = target_rot
    target_tform[:3, 3] = target_pos
    goal = CartesianConfiguration()
    goal.base_frame = base_link
    goal.tip_frame = ee_frame
    goal.tform = target_tform
    frame_task = FrameTask(
        optik,
        scene,
        goal,
        FrameTaskOptions(
            position_cost=1.0,
            orientation_cost=orientation_cost,
            task_gain=task_gain,
            lm_damping=lm_damping,
            max_position_error=0.15,
            max_rotation_error=0.5,
        ),
    )

    # ========================================================================
    # 4. 可视化: 障碍板 + 起点 + 目标
    # ========================================================================
    viz.viewer.scene.add_box(
        "/obstacle_board",
        dimensions=obstacle_dims,
        position=obstacle_pos_arr,
        color=(0.0, 0.3, 1.0),
        opacity=0.4,
    )
    viz.viewer.scene.add_icosphere(
        "/start_marker", radius=0.02, color=(0.0, 200, 0), position=start_ee_pos
    )
    viz.viewer.scene.add_icosphere(
        "/target_marker", radius=0.02, color=(200, 0, 0), position=target_pos
    )

    print(f"\n起点 EE  (世界): ({start_ee_pos[0]:.3f}, {start_ee_pos[1]:.3f}, {start_ee_pos[2]:.3f})")
    print(f"目标 EE  (世界): ({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})")
    print(f"障碍板位置 (世界): ({obstacle_pos_arr[0]:.3f}, {obstacle_pos_arr[1]:.3f}, {obstacle_pos_arr[2]:.3f})")
    print(f"障碍板尺寸 (x,y,z): {obstacle_dims}")

    # ========================================================================
    # 5. Run 1: DLS-LM 基线 (无屏障, 类似传统 DLS-LM IK)
    # ========================================================================
    print("\n=== Run 1: DLS-LM 基线 (Optik 无屏障) ===")
    traj_baseline = run_ik_convergence(
        scene=scene,
        optik=optik,
        frame_task=frame_task,
        barriers=[],
        constraints=constraints,
        q_start_full=q_start_full,
        target_pos_world=target_pos,
        target_rot_world=target_rot,
        nv=nv,
        nv_full=nv_full,
        v_indices=optik.v_indices,
        base_link=base_link,
        ee_frame=ee_frame,
        dt=dt,
        max_iters=max_iters,
        pos_tolerance=pos_tolerance,
        regularization=regularization,
        name="DLS-LM (no barrier)",
        color=(1.0, 0.0, 0.0),
    )
    n_collided_baseline = sum(traj_baseline.in_collision)
    print(f"  收敛: {traj_baseline.converged}")
    print(f"  迭代步数: {len(traj_baseline.positions) - 1}")
    print(f"  最终位置误差: {traj_baseline.final_error * 1000:.2f} mm")
    print(
        f"  碰撞步数: {n_collided_baseline} / {len(traj_baseline.in_collision)}"
        f"  ({n_collided_baseline / max(1, len(traj_baseline.in_collision)) * 100:.0f}% 的步骤处于碰撞)"
    )

    # ========================================================================
    # 6. Run 2: Optik + SelfCollisionBarrier (障碍作为约束嵌进 QP)
    # ========================================================================
    print("\n=== Run 2: Optik + SelfCollisionBarrier ===")
    traj_barrier = run_ik_convergence(
        scene=scene,
        optik=optik,
        frame_task=frame_task,
        barriers=[barrier],
        constraints=constraints,
        q_start_full=q_start_full,
        target_pos_world=target_pos,
        target_rot_world=target_rot,
        nv=nv,
        nv_full=nv_full,
        v_indices=optik.v_indices,
        base_link=base_link,
        ee_frame=ee_frame,
        dt=dt,
        max_iters=max_iters,
        pos_tolerance=pos_tolerance,
        regularization=regularization,
        name="Optik + CBF",
        color=(0.0, 1.0, 0.0),
    )
    n_collided_barrier = sum(traj_barrier.in_collision)
    print(f"  收敛: {traj_barrier.converged}")
    print(f"  迭代步数: {len(traj_barrier.positions) - 1}")
    print(f"  最终位置误差: {traj_barrier.final_error * 1000:.2f} mm")
    print(
        f"  碰撞步数: {n_collided_barrier} / {len(traj_barrier.in_collision)}"
        f"  ({n_collided_barrier / max(1, len(traj_barrier.in_collision)) * 100:.0f}% 的步骤处于碰撞)"
    )

    # ========================================================================
    # 7. 对比可视化: 两条 EE 轨迹 + 回放
    # ========================================================================
    print("\n=== 对比可视化 ===")
    print("  红色轨迹 = DLS-LM 基线 (穿过障碍板)")
    print("  绿色轨迹 = Optik + CBF (绕开障碍板)")
    print("  蓝色板   = 障碍物")
    print("  绿球 = 起点, 红球 = 目标位姿")

    add_trajectory_lines(viz, traj_baseline)
    add_trajectory_lines(viz, traj_barrier)

    # 回放动画: 先放基线 (穿过障碍), 再放带屏障 (绕开障碍)
    playback(viz, traj_baseline, dt, "DLS-LM 基线 (红, 穿过障碍板)")
    time.sleep(0.5)
    viz.display(q_start_full)
    time.sleep(0.3)
    playback(viz, traj_barrier, dt, "Optik + CBF (绿, 绕开障碍板)")

    print("\n回放完成, 保持可视化窗口打开. Ctrl+C 退出.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
