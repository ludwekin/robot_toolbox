#!/usr/bin/env python3
"""
Optik 障碍物规避 demo —— R1 Pro 左臂 + 桌子

对比两种 IK 求解方式让 R1 Pro 左臂到达同一个目标位姿:

  1. 基线 (Optik 无屏障):
       每步最小化末端位姿误差, 在关节空间里走"近似直线"逼近目标,
       完全不考虑障碍 —— 前臂/腕部会直接切进桌子边缘 (红).
  2. Optik + CBF 屏障 (SelfCollisionBarrier):
       把桌子的碰撞几何作为 Control Barrier Function 不等式约束
       直接嵌入 QP 求解过程. 每步求解都强制 robot × table 距离
       >= d_min, 所以原生得到一条贴桌绕行的关节解序列,
       全程零碰撞, 最终仍收敛到同一目标位姿 (绿).

这正是 Optik 相对传统 DLS-LM IK 的核心优势:
  - 传统 IK 只解出"一个"目标关节角, 路径是否撞障碍要事后检查.
  - Optik 把障碍直接嵌进求解器, 求解 IK 的同时就完成了避障,
    输出的就是可直接执行的避障轨迹.

模型: r1_pro (7-DOF 左臂, 全 31-DOF 底盘+双臂模型)
场景: 一张桌子 (桌面 + 四条桌腿, 桌面略低于目标位姿)
目标: 左臂末端 (left_gripper_link) 运动到 torso_link4 坐标系下
      [0.4, 0.3, 0, 0, -1.57, 0]  (位置 m + RPY rad)
起点: 模型 SRDF 默认构型 (starting_joint_config)

Usage:
    pixi run python example_optik_obstacle_avoidance_r1pro.py
    pixi run python example_optik_obstacle_avoidance_r1pro.py --d-min 0.02 --host localhost
"""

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


def make_tform(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """由旋转矩阵和位置构建齐次变换矩阵."""
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(pos, float)
    return t


def run_ik_convergence(
    *,
    scene: Scene,
    optik: Optik,
    frame_task: FrameTask,
    barriers: list,
    constraints: list,
    q_start_full: np.ndarray,
    target_pos_world: np.ndarray,
    nv: int,
    nv_full: int,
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
    scene.setJointPositions(q_start_full)

    delta_q = np.zeros(nv)
    delta_q_full = np.zeros(nv_full)
    traj = IkTrajectory(name=name, color=color)
    traj.positions.append(q_start_full.copy())
    traj.ee_positions.append(scene.forwardKinematics(q_start_full, ee_frame)[:3, 3].copy())
    traj.in_collision.append(bool(scene.hasCollisions(q_start_full)))

    for i in range(max_iters):
        q_current = scene.getCurrentJointPositions()

        # 求解一步 QP-IK: tasks + constraints + barriers.
        # FrameTask 的目标位姿固定以 torso_link4 为基准系, 由 solver 内部自动
        # 与 torso_link4 的当前世界位姿合成, 无需在循环里手动重设.
        try:
            optik.solveIk(scene, [frame_task], constraints, barriers, delta_q, regularization)
        except RuntimeError as e:
            delta_q[:] = 0.0
            print(f"  [warn] {name} solve failed at iter {i}: {e}")

        # 散射到全模型速度空间
        delta_q_full[:] = 0.0
        delta_q_full[optik.v_indices] = delta_q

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
    d_min: float = 0.015,
    barrier_gain: float = 5.0,
    n_collision_pairs: int = 16,
    control_freq: float = 100.0,
    max_iters: int = 300,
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
    # 1. 加载 r1_pro 模型 + 场景
    # ========================================================================
    model_key = "r1_pro_left"
    md = get_model_data()[model_key]
    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    package_paths = [
        get_package_share_dir(),
        urdf_dir,
        str(ASSETS_DIR),
        str(ASSETS_DIR / "r1pro_robot_description"),
    ]

    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        "r1pro_table_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=md.yaml_config_path,
    )

    group = md.default_joint_group
    ee_frame = md.ee_names[0]
    joint_names = scene.getJointGroupInfo(group).joint_names
    q_start_full = np.array(md.starting_joint_config)

    # ========================================================================
    # 2. 目标位姿 (torso_link4 坐标系): [0.4, 0.3, 0, 0, -1.57, 0]
    #    FrameTask 的 base_frame = torso_link4, 目标变换直接写成该系下的位姿.
    # ========================================================================
    target_pos = np.array([0.4, 0.3, 0.0])
    target_rot = pin.rpy.rpyToMatrix(0.0, -np.pi / 2, 0.0)
    target_tform_torso = make_tform(target_rot, target_pos)

    T_torso_world = scene.forwardKinematics(q_start_full, "torso_link4")
    target_pos_world = (T_torso_world @ target_tform_torso)[:3, 3]

    # ========================================================================
    # 3. 加一张桌子 (桌面略低于目标位姿, 挡在直线上)
    #    注意: 必须在构造 Optik 之前把障碍加进 Scene, 因为 Optik 构造时会
    #    快照 scene 的 collision model 到内部 CollisionContext, 后续
    #    SelfCollisionBarrier 直接在这个快照上做距离查询.
    # ========================================================================
    table_top_z = 1.105
    table_dims = (0.40, 0.60, 0.03)  # (x, y, z) 桌面
    table_center = np.array([0.22, 0.20, table_top_z - 0.5 * table_dims[2]])
    table_color = np.array([0.55, 0.36, 0.20, 0.7])

    table = ObstacleConfig(
        name="table",
        geom=coal.Box(*table_dims),
        parent_frame="universe",
        tform=make_tform(np.eye(3), table_center),
        color=table_color,
    )
    table.addToScene(scene)

    # 冗余 Pinocchio 模型 (带 mimic) 用于可视化
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=package_paths
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=package_paths
    )
    table.addToPinocchioModels(model_pin, collision_model, visual_model)

    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_start_full)

    # ========================================================================
    # 4. 构造 Optik 求解器 (此时 scene 已含桌子, collision_context 会带上它)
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
    # 包括 robot × table. 每步取最近的 n_collision_pairs 对,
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

    # FrameTask: 6D 位姿跟踪, 目标在 torso_link4 坐标系下 (priority=1)
    goal = CartesianConfiguration()
    goal.base_frame = "torso_link4"
    goal.tip_frame = ee_frame
    goal.tform = target_tform_torso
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
    # 5. 可视化: 桌子 + 起点 + 目标
    # ========================================================================
    viz.viewer.scene.add_box(
        "/table",
        dimensions=table_dims,
        position=table_center,
        color=(0.55, 0.36, 0.20),
        opacity=0.7,
    )

    start_ee_pos = scene.forwardKinematics(q_start_full, ee_frame)[:3, 3]
    viz.viewer.scene.add_icosphere(
        "/start_marker", radius=0.02, color=(0.0, 200, 0), position=start_ee_pos
    )
    viz.viewer.scene.add_icosphere(
        "/target_marker", radius=0.02, color=(200, 0, 0), position=target_pos_world
    )

    print(f"\n起点 EE  (世界): ({start_ee_pos[0]:.3f}, {start_ee_pos[1]:.3f}, {start_ee_pos[2]:.3f})")
    print(f"目标 EE  (世界): ({target_pos_world[0]:.3f}, {target_pos_world[1]:.3f}, {target_pos_world[2]:.3f})")
    print(f"目标 EE  (torso_link4): [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}]  RPY [0, -1.57, 0]")
    print(f"桌面位置 (世界): ({table_center[0]:.3f}, {table_center[1]:.3f}, top={table_top_z:.3f})")
    print(f"桌面尺寸 (x,y,z): {table_dims}")

    # ========================================================================
    # 6. Run 1: 基线 (无屏障, 类似传统 DLS-LM IK)
    # ========================================================================
    print("\n=== Run 1: 基线 (Optik 无屏障) ===")
    traj_baseline = run_ik_convergence(
        scene=scene,
        optik=optik,
        frame_task=frame_task,
        barriers=[],
        constraints=constraints,
        q_start_full=q_start_full,
        target_pos_world=target_pos_world,
        nv=nv,
        nv_full=nv_full,
        ee_frame=ee_frame,
        dt=dt,
        max_iters=max_iters,
        pos_tolerance=pos_tolerance,
        regularization=regularization,
        name="baseline (no barrier)",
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
    # 7. Run 2: Optik + SelfCollisionBarrier (障碍作为约束嵌进 QP)
    # ========================================================================
    print("\n=== Run 2: Optik + SelfCollisionBarrier ===")
    traj_barrier = run_ik_convergence(
        scene=scene,
        optik=optik,
        frame_task=frame_task,
        barriers=[barrier],
        constraints=constraints,
        q_start_full=q_start_full,
        target_pos_world=target_pos_world,
        nv=nv,
        nv_full=nv_full,
        ee_frame=ee_frame,
        dt=dt,
        max_iters=max_iters,
        pos_tolerance=pos_tolerance,
        regularization=regularization,
        name="optik + CBF",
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
    # 8. 对比可视化: 两条 EE 轨迹 + 回放
    # ========================================================================
    print("\n=== 对比可视化 ===")
    print("  红色轨迹 = 基线 (切入桌沿)")
    print("  绿色轨迹 = Optik + CBF (贴桌绕行, 零碰撞)")
    print("  棕色桌面 = 障碍物")
    print("  绿球 = 起点, 红球 = 目标位姿")

    add_trajectory_lines(viz, traj_baseline)
    add_trajectory_lines(viz, traj_barrier)

    # 回放动画: 先放基线 (穿桌), 再放带屏障 (绕桌)
    playback(viz, traj_baseline, dt, "基线 (红, 切入桌沿)")
    time.sleep(0.5)
    viz.display(q_start_full)
    time.sleep(0.3)
    playback(viz, traj_barrier, dt, "Optik + CBF (绿, 贴桌绕行)")

    print("\n回放完成, 保持可视化窗口打开. Ctrl+C 退出.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
