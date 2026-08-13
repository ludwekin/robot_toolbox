#!/usr/bin/env python3
"""
用 galexea_left 画两个爱心：
  1. 桌面爱心 —— 在水平桌面（z=0.15）上画，工具朝下
  2. 立面爱心 —— 在 x=0.24 的竖直平面（机械臂正前方）上画，工具水平朝前

两张爱心用同一条参数曲线，只是映射到不同的平面 + 不同的末端姿态。
规划部分完全复用 CartesianPathPlanner，造路点是唯一需要改的地方。
"""
import sys
import time
import re

import tyro
import xacro
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

try:
    import coal
except ModuleNotFoundError:
    import hppfcl as coal

import matplotlib.pyplot as plt

from common import ObstacleConfig, get_home_configuration, get_model_data, ASSETS_DIR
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


def heart_2d(size: float = 0.12, num: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """经典心形参数曲线，返回居中后的 (x, y) 二维点（单位 m），已闭合。"""
    t = np.linspace(0.0, 2.0 * np.pi, num + 1)
    x = 16.0 * np.sin(t) ** 3
    y = 13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t)
    return (x - x.mean()) * size / 32.0, (y - y.mean()) * size / 32.0


def make_desktop_heart(
    base: str, tip: str, center: np.ndarray, size: float, num: int
) -> CartesianPath:
    """桌面爱心：画在水平面（x-y，z 固定），工具竖直朝下。

    gripper 的 x 轴是工具指向（手指方向）。让它指向 -z（向下）：
        R 的列 = [gripper_x, gripper_y, gripper_z] 在世界系下的表达
        gripper_x = (0,0,-1), gripper_y = (0,1,0)  =>  gripper_z = (1,0,0)
    心形的 (u, v) 映射到世界的, z 不变。
    """
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    u, v = heart_2d(size, num)
    tforms = []
    for ui, vi in zip(u, v):
        T = np.eye(4)
        T[:3, :3] = R
        T[0, 3] = center[0] + ui
        T[1, 3] = center[1] + vi
        T[2, 3] = center[2]
        tforms.append(T)
    return CartesianPath([base], [tip], [tforms])


def make_wall_heart(
    base: str, tip: str, center: np.ndarray, size: float, num: int
) -> CartesianPath:
    """立面爱心：画在 x=0.24 的竖直平面（y-z），工具水平朝前（+x）。

    姿态取单位阵（与 home 一致）：gripper_x = +x，正好垂直指向墙面。
    心形 (u, v) 映射到世界的 (y, z)，v 是心形“上方” -> 世界 +z（正立）。
    """
    R = np.eye(3)
    u, v = heart_2d(size, num)
    tforms = []
    for ui, vi in zip(u, v):
        T = np.eye(4)
        T[:3, :3] = R
        T[0, 3] = center[0]
        T[1, 3] = center[1] + ui
        T[2, 3] = center[2] + vi
        tforms.append(T)
    return CartesianPath([base], [tip], [tforms])


def add_adapter_plate(
    urdf_xml: str,
    dz: float = 0.01,
    length: float = 0.14,
    width: float = 0.10,
    color: tuple = (0.2, 0.8, 0.2, 1.0),
) -> str:
    """在 URDF 顶部插转接板：固定关节把 base_link 抬高 dz，并给板子一个可视实体。

    方式 B（规范建模）：新加根 link `adapter_base`，Scene 的世界根 `universe` 挂到它
    （单位阵），再经固定关节连到 base_link。于是 world(universe) ≠ base_link：world
    原点落在桌面/安装基准，base_link 抬高 dz。

    板子尺寸 length(x) × width(y) × dz(z)，绿色（仅可视化，不加碰撞体——板子与桌面、
    底座本就贴合，加碰撞会引入一堆常态误报）。板子放在桌面(z=0)与 base_link(z=dz)
    之间，所以 visual origin 取 z=dz/2。转接板的 x/y 偏移可自行扩展 joint origin。
    """
    robot_tag = re.search(r"<robot[^>]*>", urdf_xml).group(0)  # 定位 <robot ...>，跳过 <?xml?>
    rgba = " ".join(f"{c}" for c in color)
    adapter = (
        '<link name="adapter_base">'
        f'<visual><origin xyz="0 0 {dz / 2}" rpy="0 0 0"/>'
        f'<geometry><box size="{length} {width} {dz}"/></geometry>'
        f'<material name="adapter_plate"><color rgba="{rgba}"/></material></visual>'
        "</link>"
        '<joint name="adapter_plate_joint" type="fixed">'
        f'<origin xyz="0 0 {dz}" rpy="0 0 0"/>'
        '<parent link="adapter_base"/>'
        '<child link="base_link"/>'
        "</joint>"
    )
    return urdf_xml.replace(robot_tag, robot_tag + adapter, 1)


def plan_heart(planner, path, q_full, label):
    q_start = JointConfiguration()
    q_start.positions = q_full
    print(f"  规划 {label} ...")
    t0 = time.time()
    try:
        traj = planner.plan(path, q_start)
    except RuntimeError as e:
        print(f"  {label} 规划失败: {e}")
        sys.exit(1)
    pv, pa = planner.compute_peak_limit_ratios(traj)
    print(
        f"  {label}: {(time.time() - t0) * 1e3:.0f} ms, "
        f"{len(traj.times)} 步, {traj.times[-1]:.2f} s, "
        f"峰值速度/限={pv:.2f} 加速度/限={pa:.2f}"
    )
    return traj


def plan_transition(
    scene: Scene,
    group: str,
    q_from: np.ndarray,
    q_to: np.ndarray,
    dt: float,
    num_interp: int = 12,
) -> object:
    """用 TOPP-RA 生成一段关节空间过渡轨迹，从 q_from 平滑走到 q_to。

    CartesianPathPlanner 的 plan() 会先把臂收敛到路径首点再开始记录轨迹，
    所以两段爱心之间会有跳变。这里在关节空间补一段时间最优轨迹把它们接上，
    自动满足关节速度/加速度极限。两个端点严格等于输入，保证前后连续。

    限值（速度/加速度/jerk）全部来自 yaml（left_arm_toolbox_config.yaml），
    TOPPRAOptions 用默认 scale=1.0，即 yaml 的值就是真实生效上限。
    """
    names = scene.getJointGroupInfo(group).joint_names
    waypoints = [
        np.array(q_from) * (1.0 - s) + np.array(q_to) * s
        for s in np.linspace(0.0, 1.0, num_interp)
    ]
    joint_path = JointPath()
    joint_path.joint_names = names
    joint_path.positions = waypoints
    toppra = PathParameterizerTOPPRA(scene, group)
    traj = toppra.generate(joint_path, TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic))
    print(
        f"  过渡: {len(traj.times)} 步, {traj.times[-1]:.2f} s, "
        f"首点连续={np.allclose(traj.positions[0], q_from, atol=1e-3)}, "
        f"末点连续={np.allclose(traj.positions[-1], q_to, atol=1e-3)}"
    )
    return traj


def check_collisions(scene, group, traj, label):
    """逐采样点检查自碰撞 + 环境碰撞（Scene 里所有启用的碰撞对）。

    真机下发前的安全网：只要任何一个采样点 hasCollisions 为真就中止。
    注意这是“检测”不是“规避”——它不会绕开障碍，只会告诉你这条轨迹安不安全。
    """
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
        print(
            f"  ✗ {label}: {bad}/{len(traj.positions)} 点碰撞"
            f"（首次 @ t={first_bad_t:.3f}s）—— 已中止，切勿下发真机！"
        )
        sys.exit(1)


def main(
    model: str = "galexea_left",
    size: float = 0.12,
    num_points: int = 120,
    dt: float = 0.01,
    adapter_thickness: float = 0.01,
    plate_length: float = 0.14,
    plate_width: float = 0.10,
    desktop_height: float = 0.32,
    max_linear_speed: float = 0.15,
    max_angular_speed: float = 0.6,
    speed_mode: CartesianSpeedMode = CartesianSpeedMode.TimeOptimal,
    host: str = "localhost",
    port: str = "8000",
    export: str = "",
) -> None:
    """画桌面爱心 + 立面爱心。

    坐标约定（方式 B）：world(universe) 原点 = 桌面表面，base_link 经转接板抬高
    `adapter_thickness`。爱心与桌面都用世界系表达，高度直接 = 距桌面多少米。

    Args:
        model: 机器人模型名（默认 galexea_left）。
        size: 爱心宽度（m）。
        num_points: 每条心形曲线的采样点数（越多越平滑）。
        dt: 输出轨迹采样周期（s），也是真机控制周期参考。
        adapter_thickness: 转接板厚度（m），base_link 相对桌面的抬高量。
        plate_length: 转接板长度（m，沿 x）。
        plate_width: 转接板宽度（m，沿 y）。
        desktop_height: 桌面爱心高度（m，世界系=距桌面），默认 0.32 留足余量。
        speed_mode: TimeOptimal（时间最优）/ Bounded（限速梯形）。
        host: Viser 可视化 host。
        port: Viser 可视化 port。
    """
    md = get_model_data().get(model)
    if md is None:
        print(f"未知模型: {model}")
        sys.exit(1)

    # galexea 是本地资源（未安装），mesh 路径相对 urdf，需要把 urdf 目录加进 package_paths
    urdf_dir = str(ASSETS_DIR / "galexea_left_arm_description" / "urdf")
    pkg = [
        get_package_share_dir(),
        urdf_dir,
        str(ASSETS_DIR),
        str(ASSETS_DIR / "galexea_left_arm_description"),
    ]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    # 方式 B：把转接板建进 URDF，base_link 抬高 adapter_thickness，world 原点=桌面
    urdf_xml = add_adapter_plate(urdf_xml, adapter_thickness, plate_length, plate_width)

    scene = Scene(
        "heart_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    # 配置文件里的好位姿，仅当 IK 种子用（让 planner 收敛到好的解），不是真机起点
    q_seed = get_home_configuration(scene, md)
    # 真实开机位姿：全零（joint2/joint3 正好在限位上，是个折叠贴身的位姿）
    q_boot = np.zeros(len(q_seed))
    scene.setJointPositions(q_boot)

    base = md.base_link
    tip = md.ee_names[0]
    group = md.default_joint_group
    q_indices = scene.getJointGroupInfo(group).q_indices
    world = "universe"

    # ── 造两张爱心路径（世界系表达，高度直接=距桌面高度）──
    # 桌面爱心：画在桌面正上方（x 跟桌面中心 table_center_x），高度 desktop_height（默认 12cm）。
    #          gripper 朝下时手指尖在 tooltip 下方约 6cm，12cm 高度下手指尖距桌面约 6cm，不碰。
    # 立面爱心：x=0.24（机械臂正前方的墙面），中心高 40cm。
    desktop_path = make_desktop_heart(
        world, tip, np.array([0.30, 0.0, desktop_height]), size, num_points
    )
    wall_path = make_wall_heart(
        world, tip, np.array([0.24, 0.0, 0.40]), size, num_points
    )

    # ── 规划器（两段共用）──
    # 限值（速度/加速度/jerk）全部来自 yaml，这里 scale 用默认 1.0，即 yaml 值直接生效。
    options = CartesianPlannerOptions(
        group_name=group,
        dt=dt,
        max_linear_speed=max_linear_speed,
        max_angular_speed=max_angular_speed,
        max_position_error=0.01,
        max_orientation_error=0.1,
        speed_mode=speed_mode,
        # 放宽到 1cm：默认 0.5cm 时每个 diff-IK 点都成 TOPP-RA 倒角点，伺服抖动会让
        # 某些高度（如桌面 0.12m）的倒角弧不可行；1cm 更稳，且与 1cm 路径容差一致。
        toppra_waypoint_spacing=0.01,
    )
    planner = CartesianPathPlanner(scene, options)

    # 两段爱心都用“好位姿”当 IK 种子（plan() 会先收敛到各自首点，收敛过程不入轨迹）。
    # 种子只影响收敛到哪个 IK 解，不影响轨迹合法性。
    traj_desktop = plan_heart(planner, desktop_path, q_seed, "桌面爱心")
    q_after_desktop = scene.toFullJointPositions(group, traj_desktop.positions[-1])
    traj_wall = plan_heart(planner, wall_path, q_after_desktop, "立面爱心")

    # 过渡 0：真实开机位姿(全零) -> 桌面爱心首点
    traj_to_desktop = plan_transition(
        scene, group, q_boot[q_indices], np.array(traj_desktop.positions[0]), dt
    )
    # 过渡 1：桌面爱心末位姿 -> 立面爱心首点
    traj_to_wall = plan_transition(
        scene,
        group,
        np.array(traj_desktop.positions[-1]),
        np.array(traj_wall.positions[0]),
        dt,
    )

    # ── 碰撞检测：自碰撞 + 桌面，逐段校验全轨迹（真机下发前的安全网）──
    print("碰撞检测（自碰撞 + 桌面）:")
    check_collisions(scene, group, traj_to_desktop, "过渡0 开机→桌面")
    check_collisions(scene, group, traj_desktop, "桌面爱心")
    check_collisions(scene, group, traj_to_wall, "过渡1 桌面→墙面")
    check_collisions(scene, group, traj_wall, "立面爱心")

    # ── 导出 npz（真机下发用）──
    if export:
        positions = np.vstack(
            [np.array(t.positions) for t in [traj_to_desktop, traj_desktop, traj_to_wall, traj_wall]]
        )
        velocities = np.zeros_like(positions)
        velocities[:-1] = (positions[1:] - positions[:-1]) / dt
        velocities[-1] = velocities[-2]
        peak_v = float(np.max(np.abs(velocities)))
        np.savez(
            export, positions=positions, velocities=velocities, dt=np.array(dt),
            joint_names=np.array(traj_desktop.joint_names), peak_velocity=np.array(peak_v),
        )
        print(f"轨迹已导出: {export}  ({len(positions)} 点, {len(positions)*dt:.1f}s, 峰值 {peak_v:.2f} rad/s)")

    # ── 可视化 ──
    # 建一个带“桌面 + 墙面”视觉背景的 pinocchio 模型（仅渲染，不影响规划）
    pin_model = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg
    )
    visual_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg
    )

    wall = ObstacleConfig(
        name="wall",
        geom=coal.Box(0.005, 0.25, 0.35),
        parent_frame="universe",
        tform=pin.SE3(np.eye(3), np.array([0.24, 0.0, 0.42])).homogeneous,
        color=np.array([0.50, 0.62, 0.82, 0.35]),
    )
    wall.addToPinocchioModels(pin_model, collision_model, visual_model)

    viz = ViserVisualizer(pin_model, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_boot)

    # 参考路径（绿色）：爱心 waypoint 已用世界系(universe)表达，平移即世界坐标
    def reference_positions(path: CartesianPath) -> np.ndarray:
        return np.array([T[:3, 3] for T in path.tforms[0]])

    visualizePositionTrace(
        viz,
        reference_positions(desktop_path),
        trace_name="/ref/desktop",
        waypoint_root="/ref_wp/desktop",
        trace_color=(40, 180, 40),
        waypoint_color=(40, 180, 40),
        line_width=4.0,
        waypoint_radius=0.003,
        draw_waypoints=False,
    )
    visualizePositionTrace(
        viz,
        reference_positions(wall_path),
        trace_name="/ref/wall",
        waypoint_root="/ref_wp/wall",
        trace_color=(40, 180, 40),
        waypoint_color=(40, 180, 40),
        line_width=4.0,
        waypoint_radius=0.003,
        draw_waypoints=False,
    )

    # 实际轨迹：FK 后的末端位置（红=爱心，橙=过渡）
    scene.setJointPositions(q_boot)
    visualizeJointTrajectory(
        viz, scene, traj_to_desktop, [tip], color=(240, 170, 40), name="/actual/to_desktop"
    )
    scene.setJointPositions(scene.toFullJointPositions(group, traj_desktop.positions[0]))
    visualizeJointTrajectory(
        viz, scene, traj_desktop, [tip], color=(220, 40, 40), name="/actual/desktop"
    )
    scene.setJointPositions(q_after_desktop)
    visualizeJointTrajectory(
        viz, scene, traj_to_wall, [tip], color=(240, 170, 40), name="/actual/to_wall"
    )
    scene.setJointPositions(scene.toFullJointPositions(group, traj_wall.positions[0]))
    visualizeJointTrajectory(
        viz, scene, traj_wall, [tip], color=(220, 40, 40), name="/actual/wall"
    )

    # 关节曲线
    fig = plotJointTrajectory(
        traj_desktop,
        scene,
        group_name=group,
        title="Desktop Heart — Joint Trajectory",
        positions=True,
        velocities=True,
    )
    plt.ion()
    plt.show(block=False)
    plt.pause(0.2)

    print("\n播放轨迹（开机 → 桌面爱心 → 过渡 → 立面爱心），Ctrl+C 退出。")

    def play(traj):
        for group_positions in traj.positions:
            t_start = time.perf_counter()
            q_play = scene.toFullJointPositions(group, group_positions)
            viz.display(q_play)
            scene.setJointPositions(q_play)
            fig.canvas.flush_events()
            time.sleep(max(0.0, dt - (time.perf_counter() - t_start)))

    try:
        while True:
            play(traj_to_desktop)
            play(traj_desktop)
            play(traj_to_wall)
            play(traj_wall)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
