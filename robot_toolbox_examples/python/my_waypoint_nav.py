#!/usr/bin/env python3
"""
交互式笛卡尔导航 demo（带关节空间兜底）：
  1. 拖动 gizmo 设置目标位姿（位置 + 姿态）
  2. 点击 "Go to target" → 先试笛卡尔直线规划，
     失败（奇异点/不可达）则自动切换关节空间运动（IK + TOPP-RA）
  3. 再拖 gizmo → 再点按钮 → 去下一个位置
"""
import time
import tyro
import xacro
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import get_home_configuration, get_model_data
from robot_toolbox.core import (
    Scene, JointConfiguration, JointPath,
    CartesianPath, CartesianConfiguration,
)
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner, CartesianPlannerOptions, CartesianSpeedMode,
)
from robot_toolbox.simple_ik import SimpleIk, SimpleIkOptions
from robot_toolbox.toppra import (
    PathParameterizerTOPPRA, TOPPRAOptions, SplineFittingMode,
)


@tyro.cli
def main(
    model: str = "ur5",
    max_linear_speed: float = 0.2,
    max_angular_speed: float = 0.5,
    dt: float = 0.01,
    host: str = "localhost",
    port: str = "8000",
):
    md = get_model_data()[model]
    pkg = [get_package_share_dir()]
    urdf = xacro.process_file(md.urdf_path).toxml()
    srdf = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        "nav_scene",
        urdf=urdf, srdf=srdf,
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    q_full = get_home_configuration(scene, md)
    scene.setJointPositions(q_full)

    group = md.default_joint_group
    base_link = md.base_link
    tip_frame = md.ee_names[0]
    q_indices = scene.getJointGroupInfo(group).q_indices

    # ── 可视化模型 ──
    pin_model = pin.buildModelFromXML(urdf, mimic=True)
    col_model = pin.buildGeomFromUrdfString(
        pin_model, urdf, pin.GeometryType.COLLISION, package_dirs=pkg
    )
    vis_model = pin.buildGeomFromUrdfString(
        pin_model, urdf, pin.GeometryType.VISUAL, package_dirs=pkg
    )
    viz = ViserVisualizer(pin_model, col_model, vis_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_full)

    # ── 笛卡尔规划器（容差放松，Bounded 模式更能扛奇异点）──
    cart_options = CartesianPlannerOptions(
        group_name=group, dt=dt,
        max_linear_speed=max_linear_speed,
        max_angular_speed=max_angular_speed,
        max_position_error=0.05,        # 放宽到 5cm（原 1cm 太严）
        max_orientation_error=0.2,      # 放宽到 0.2 rad
        speed_mode=CartesianSpeedMode.Bounded,   # Bounded 比 TimeOptimal 更稳
    )
    cart_planner = CartesianPathPlanner(scene, cart_options)

    # ── 关节空间兜底工具：IK + TOPP-RA ──
    ik_options = SimpleIkOptions(
        group_name=group,
        max_iters=200,
        max_restarts=50,          # 大幅增加，提高成功率
        step_size=0.5,
        check_collisions=False,
        fast_return=True,
    )
    ik_solver = SimpleIk(scene, ik_options)
    toppra = PathParameterizerTOPPRA(scene, group)

    q_home_group = q_full[q_indices].copy()   # home 的组内关节角，用于中转

    # ── gizmo ──
    world_T_base = scene.forwardKinematics(q_full, base_link)
    base_T_tip = scene.forwardKinematics(q_full, tip_frame, base_link)
    world_T_tip = world_T_base @ base_T_tip

    controls = viz.viewer.scene.add_transform_controls(
        "/target_gizmo",
        depth_test=False, scale=0.4,    # 放大，更容易抓
        disable_sliders=False, visible=True,
    )
    controls.position = world_T_tip[:3, 3]
    controls.wxyz = pin.Quaternion(world_T_tip[:3, :3]).coeffs()[[3, 0, 1, 2]]

    go_button = viz.viewer.gui.add_button("Go to target")
    home_button = viz.viewer.gui.add_button("Reset to home")
    random_button = viz.viewer.gui.add_button("Random target")

    moving = [False]   # 用 list 包装以便闭包修改

    def play_trajectory(traj):
        """播放 JointTrajectory 并更新 scene 状态。"""
        for group_positions in traj.positions:
            t_start = time.perf_counter()
            q_play = scene.toFullJointPositions(group, group_positions)
            viz.display(q_play)
            time.sleep(max(0.0, dt - (time.perf_counter() - t_start)))
        q_end = scene.toFullJointPositions(group, traj.positions[-1])
        scene.setJointPositions(q_end)

    def plan_joint_space(q_current, target_pose, via_home=False):
        """
        关节空间兜底：IK 解出目标关节角 → JointPath → TOPP-RA。
        via_home=True 时走 current → home → target 两段，绕开奇异区域。
        """
        goal = CartesianConfiguration()
        goal.base_frame = base_link
        goal.tip_frame = tip_frame
        goal.tform = target_pose

        cur_group = q_current[q_indices]
        solution = JointConfiguration()

        # IK：先从当前关节角种子试，再从 home 种子试
        for seed_label, seed_q in [("当前", cur_group), ("home", q_home_group)]:
            start = JointConfiguration()
            start.positions = seed_q.copy()
            if ik_solver.solveIk(goal, start, solution):
                break
        else:
            raise RuntimeError(
                f"IK 无解：目标不可达\n"
                f"  位置 (base 系): {target_pose[:3, 3]}\n"
                f"  可能离工作空间边界太远，或姿态物理上不可达"
            )

        target_group = np.array(solution.positions).copy()
        names = scene.getJointGroupInfo(group).joint_names

        # 关键 waypoint 列表
        if via_home:
            key_points = [cur_group.copy(), q_home_group.copy(), target_group]
        else:
            key_points = [cur_group.copy(), target_group]

        # 在相邻 waypoint 之间插值加密，给 TOPP-RA 足够的数据点
        dense_positions = []
        for seg in range(len(key_points) - 1):
            for j in range(5):   # 每段 5 个中间点
                alpha = j / 5.0
                dense_positions.append(
                    key_points[seg] * (1 - alpha) + key_points[seg + 1] * alpha
                )
        dense_positions.append(key_points[-1])

        joint_path = JointPath()
        joint_path.joint_names = names
        joint_path.positions = dense_positions

        opts = TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic)
        return toppra.generate(joint_path, opts)

    def find_closest_reachable(q_current, target_pose):
        """
        沿 base→target 方向逐步收缩目标位置，直到 IK 能解。
        返回 (收缩后的位姿矩阵, IK 解) 或 None。
        """
        base_pos = np.zeros(3)   # base 系原点
        target_pos = target_pose[:3, 3].copy()
        direction = target_pos - base_pos
        cur_group = q_current[q_indices]

        goal = CartesianConfiguration()
        goal.base_frame = base_link
        goal.tip_frame = tip_frame

        # 从 90% 开始，每次缩 5%，直到 30%
        for scale in np.arange(0.9, 0.25, -0.05):
            scaled = target_pose.copy()
            scaled[:3, 3] = base_pos + direction * scale

            goal.tform = scaled
            start = JointConfiguration()
            start.positions = cur_group.copy()
            solution = JointConfiguration()
            if ik_solver.solveIk(goal, start, solution):
                return scaled, solution
        return None

    def navigate_to(target_pose, label=""):
        """
        关节空间导航（快速、可靠、永不卡死）：
          1. IK 直达 + TOPP-RA
          2. 经 home 中转
          3. 最近可达点（目标超出工作空间时）
        """
        q_current = scene.getCurrentJointPositions()
        current_pose = scene.forwardKinematics(q_current, tip_frame, base_link)
        pos_diff = np.linalg.norm(target_pose[:3, 3] - current_pose[:3, 3])
        if pos_diff < 0.005:
            print("  距离太近，跳过")
            return

        # 策略 1：IK 直达
        try:
            traj = plan_joint_space(q_current, target_pose, via_home=False)
            print(f"  [IK直达] {traj.times[-1]:.2f} s, {len(traj.times)} 步")
            play_trajectory(traj)
            print(f"  {label}✓")
            return
        except RuntimeError as e:
            print(f"  ① IK直达失败: {e.args[0][:50]}...")

        # 策略 2：经 home 中转
        try:
            traj = plan_joint_space(q_current, target_pose, via_home=True)
            print(f"  [经home] {traj.times[-1]:.2f} s, {len(traj.times)} 步")
            play_trajectory(traj)
            print(f"  {label}✓")
            return
        except RuntimeError as e:
            print(f"  ② 经home失败: {e.args[0][:50]}...")

        # 策略 3：最近可达点
        print("  ③ 尝试最近可达点...")
        closest = find_closest_reachable(q_current, target_pose)
        if closest is not None:
            scaled_pose, ik_sol = closest
            sp = scaled_pose[:3, 3]
            tp = target_pose[:3, 3]
            print(f"     收缩到 ({sp[0]:.2f}, {sp[1]:.2f}, {sp[2]:.2f}), "
                  f"距目标 {np.linalg.norm(tp - sp):.2f} m")
            names = scene.getJointGroupInfo(group).joint_names
            joint_path = JointPath()
            joint_path.joint_names = names
            joint_path.positions = [
                q_current[q_indices].copy(),
                q_home_group.copy(),
                np.array(ik_sol.positions).copy(),
            ]
            opts = TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic)
            traj = toppra.generate(joint_path, opts)
            print(f"  [最近可达点] {traj.times[-1]:.2f} s, {len(traj.times)} 步")
            play_trajectory(traj)
            print(f"  {label}✓ (最近可达)")
        else:
            print("  全部失败，换别的地方试试")

    def go_to_target(_):
        if moving[0]:
            return
        moving[0] = True
        go_button.disabled = True
        home_button.disabled = True
        random_button.disabled = True
        try:
            q_current = scene.getCurrentJointPositions()
            world_T_base_now = scene.forwardKinematics(q_current, base_link)
            world_T_target = pin.SE3(
                pin.Quaternion(controls.wxyz[[1, 2, 3, 0]]), controls.position
            ).homogeneous
            target_pose = np.linalg.inv(world_T_base_now) @ world_T_target

            # 调试：打印 gizmo 原始世界坐标，确认 gizmo 确实被拖动了
            wp = controls.position
            print(f"\n  gizmo 世界坐标: ({wp[0]:.3f}, {wp[1]:.3f}, {wp[2]:.3f})")
            bp = target_pose[:3, 3]
            print(f"  base 系坐标:   ({bp[0]:.3f}, {bp[1]:.3f}, {bp[2]:.3f})")
            dist_from_base = np.linalg.norm(bp)
            print(f"  离基座距离:     {dist_from_base:.3f} m" +
                  ("  ⚠ 超出UR5工作空间(~0.85m)!" if dist_from_base > 0.85 else ""))

            navigate_to(target_pose, "到达目标 ")
        except RuntimeError as e:
            print(f"  ✗ 失败: {e}")
        finally:
            moving[0] = False
            go_button.disabled = False
            home_button.disabled = False
            random_button.disabled = False

    go_button.on_click(go_to_target)

    def reset_home(_):
        if moving[0]:
            return
        moving[0] = True
        go_button.disabled = True
        home_button.disabled = True
        random_button.disabled = True
        try:
            q_current = scene.getCurrentJointPositions()
            cur_group = q_current[q_indices]

            pos_diff = np.linalg.norm(cur_group - q_home_group)
            if pos_diff < 0.01:
                print("  已经在 home 附近")
                return

            print(f"返回 home... (关节空间距离 {pos_diff:.3f} rad)")

            # 直接关节空间路径：current → home，不走 IK
            dense = []
            for j in range(10):
                alpha = j / 10.0
                dense.append(cur_group * (1 - alpha) + q_home_group * alpha)
            dense.append(q_home_group.copy())

            joint_path = JointPath()
            joint_path.joint_names = scene.getJointGroupInfo(group).joint_names
            joint_path.positions = dense

            opts = TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic)
            traj = toppra.generate(joint_path, opts)
            print(f"  {traj.times[-1]:.2f} s, {len(traj.times)} 步")
            play_trajectory(traj)
            scene.setJointPositions(q_full)
            print("  已回到 home ✓")
        except Exception as e:
            print(f"  ✗ 返回失败: {e}")
        finally:
            moving[0] = False
            go_button.disabled = False
            home_button.disabled = False
            random_button.disabled = False

    home_button.on_click(reset_home)

    def random_target(_):
        """随机生成一个无碰撞关节构型，FK 算出末端位姿，更新 gizmo。"""
        q_rand = scene.randomCollisionFreePositions()
        rand_pose = scene.forwardKinematics(q_rand, tip_frame, base_link)

        # 更新 gizmo 到随机末端位姿
        q_current = scene.getCurrentJointPositions()
        world_T_base_now = scene.forwardKinematics(q_current, base_link)
        world_T_target = world_T_base_now @ rand_pose
        controls.position = world_T_target[:3, 3]
        controls.wxyz = pin.Quaternion(world_T_target[:3, :3]).coeffs()[[3, 0, 1, 2]]

        rp = rand_pose[:3, 3]
        print(f"  随机目标 base 系: ({rp[0]:.2f}, {rp[1]:.2f}, {rp[2]:.2f}), "
              f"距基座 {np.linalg.norm(rp):.3f} m")

    random_button.on_click(random_target)

    print("\n" + "=" * 55)
    print("  交互式导航（关节空间 + IK）")
    print("=" * 55)
    print(" 操作方法：")
    print("  1. 找到彩色的 gizmo 手柄（十字箭头+圆环）")
    print("     拖箭头 = 平移，拖圆环 = 旋转")
    print("     ⚠ 必须点中彩色手柄，不是机械臂！")
    print("  2. 点 [Go to target] → IK 解算 + 平滑运动")
    print("  3. [Random target] → 随机生成一个可达目标")
    print("  4. [Reset to home] → 回初始位姿")
    print(" 超出工作空间时自动走到最近可达点")
    print("=" * 55 + "\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
