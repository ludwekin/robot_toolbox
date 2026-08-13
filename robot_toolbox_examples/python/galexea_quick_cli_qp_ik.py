#!/usr/bin/env python3
"""Quick IK solver: 给定 6D 目标位姿 [x, y, z, roll, pitch, yaw], 快速求解关节角.

坐标系说明:
  target-pose 定义在 obase 坐标系下（base_link + base-offset），目标点是 TCP 点（gripper + tcp-offset）。
  例如 --base-offset 0 0 -0.01 --tcp-offset 0.08 0 0 表示:
    参考系原点 = base_link 往下 1cm
    目标点 = gripper_link 往 x 偏移 8cm 的点（TCP）
  期望 TCP 移动到 target-pose 指定的 obase 系位姿。

示例:
  # 无偏移，gripper 直接去 [0.3, 0, 0.3]
  pixi run python quick_ik.py --target-pose 0.3 0 0.3 0 0.1 0

  # TCP 偏移 +8cm x, base 偏移 -1cm z，精度 1mm
  pixi run python quick_ik.py --target-pose 0.3 0 0.3 0 0.1 0 \\
      --tcp-offset 0.08 0 0 --base-offset 0 0 -0.01 --tolerance 0.001

  # 用 simple solver，极快但只有位姿收敛
  pixi run python quick_ik.py --target-pose 0.3 0 0.3 0 0.1 0 --solver simple

  # 可用模型: galexea_left, galexea_right, ur5, franka, kinova, so101, stretch, reachback
  pixi run python quick_ik.py --model ur5 --target-pose 0.3 0 0.3 0 0.1 0
"""

import concurrent.futures
import sys
import time

import numpy as np
import pinocchio as pin
import tyro
import xacro
from common import ASSETS_DIR, get_model_data
from robot_toolbox.core import CartesianConfiguration, JointConfiguration, Scene
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.optik import (
    FrameTask,
    FrameTaskOptions,
    Optik,
    OptikSettings,
    PositionLimit,
    VelocityLimit,
)
from robot_toolbox.dls_ik import DlsIk, DlsIkOptions


def _make_transform(xyz, rpy):
    """Create a 4x4 homogeneous transform from translation and RPY angles."""
    tform = np.eye(4)
    tform[:3, :3] = pin.rpy.rpyToMatrix(*rpy)
    tform[:3, 3] = xyz
    return tform


def main(
    target_pose: list[float],  # [x, y, z, roll, pitch, yaw]
    model: str = "galexea_left",
    solver: str = "optik",  # "optik", "simple", or "parallel"
    tcp_offset: list[float] | None = None,  # [x, y, z] tip frame 下 TCP 偏移 (m)
    base_offset: list[float] | None = None,  # [x, y, z] base_link 下基座偏移 (m)
    max_iters: int = 1000,
    tolerance: float = 5e-3,
    orientation_cost: float = 0.1,
    qp_eps_abs: float = 1e-6,
    qp_eps_rel: float = 0.0,
    qp_max_iter: int = 10000,
    qp_verbose: bool = False,
    qp_warm_start: bool = True,
    qp_primal_infeasibility: bool = True,
):
    model_data = get_model_data().get(model)
    if model_data is None:
        print(f"Unknown model: {model}. Options: {list(get_model_data().keys())}")
        sys.exit(1)

    if len(target_pose) != 6:
        print("target_pose must be 6 numbers: [x, y, z, roll, pitch, yaw]")
        sys.exit(1)

    package_paths = [get_package_share_dir(), str(model_data.urdf_path.parent)]
    if model in ("galexea_left", "galexea_right"):
        package_paths += [str(ASSETS_DIR), str(ASSETS_DIR / f"{model}_arm_description")]
    urdf_xml = xacro.process_file(model_data.urdf_path).toxml()
    srdf_xml = xacro.process_file(model_data.srdf_path).toxml()
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)

    scene = Scene(
        "quick_ik_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=model_data.yaml_config_path,
    )

    group = model_data.default_joint_group
    group_info = scene.getJointGroupInfo(group)
    q_indices = group_info.q_indices
    arm_joint_names = group_info.joint_names
    ee_name = model_data.ee_names[0]
    base_link = model_data.base_link

    target_pos = np.array(target_pose[:3])
    target_rot = pin.rpy.rpyToMatrix(*target_pose[3:])
    target_tform = np.eye(4)
    target_tform[:3, :3] = target_rot
    target_tform[:3, 3] = target_pos

    # Handle TCP / base frame offsets:
    #   T_desired = inv(T_base_obase) * T_base_tip * T_tip_tcp
    # => T_base_tip = T_base_obase * T_desired * inv(T_tip_tcp)
    T_tip_tcp = _make_transform(
        np.array(tcp_offset) if tcp_offset else np.zeros(3),
        [0, 0, 0],
    )
    T_base_obase = _make_transform(
        np.array(base_offset) if base_offset else np.zeros(3),
        [0, 0, 0],
    )
    target_tform_adjusted = T_base_obase @ target_tform @ np.linalg.inv(T_tip_tcp)

    target = CartesianConfiguration()
    target.base_frame = base_link
    target.tip_frame = ee_name
    target.tform = target_tform_adjusted

    q_home = np.array(model_data.starting_joint_config)

    if solver == "simple":
        result = _solve_simple(scene, target, group, q_indices, q_home, max_iters, tolerance,
                               arm_joint_names, ee_name, base_link, tcp_offset, base_offset, target_tform)
        _print_result(result)
    elif solver == "parallel":
        _solve_parallel(urdf_xml, srdf_xml, package_paths,
                        model_data.yaml_config_path, target, group, q_indices, q_home,
                        ee_name, base_link, arm_joint_names, max_iters, tolerance,
                        orientation_cost, model_pin.nv, tcp_offset, base_offset,
                        target_tform, target_tform_adjusted,
                        qp_eps_abs, qp_eps_rel, qp_max_iter, qp_verbose,
                        qp_warm_start, qp_primal_infeasibility)
    else:
        result = _solve_optik(scene, target, group, q_indices, q_home, ee_name, base_link,
                             arm_joint_names, max_iters, tolerance,
                             orientation_cost, model_pin.nv, tcp_offset, base_offset, target_tform,
                             target_tform_adjusted,
                             qp_eps_abs, qp_eps_rel, qp_max_iter, qp_verbose,
                             qp_warm_start, qp_primal_infeasibility)
        _print_result(result)


def _make_scene(name, urdf_xml, srdf_xml, package_paths, yaml_config_path):
    return Scene(name, urdf=urdf_xml, srdf=srdf_xml,
                 package_paths=package_paths, yaml_config_path=yaml_config_path)


def _solve_parallel(urdf_xml, srdf_xml, package_paths, yaml_config_path,
                    target, group, q_indices, q_home, ee_name, base_link,
                    arm_joint_names, max_iters, tolerance,
                    orientation_cost, nv, tcp_offset, base_offset,
                    target_tform, target_tform_adjusted,
                    qp_eps_abs, qp_eps_rel, qp_max_iter, qp_verbose,
                    qp_warm_start, qp_primal_infeasibility):
    scene_optik = _make_scene("par_optik", urdf_xml, srdf_xml, package_paths, yaml_config_path)
    scene_simple = _make_scene("par_simple", urdf_xml, srdf_xml, package_paths, yaml_config_path)

    def run_optik():
        return _solve_optik(scene_optik, target, group, q_indices, q_home, ee_name, base_link,
                           arm_joint_names, max_iters, tolerance,
                           orientation_cost, nv, tcp_offset, base_offset,
                           target_tform, target_tform_adjusted,
                           qp_eps_abs, qp_eps_rel, qp_max_iter, qp_verbose,
                           qp_warm_start, qp_primal_infeasibility)

    def run_simple():
        return _solve_simple(scene_simple, target, group, q_indices, q_home, max_iters, tolerance,
                             arm_joint_names, ee_name, base_link, tcp_offset, base_offset, target_tform)

    print("  Running optik and simple solvers in parallel...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(run_optik): "optik",
            executor.submit(run_simple): "simple",
        }
        results = {}
        for future in concurrent.futures.as_completed(futures):
            solver_name = futures[future]
            try:
                results[solver_name] = future.result()
            except Exception as e:
                print(f"  [{solver_name}] Error: {e}")

    print()
    for name in ["optik", "simple"]:
        result = results.get(name)
        if result is None:
            continue
        print(f"  === {name} ===")
        _print_result(result)
        print()


def _solve_simple(scene, target, group, q_indices, q_home, max_iters, tolerance,
                  arm_joint_names, ee_name, base_link, tcp_offset, base_offset, target_tform):
    options = DlsIkOptions(group_name=group, max_iters=max_iters,
                              max_linear_error_norm=tolerance,
                              max_angular_error_norm=tolerance,
                              check_collisions=False)
    ik = DlsIk(scene, options)

    start = JointConfiguration()
    if len(q_home) == len(q_indices):
        start.positions = q_home
    else:
        start.positions = q_home[q_indices]
    solution = JointConfiguration()

    t0 = time.time()
    success = ik.solveIk(target, start, solution)
    elapsed = time.time() - t0

    if success:
        q_arm = np.array(solution.positions).copy()
        q_full = scene.toFullJointPositions(group, q_arm)
        return {
            "solver": "simple",
            "elapsed_ms": elapsed * 1000,
            "iters": None,
            "q_full": q_full,
            "q_arm": q_arm,
            "arm_joint_names": arm_joint_names,
            "ee_name": ee_name,
            "base_link": base_link,
            "tcp_offset": tcp_offset,
            "base_offset": base_offset,
            "target_tform": target_tform,
            "scene": scene,
        }
    return {"solver": "simple", "elapsed_ms": elapsed * 1000, "success": False}


def _solve_optik(scene, target, group, q_indices, q_home, ee_name, base_link,
                arm_joint_names, max_iters, tolerance,
                orientation_cost, nv, tcp_offset, base_offset, target_tform,
                target_tform_adjusted,
                qp_eps_abs, qp_eps_rel, qp_max_iter, qp_verbose,
                qp_warm_start, qp_primal_infeasibility):
    dt = 1.0 / 200.0
    v_max = np.hstack([scene.getJointInfo(n).limits.max_velocity for n in arm_joint_names])

    qp_settings = OptikSettings()
    qp_settings.eps_abs = qp_eps_abs
    qp_settings.eps_rel = qp_eps_rel
    qp_settings.max_iter = qp_max_iter
    qp_settings.verbose = qp_verbose
    qp_settings.warm_start = qp_warm_start
    qp_settings.primal_infeasibility_solving = qp_primal_infeasibility
    optik = Optik(scene, group, qp_settings)
    num_vars = len(optik.v_indices)

    target.tform = target_tform_adjusted
    frame_task = FrameTask(
        optik, scene, target,
        FrameTaskOptions(position_cost=1.0, orientation_cost=orientation_cost,
                         task_gain=1.0, lm_damping=0.01, priority=1),
    )
    constraints = [PositionLimit(optik, gain=1.0), VelocityLimit(optik, dt, v_max)]
    delta_q = np.zeros(num_vars)
    delta_q_full = np.zeros(nv)

    scene.setJointPositions(q_home)
    converged = False
    err = float("inf")
    final_iters = 0
    t0 = time.time()
    for i in range(max_iters):
        q_current = scene.getCurrentJointPositions()
        frame_task.setTargetFrameTransform(target_tform_adjusted)

        try:
            optik.solveIk(scene, [frame_task], constraints, delta_q, regularization=1e-3)
        except RuntimeError:
            delta_q[:] = 0.0

        delta_q_full[:] = 0.0
        delta_q_full[optik.v_indices] = delta_q
        q_current = scene.integrate(q_current, delta_q_full)
        scene.setJointPositions(q_current)

        err = _compute_error(scene, q_current, ee_name, base_link, tcp_offset, base_offset, target_tform)
        if err < tolerance:
            converged = True
            final_iters = i + 1
            break

    elapsed = time.time() - t0
    q_full = scene.getCurrentJointPositions().copy()
    q_arm = q_full[q_indices].copy()
    return {
        "solver": "optik",
        "elapsed_s": elapsed,
        "iters": final_iters if converged else max_iters,
        "converged": converged,
        "err_mm": err * 1000,
        "q_full": q_full,
        "q_arm": q_arm,
        "arm_joint_names": arm_joint_names,
        "ee_name": ee_name,
        "base_link": base_link,
        "tcp_offset": tcp_offset,
        "base_offset": base_offset,
        "target_tform": target_tform,
        "scene": scene,
    }


def _print_result(result):
    if not result.get("success", True):
        print(f"  Failed after {result['elapsed_ms']:.1f} ms")
        return

    solver = result["solver"]
    if solver == "optik":
        if result["converged"]:
            print(f"  Converged in {result['iters']} iters ({result['elapsed_s']:.3f} s), err = {result['err_mm']:.2f} mm")
        else:
            print(f"  Not fully converged (err = {result['err_mm']:.2f} mm) after {result['elapsed_s']:.3f}s")
    else:
        print(f"  Time: {result['elapsed_ms']:.1f} ms")

    _report_error(result["scene"], result["q_full"], result["ee_name"], result["base_link"],
                  result["tcp_offset"], result["base_offset"], result["target_tform"])
    _print_joint_config(result["arm_joint_names"], result["q_arm"])


def _compute_error(scene, q_full, ee_name, base_link, tcp_offset, base_offset, target_tform):
    """Compute the TCP position error, accounting for offsets."""
    T_world_base = scene.forwardKinematics(q_full, base_link)
    T_world_ee = scene.forwardKinematics(q_full, ee_name)
    T_base_ee = np.linalg.inv(T_world_base) @ T_world_ee

    T_tip_tcp = _make_transform(np.array(tcp_offset) if tcp_offset else np.zeros(3), [0, 0, 0])
    T_base_obase = _make_transform(np.array(base_offset) if base_offset else np.zeros(3), [0, 0, 0])

    T_obase_tcp = np.linalg.inv(T_base_obase) @ T_base_ee @ T_tip_tcp
    return np.linalg.norm(T_obase_tcp[:3, 3] - target_tform[:3, 3])


def _report_error(scene, q_full, ee_name, base_link, tcp_offset, base_offset, target_tform):
    """Print actual TCP position and error."""
    T_world_base = scene.forwardKinematics(q_full, base_link)
    T_world_ee = scene.forwardKinematics(q_full, ee_name)
    T_base_ee = np.linalg.inv(T_world_base) @ T_world_ee

    T_tip_tcp = _make_transform(np.array(tcp_offset) if tcp_offset else np.zeros(3), [0, 0, 0])
    T_base_obase = _make_transform(np.array(base_offset) if base_offset else np.zeros(3), [0, 0, 0])

    T_obase_tcp = np.linalg.inv(T_base_obase) @ T_base_ee @ T_tip_tcp
    err = np.linalg.norm(T_obase_tcp[:3, 3] - target_tform[:3, 3])

    fmt = {'float_kind': lambda x: f'{x:.4f}'}
    print(f"  Target pose  (obase): {np.array2string(np.round(target_tform[:3, 3], 4), formatter=fmt, separator=', ')}")
    print(f"  Actual TCP   (obase): {np.array2string(np.round(T_obase_tcp[:3, 3], 4), formatter=fmt, separator=', ')}")
    print(f"  TCP pos error: {err * 1000:.2f} mm")

    if tcp_offset or base_offset:
        print(f"  EE frame pos (obase): {np.array2string(np.round(T_base_ee[:3, 3], 4), formatter=fmt, separator=', ')}")


def _print_joint_config(joint_names, q_arm):
    print(f"  Joint config ({len(joint_names)} joints):")
    for name, value in zip(joint_names, q_arm):
        print(f"    {name}: {value:.6f}")
    print(f"  Raw: {np.round(q_arm, 6).tolist()}")


if __name__ == "__main__":
    tyro.cli(main)
