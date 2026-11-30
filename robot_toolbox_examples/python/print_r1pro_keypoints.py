#!/usr/bin/env python3
"""Print key-point Cartesian coords (in torso_link4 frame) for the R1 Pro lawnmower path."""
import sys

import tyro
import xacro

import numpy as np
import pinocchio as pin

from common import ASSETS_DIR, get_home_configuration, get_model_data
from robot_toolbox.core import CartesianConfiguration, JointConfiguration, Scene
from robot_toolbox.dls_ik import DlsIk, DlsIkOptions
from robot_toolbox.example_models import get_package_share_dir

from example_cartesian_planning_r1pro import (
    MODEL,
    _PATH_PLANE_DIRS,
    _build_lawnmower_path,
    _densify_path,
    _find_corner_indices,
    _target_rotation,
)


def main(
    path_plane: str = "+y+z",
    path_size: float = 0.20,
    path_num_passes: int = 5,
    path_spacing: float = 0.005,
    path_frame: str = "torso_link4",
):
    u_dir, v_dir = _PATH_PLANE_DIRS[path_plane]

    md = get_model_data()[MODEL]
    group = md.default_joint_group
    tip_frame = md.ee_names[0]

    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    pkg = [
        get_package_share_dir(),
        urdf_dir,
        str(ASSETS_DIR),
        str(ASSETS_DIR / "r1pro_robot_description"),
    ]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    scene = Scene(
        "r1pro_print",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    info = scene.getJointGroupInfo(group)
    joint_names = list(info.joint_names)
    q_home_full = get_home_configuration(scene, md)
    scene.setJointPositions(q_home_full)
    q_home_arm = np.array([q_home_full[i] for i in info.q_indices])
    q_zero_arm = np.zeros(len(q_home_arm))

    # Home-pose tool position in torso frame (the path is built around this).
    start_torso = scene.forwardKinematics(q_home_full, tip_frame, path_frame)[:3, 3]
    print(f"\nHome tool position in {path_frame}: {np.round(start_torso, 4)}")

    waypoints = _build_lawnmower_path(
        scene, path_frame, tip_frame, q_home_full,
        path_size, path_num_passes, u_dir, v_dir, _target_rotation(),
    )
    poses = _densify_path(waypoints, path_spacing)

    ik_options = DlsIkOptions(
        group_name=group, max_iters=200,
        max_linear_error_norm=0.001, max_angular_error_norm=0.001,
        check_collisions=True,
    )
    ik = DlsIk(scene, ik_options)
    start = JointConfiguration(); start.positions = q_home_arm
    solution = JointConfiguration()
    qs = []
    for pose in poses:
        goal = CartesianConfiguration()
        goal.base_frame = path_frame
        goal.tip_frame = tip_frame
        goal.tform = pose
        if not ik.solveIk(goal, start, solution):
            sys.exit("IK failed")
        q_arm = np.array(solution.positions)
        qs.append(q_arm)
        start.positions = q_arm
        scene.setJointPositions(scene.toFullJointPositions(group, q_arm))

    qs = [q_zero_arm] + qs + [q_zero_arm]

    corner_rel = _find_corner_indices(poses)
    key_points = [(0, "zero"), (1, "pattern_start")]
    key_points += [(1 + c, f"corner_{k + 1}") for k, c in enumerate(corner_rel)]
    key_points += [(len(qs) - 2, "pattern_end"), (len(qs) - 1, "zero_end")]

    print(f"\n{'idx':>4} {'label':<14} {'tool_pos(torso_link4)':>28}  q[7]")
    for idx, label in key_points:
        q_k = np.asarray(qs[idx])
        p = scene.forwardKinematics(
            scene.toFullJointPositions(group, q_k), tip_frame, path_frame
        )[:3, 3]
        print(f"{idx:>4} {label:<14} {str(np.round(p, 4)):>28}  {np.round(q_k, 3)}")


if __name__ == "__main__":
    tyro.cli(main)
