#!/usr/bin/env python3

"""
Example demonstrating Cartesian impedance control with the ImpedanceController.

The controller computes a joint torque command that makes the robot's
end-effector behave like a virtual spring-damper attached to a desired pose.
This is useful for safe physical interaction: the robot complies with external
forces instead of fighting them.

Run:
    python example_impedance_control.py
    python example_impedance_control.py --model franka
    python example_impedance_control.py --stiffness 500.0 --damping 30.0 --plot
"""

import sys
import tyro
import xacro

import numpy as np

from common import get_model_data
from robot_toolbox.core import Scene
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.control import ImpedanceControlOptions, ImpedanceController


def main(
    model: str = "ur5",
    stiffness: float = 200.0,
    damping: float = 20.0,
    force_feedforward: float = 0.0,
    plot: bool = False,
):
    """
    Run the Cartesian impedance control example.

    Parameters:
        model: The name of the model to use.
        stiffness: Translational stiffness of the virtual spring, in N/m.
        damping: Translational damping of the virtual damper, in N s/m.
        force_feedforward: Constant force [N] applied along the end-effector +z axis
            (e.g. to press against a surface). 0 disables feed-forward.
        plot: If true, plot the computed Cartesian force and joint torques over the
            simulated steps.
    """
    model_data = get_model_data().get(model)
    if model_data is None:
        print(f"Invalid model requested: {model}")
        sys.exit(1)

    urdf_xml = xacro.process_file(model_data.urdf_path).toxml()
    srdf_xml = xacro.process_file(model_data.srdf_path).toxml()
    package_paths = [get_package_share_dir()]

    scene = Scene(
        "test_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=model_data.yaml_config_path,
    )

    q = np.array(model_data.starting_joint_config)
    if len(q) != len(scene.getCurrentJointPositions()):
        q = scene.getCurrentJointPositions()
    # The model's velocity dimension (nv) can differ from nq for continuous or
    # mimic joints; recover it from the frame Jacobian's width.
    nv = scene.computeFrameJacobian(q, model_data.ee_names[0]).shape[1]
    v = np.zeros(nv)

    ee_frame = model_data.ee_names[0]
    start_pose = scene.forwardKinematics(q, ee_frame)

    # Configure the virtual spring-damper. The rotational stiffness/damping are
    # scaled down relative to the translational ones (typical for Cartesian
    # impedance control).
    options = ImpedanceControlOptions()
    options.translational_stiffness = np.eye(3) * stiffness
    options.rotational_stiffness = np.eye(3) * (stiffness / 10.0)
    options.translational_damping = np.eye(3) * damping
    options.rotational_damping = np.eye(3) * (damping / 10.0)
    if force_feedforward > 0.0:
        # Express the feed-forward force along the current end-effector z axis.
        z_axis = start_pose[:3, 2]
        options.desired_force[:3] = force_feedforward * z_axis

    controller = ImpedanceController(scene, ee_frame, options)

    print(f"Model: {model}")
    print(f"End-effector frame: {ee_frame}")
    print(f"Joint DOF (nv): {nv}")
    print(f"Stiffness: {stiffness:.0f} N/m | Damping: {damping:.0f} N s/m")
    print(f"Force feed-forward: {force_feedforward:.1f} N along end-effector +z")
    print()

    # A small simulated setpoint trajectory. We hold the start pose for a few
    # steps, then command a 5 cm step along +x, then a 0.05 rad rotation about
    # world z, and finally return to the start pose.
    poses = [start_pose] * 5
    step_pose = start_pose.copy()
    step_pose[0, 3] += 0.05
    poses += [step_pose] * 5
    rot_pose = step_pose.copy()
    z_rot = np.array(
        [
            [np.cos(0.05), -np.sin(0.05), 0.0],
            [np.sin(0.05), np.cos(0.05), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rot_pose[:3, :3] = z_rot @ step_pose[:3, :3]
    poses += [rot_pose] * 5
    poses += [start_pose] * 5

    force_history = []
    torque_history = []

    print(
        f"{'step':>4} | {'|err| (m, rad)':>16} | {'F_lin (N)':>20} | {'tau max (Nm)':>12}"
    )
    for i, desired_pose in enumerate(poses):
        tau = controller.computeTorques(q, v, desired_pose)
        force = controller.computeCartesianForce(q, v, desired_pose)
        error = controller.getCartesianError()

        force_history.append(force.copy())
        torque_history.append(tau.copy())

        if i % 2 == 0 or i == len(poses) - 1:
            err_norm = (
                f"{np.linalg.norm(error[:3]):.3f}, {np.linalg.norm(error[3:]):.3f}"
            )
            f_lin = ", ".join(f"{x:6.1f}" for x in force[:3])
            print(f"{i:4d} | {err_norm:>16} | [{f_lin}] | {np.max(np.abs(tau)):12.3f}")

    print()
    print("Diagnostics on the final step:")
    print(
        f"  End-effector pose (x, y, z): "
        f"{controller.getEndEffectorPose()[:3, 3].round(3)}"
    )
    print(f"  Jacobian shape: {controller.getJacobian().shape}")
    print(
        f"  Gravity compensation torques: {np.round(controller.getGravityTorques(), 2)}"
    )

    if plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            print(f"matplotlib not available, skipping plot: {e}")
            return

        force_history = np.array(force_history)
        torque_history = np.array(torque_history)

        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(force_history)
        axes[0].set_ylabel("Cartesian force (N)")
        axes[0].legend([f"f{i}" for i in range(3)])
        axes[0].grid(True)

        axes[1].plot(torque_history)
        axes[1].set_ylabel("Joint torque (Nm)")
        axes[1].legend([f"tau{i}" for i in range(torque_history.shape[1])])
        axes[1].set_xlabel("Simulated step")
        axes[1].grid(True)

        fig.suptitle(f"Cartesian impedance control ({model})")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    tyro.cli(main)
