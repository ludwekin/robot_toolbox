# Robot_Toolbox

Modern robot motion planning library based on [Pinocchio](https://github.com/stack-of-tasks/pinocchio).

Refer to the [full documentation](https://robot-toolbox.readthedocs.io) for more information.

> [!WARNING]
> This is an experimental repository!
> Until version 1.0 is released, expect some breaking changes.

---

## Packages list

The main folders found in this repo are as follows.

- `docs` : The documentation source.
- `robot_toolbox` : The core C++ library.
- `robot_toolbox_simple_ik` : A simple inverse kinematics (IK) solver.
- `robot_toolbox_oink` : A task-based Optimal Inverse Kinematics (OInK) solver.
- `robot_toolbox_rrt` : A Rapidly-exploring Random Tree (RRT) based motion planner.
- `robot_toolbox_toppra` : A wrapper around the TOPP-RA algorithm for trajectory timing.
- `robot_toolbox_cartesian_planning` : A Cartesian planner for following task-space paths.
- `robot_toolbox_example_models` : Contains robot models used for testing and examples.
- `robot_toolbox_examples` : Basic examples with real robot models.
- `packaging` : Files to help package wheels for release on PyPi.

---

<img src="docs/source/media/kinova_ik.gif" alt="Interactive inverse kinematics (IK) with Kinova Gen3 arm." width="600">

<img src="docs/source/media/dual_franka_rrt.gif" alt="Rapidly-exploring random tree (RRT) with dual Franka FR3 arms." width="600">

<img src="docs/source/media/cartesian_planning_ur5.gif" alt="Cartesian path planning with a UR5 arm." width="600">
