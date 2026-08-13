# robot_toolbox_task_constructor

MoveIt Task Constructor-style task composition framework for
[Robot_Toolbox](https://github.com/ludwekin/robot_toolbox).

A lightweight, pure-Python re-imagining of the MoveIt Task Constructor
design, built on top of the robot_toolbox Cartesian planner and TOPP-RA
time parameterizer. A complex task is declared by composing *stages*:

```python
from robot_toolbox.task_constructor import core, stages

task = core.Task(model_data=md, name="pick_and_place")
task.add(stages.CurrentState("current"))
task.add(stages.MoveTo("approach", target=pose_approach))
task.add(stages.MoveTo("grasp", target=pose_grasp))
task.add(stages.Gripper("close_gripper", "close", wait=0.5))
task.add(stages.MoveTo("retreat", target=pose_retreat))

plan = task.plan()       # run the stage tree
plan.export("task.npz")  # merge, validate, save
plan.plot()              # joint trajectory plots
plan.visualize()         # Viser playback
```

The framework handles the boilerplate that used to be re-written for every
task script: scene construction, per-stage geometric planning, segment
merging with continuity, time parameterization, joint-limit validation,
`.npz` export, plotting and Viser playback.

## Design

The design mirrors MoveIt Task Constructor:

* `core.Task` is a serial container of stages.
* `core.Stage` instances produce `core.StageSolution`s.
* `core.SerialContainer`, `core.FallbacksContainer` and
  `core.AlternativesContainer` compose stages into a tree.
* Every stage consumes a `core.InterfaceState` (the robot state at its
  start) and hands the resulting state on to the next stage.
* Motion stages may live in different joint groups (arm + gripper);
  segments are merged into a common joint space so the exported trajectory
  commands every joint the task moves.

## Stages

| Stage                  | Purpose                                        |
|------------------------|------------------------------------------------|
| `CurrentState`         | Task starting state                            |
| `MoveTo`               | Cartesian move to a target pose                |
| `MoveThroughPoses`     | Cartesian move through waypoint poses          |
| `MoveToJoint`          | Joint-space interpolation to a configuration   |
| `MoveRelative`         | Cartesian offset of the tip frame              |
| `Gripper`              | Open / close (or custom) gripper command       |
| `Hold`                 | Zero-velocity hold after the previous stage    |
| `ModifyPlanningScene`  | Add / remove / relocate scene geometry         |

## Installation

This package is built in-tree and installed into the pixi environment
(never from PyPI):

```bash
pixi run install_task_constructor
```

It depends on `robot_toolbox` (core, cartesian planning, TOPP-RA) already
being installed in the environment, so it must be installed with
`pip install --no-deps`.

## License

MIT
