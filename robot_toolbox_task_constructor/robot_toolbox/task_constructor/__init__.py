"""Task-constructor-style composition framework for robot_toolbox.

A lightweight, pure-Python re-imagining of the MoveIt Task Constructor
design, built on top of the robot_toolbox Cartesian planner and TOPP-RA
time parameterizer.

A complex task is declared by composing *stages*:

    from robot_toolbox.task_constructor import core, stages

    task = core.Task(model_data=md, name="pick_and_place")
    task.add(stages.CurrentState("current"))
    task.add(stages.MoveTo("approach", target=pose_approach))
    task.add(stages.MoveTo("grasp", target=pose_grasp))
    task.add(stages.Gripper("close_gripper", "close", wait=0.5))
    task.add(stages.MoveTo("retreat", target=pose_retreat))

    plan = task.plan()          # run the stage tree
    plan.export("task.npz")     # TOPP-RA, validate, save
    plan.plot()                 # joint trajectory plots
    plan.visualize()            # Viser playback

The framework takes care of the boilerplate that used to be re-written
for every task script: scene construction, per-stage geometric planning,
segment merging with continuity, time parameterization, joint-limit
validation, .npz export, plotting and Viser playback. Motion stages may
live in different joint groups (arm + gripper); segments are merged into
a common joint space so the exported trajectory commands every joint the
task moves.

The design mirrors MoveIt Task Constructor:

* :class:`core.Task` is a serial container of stages.
* :class:`core.Stage` instances produce :class:`core.StageSolution`s.
* :class:`core.SerialContainer`, :class:`core.FallbacksContainer` and
  :class:`core.AlternativesContainer` compose stages into a tree.
* Every stage consumes an :class:`core.InterfaceState` (the robot state
  at its start) and hands the resulting state on to the next stage.
"""

from . import core, stages, planners, trajectory, visualization

__all__ = ["core", "stages", "planners", "trajectory", "visualization"]
