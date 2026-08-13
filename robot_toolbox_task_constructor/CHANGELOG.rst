Changelog
=========

0.5.1 (2026-08-06)
------------------

* Initial release. Task-constructor composition framework extracted from the
  examples into a proper installable satellite package exposing the
  ``robot_toolbox.task_constructor`` namespace.
* Stages: ``CurrentState``, ``MoveTo``, ``MoveThroughPoses``, ``MoveToJoint``,
  ``MoveRelative``, ``Gripper``, ``Hold``, ``ModifyPlanningScene``.
* Multi-joint-group merging so arm + gripper segments are exported together.
