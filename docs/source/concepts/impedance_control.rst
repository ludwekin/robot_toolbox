Impedance Control
=================

Impedance control is a technique for making a robot behave like a virtual
spring-damper system attached to its end-effector. Instead of stiffly tracking a
position setpoint, the controller produces a joint torque command that shapes
the *dynamic relationship* between the end-effector's motion and the forces
applied to it. This makes the robot compliant to external forces, which is
essential for safe physical interaction such as contact tasks, assembly, and
human-robot collaboration.

The Robot_Toolbox :class:`robot_toolbox.control.ImpedanceController` implements
Cartesian impedance control: a 6-DoF virtual spring-damper (translational and
rotational) connects the current end-effector pose to a desired pose. The
resulting Cartesian wrench is projected into joint space through the Jacobian
transpose, and gravity and Coriolis terms are added to make the robot behave as
if it were massless and weightless in free space.

Control law
-----------

Given the current end-effector pose ``x``, the desired pose ``x_d``, the current
spatial velocity ``x_dot`` (from the Jacobian and joint velocities), and a
desired velocity ``x_dot_d``, the controller computes:

.. math::

    \mathbf{e}_p &= \mathbf{p}_d - \mathbf{p} \\
    \mathbf{e}_o &= \mathbf{R}_d \, \log_3\left(\mathbf{R}_d^\top \mathbf{R}\right) \\
    \mathbf{F} &= \mathbf{K}_p \mathbf{e}_p + \mathbf{K}_o \mathbf{e}_o
                 + \mathbf{D}_p (\dot{\mathbf{p}}_d - \dot{\mathbf{p}})
                 + \mathbf{D}_o (\boldsymbol{\omega}_d - \boldsymbol{\omega})
                 + \mathbf{F}_{ff} \\
    \boldsymbol{\tau} &= \mathbf{J}^\top \mathbf{F} + \mathbf{g}(q) + \mathbf{C}(q, \dot{q}) \dot{q}

where:

- :math:`\mathbf{e}_p` is the world-frame position error in meters.
- :math:`\mathbf{e}_o` is the world-frame orientation error in radians, computed
  with the logarithmic map on :math:`SO(3)` so it is well-defined for large
  rotations.
- :math:`\mathbf{K}_p`, :math:`\mathbf{K}_o` are the translational and
  rotational stiffness matrices.
- :math:`\mathbf{D}_p`, :math:`\mathbf{D}_o` are the translational and
  rotational damping matrices.
- :math:`\mathbf{F}_{ff}` is an optional feed-forward wrench (for example, to
  press with a specified force against a surface).
- :math:`\mathbf{J}` is the world-frame end-effector Jacobian.
- :math:`\mathbf{g}(q)` and :math:`\mathbf{C}(q, \dot{q}) \dot{q}` are the
  gravity and Coriolis/centrifugal compensation terms (both optional).

An optional nullspace postural task can also be enabled for kinematically
redundant robots. It projects a weak joint-space spring toward a preferred
configuration into the nullspace of the task Jacobian, letting the robot
maintain a comfortable posture without interfering with the end-effector
behavior.

Usage
-----

.. code-block:: python

    import numpy as np
    from robot_toolbox.control import ImpedanceControlOptions, ImpedanceController

    options = ImpedanceControlOptions()
    options.translational_stiffness = np.eye(3) * 300.0   # N/m
    options.rotational_stiffness = np.eye(3) * 30.0       # Nm/rad
    options.translational_damping = np.eye(3) * 30.0      # N s/m
    options.rotational_damping = np.eye(3) * 3.0          # Nm s/rad

    controller = ImpedanceController(scene, "tool0", options)

    # At every control cycle:
    tau = controller.computeTorques(q, v, desired_pose, desired_velocity)

The computed joint torques are intended for torque-controlled robots. A complete,
runnable example is available in
``robot_toolbox_examples/python/example_impedance_control.py``.

Tuning
------

The stiffness determines how "stiffly" the robot resists deviations from the
desired pose, while the damping dissipates energy. A common rule of thumb is to
choose a critically damped response: for a translational axis with effective
mass :math:`m`, set :math:`D_p = 2 \sqrt{K_p m}`. For torque-controlled arms,
rotational stiffness is usually set one order of magnitude below the
translational stiffness. Increasing stiffness improves tracking accuracy but
reduces compliance and can amplify noise and oscillations.
