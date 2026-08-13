from typing import Annotated

import numpy
from numpy.typing import NDArray


class ImpedanceControlOptions:
    """Options struct for a Cartesian impedance controller."""

    def __init__(self) -> None:
        """Constructor with default impedance parameters."""

    @property
    def translational_stiffness(self) -> Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')]:
        """Translational stiffness, in N/m."""

    @translational_stiffness.setter
    def translational_stiffness(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')], /) -> None: ...

    @property
    def rotational_stiffness(self) -> Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')]:
        """Rotational stiffness, in Nm/rad."""

    @rotational_stiffness.setter
    def rotational_stiffness(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')], /) -> None: ...

    @property
    def translational_damping(self) -> Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')]:
        """Translational damping, in N s/m."""

    @translational_damping.setter
    def translational_damping(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')], /) -> None: ...

    @property
    def rotational_damping(self) -> Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')]:
        """Rotational damping, in Nm s/rad."""

    @rotational_damping.setter
    def rotational_damping(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(3, 3), order='F')], /) -> None: ...

    @property
    def desired_force(self) -> Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')]:
        """
        Desired Cartesian wrench at the end-effector (force [N] and torque [Nm]), expressed in the world frame.
        """

    @desired_force.setter
    def desired_force(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')], /) -> None: ...

    @property
    def gravity_compensation(self) -> bool:
        """Whether to compensate for gravity in the joint torque command."""

    @gravity_compensation.setter
    def gravity_compensation(self, arg: bool, /) -> None: ...

    @property
    def coriolis_compensation(self) -> bool:
        """Whether to compensate for Coriolis and centrifugal effects."""

    @coriolis_compensation.setter
    def coriolis_compensation(self, arg: bool, /) -> None: ...

    @property
    def nullspace_postural_task(self) -> bool:
        """
        Whether to add a nullspace postural task (only meaningful for kinematically redundant robots).
        """

    @nullspace_postural_task.setter
    def nullspace_postural_task(self, arg: bool, /) -> None: ...

    @property
    def nullspace_stiffness(self) -> float:
        """Stiffness of the nullspace postural task, in Nm/rad."""

    @nullspace_stiffness.setter
    def nullspace_stiffness(self, arg: float, /) -> None: ...

    @property
    def nullspace_damping(self) -> float:
        """Damping of the nullspace postural task, in Nm s/rad."""

    @nullspace_damping.setter
    def nullspace_damping(self, arg: float, /) -> None: ...

    @property
    def nullspace_configuration(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')]:
        """
        Desired joint configuration for the nullspace postural task. If empty, the model's neutral configuration is used.
        """

    @nullspace_configuration.setter
    def nullspace_configuration(self, arg: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], /) -> None: ...

class ImpedanceController:
    """
    Cartesian impedance controller that maps a virtual spring-damper attached to an end-effector frame into a joint torque command.
    """

    def __init__(self, scene: "robot_toolbox::Scene", end_effector_frame: str, options: ImpedanceControlOptions = ...) -> None:
        """
        Constructor for Cartesian impedance control of a named end-effector frame.
        """

    def computeTorques(self, q: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], v: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], desired_pose: Annotated[NDArray[numpy.float64], dict(shape=(4, 4), order='F')], desired_velocity: Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')] = ...) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')]:
        """
        Computes the joint torque command (size model.nv) for Cartesian impedance control at the given state and desired end-effector motion.
        """

    def computeCartesianForce(self, q: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], v: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')], desired_pose: Annotated[NDArray[numpy.float64], dict(shape=(4, 4), order='F')], desired_velocity: Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')] = ...) -> Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')]:
        """
        Computes the 6D Cartesian wrench produced by the virtual spring-damper before it is projected into joint space via the Jacobian transpose.
        """

    def getOptions(self) -> ImpedanceControlOptions:
        """Gets the current control options."""

    def setOptions(self, options: ImpedanceControlOptions) -> None:
        """Sets the control options."""

    def getScene(self) -> "robot_toolbox::Scene":
        """Gets the scene used by the controller."""

    def getEndEffectorFrame(self) -> str:
        """Gets the name of the controlled end-effector frame."""

    def getEndEffectorPose(self) -> Annotated[NDArray[numpy.float64], dict(shape=(4, 4), order='F')]:
        """Gets the most recently computed end-effector pose (world frame)."""

    def getJacobian(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='F')]:
        """
        Gets the most recently computed world-frame end-effector Jacobian (6 x model.nv).
        """

    def getCartesianError(self) -> Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')]:
        """
        Gets the most recently computed 6D Cartesian error (position error [m] and orientation error [rad], world frame).
        """

    def getCartesianVelocity(self) -> Annotated[NDArray[numpy.float64], dict(shape=(6), order='C')]:
        """
        Gets the most recently computed end-effector spatial velocity (world frame).
        """

    def getGravityTorques(self) -> Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C')]:
        """Gets the most recently computed gravity compensation torques."""
