#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include <robot_toolbox/control/impedance_controller.hpp>

#include <robot_toolbox_bindings/impedance_controller.hpp>

namespace robot_toolbox {

using namespace nanobind::literals;

void init_impedance_controller(nanobind::module_& m) {

  nanobind::class_<ImpedanceControlOptions>(m, "ImpedanceControlOptions",
                                            "Options struct for a Cartesian impedance controller.")
      .def(nanobind::init<>(), "Constructor with default impedance parameters.")
      .def_rw("translational_stiffness", &ImpedanceControlOptions::translational_stiffness,
              "Translational stiffness, in N/m.")
      .def_rw("rotational_stiffness", &ImpedanceControlOptions::rotational_stiffness,
              "Rotational stiffness, in Nm/rad.")
      .def_rw("translational_damping", &ImpedanceControlOptions::translational_damping,
              "Translational damping, in N s/m.")
      .def_rw("rotational_damping", &ImpedanceControlOptions::rotational_damping,
              "Rotational damping, in Nm s/rad.")
      .def_rw("desired_force", &ImpedanceControlOptions::desired_force,
              "Desired Cartesian wrench at the end-effector (force [N] and torque [Nm]), expressed "
              "in the world frame.")
      .def_rw("gravity_compensation", &ImpedanceControlOptions::gravity_compensation,
              "Whether to compensate for gravity in the joint torque command.")
      .def_rw("coriolis_compensation", &ImpedanceControlOptions::coriolis_compensation,
              "Whether to compensate for Coriolis and centrifugal effects.")
      .def_rw("nullspace_postural_task", &ImpedanceControlOptions::nullspace_postural_task,
              "Whether to add a nullspace postural task (only meaningful for kinematically "
              "redundant robots).")
      .def_rw("nullspace_stiffness", &ImpedanceControlOptions::nullspace_stiffness,
              "Stiffness of the nullspace postural task, in Nm/rad.")
      .def_rw("nullspace_damping", &ImpedanceControlOptions::nullspace_damping,
              "Damping of the nullspace postural task, in Nm s/rad.")
      .def_rw("nullspace_configuration", &ImpedanceControlOptions::nullspace_configuration,
              "Desired joint configuration for the nullspace postural task. If empty, the model's "
              "neutral configuration is used.");

  nanobind::class_<ImpedanceController>(
      m, "ImpedanceController",
      "Cartesian impedance controller that maps a virtual spring-damper attached to an "
      "end-effector frame into a joint torque command.")
      .def(nanobind::init<const std::shared_ptr<Scene>&, const std::string&,
                          const ImpedanceControlOptions&>(),
           "scene"_a, "end_effector_frame"_a, "options"_a = ImpedanceControlOptions{},
           "Constructor for Cartesian impedance control of a named end-effector frame.")
      .def("computeTorques", &ImpedanceController::computeTorques,
           "Computes the joint torque command (size model.nv) for Cartesian impedance control at "
           "the given state and desired end-effector motion.",
           "q"_a, "v"_a, "desired_pose"_a,
           "desired_velocity"_a = Eigen::Matrix<double, 6, 1>::Zero())
      .def("computeCartesianForce", &ImpedanceController::computeCartesianForce,
           "Computes the 6D Cartesian wrench produced by the virtual spring-damper before it is "
           "projected into joint space via the Jacobian transpose.",
           "q"_a, "v"_a, "desired_pose"_a,
           "desired_velocity"_a = Eigen::Matrix<double, 6, 1>::Zero())
      .def("getOptions", &ImpedanceController::getOptions, "Gets the current control options.")
      .def("setOptions", &ImpedanceController::setOptions, "Sets the control options.", "options"_a)
      .def("getScene", &ImpedanceController::getScene, "Gets the scene used by the controller.")
      .def("getEndEffectorFrame", &ImpedanceController::getEndEffectorFrame,
           "Gets the name of the controlled end-effector frame.")
      .def("getEndEffectorPose", &ImpedanceController::getEndEffectorPose,
           "Gets the most recently computed end-effector pose (world frame).")
      .def("getJacobian", &ImpedanceController::getJacobian,
           "Gets the most recently computed world-frame end-effector Jacobian (6 x model.nv).")
      .def("getCartesianError", &ImpedanceController::getCartesianError,
           "Gets the most recently computed 6D Cartesian error (position error [m] and "
           "orientation error [rad], world frame).")
      .def("getCartesianVelocity", &ImpedanceController::getCartesianVelocity,
           "Gets the most recently computed end-effector spatial velocity (world frame).")
      .def("getGravityTorques", &ImpedanceController::getGravityTorques,
           "Gets the most recently computed gravity compensation torques.");
}

}  // namespace robot_toolbox
