#pragma once

#include <memory>
#include <string>

#include <Eigen/Dense>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

#include <robot_toolbox/core/scene.hpp>

namespace robot_toolbox {

/// @brief Options struct for a Cartesian impedance controller.
struct ImpedanceControlOptions {
  /// @brief Translational stiffness, in N/m.
  Eigen::Matrix3d translational_stiffness = Eigen::Matrix3d::Identity() * 200.0;

  /// @brief Rotational stiffness, in Nm/rad.
  Eigen::Matrix3d rotational_stiffness = Eigen::Matrix3d::Identity() * 20.0;

  /// @brief Translational damping, in N s/m.
  Eigen::Matrix3d translational_damping = Eigen::Matrix3d::Identity() * 20.0;

  /// @brief Rotational damping, in Nm s/rad.
  Eigen::Matrix3d rotational_damping = Eigen::Matrix3d::Identity() * 2.0;

  /// @brief Desired Cartesian wrench at the end-effector (force [N] and torque
  /// [Nm]), expressed in the world frame.
  Eigen::Matrix<double, 6, 1> desired_force = Eigen::Matrix<double, 6, 1>::Zero();

  /// @brief Whether to compensate for gravity in the joint torque command.
  bool gravity_compensation = true;

  /// @brief Whether to compensate for Coriolis and centrifugal effects.
  bool coriolis_compensation = true;

  /// @brief Whether to add a nullspace postural task (only meaningful for
  /// kinematically redundant robots).
  bool nullspace_postural_task = false;

  /// @brief Stiffness of the nullspace postural task, in Nm/rad.
  double nullspace_stiffness = 10.0;

  /// @brief Damping of the nullspace postural task, in Nm s/rad.
  double nullspace_damping = 1.0;

  /// @brief Desired joint configuration for the nullspace postural task.
  /// @details If empty, the model's neutral configuration is used.
  Eigen::VectorXd nullspace_configuration = Eigen::VectorXd();
};

/// @brief Cartesian impedance controller that maps a virtual spring-damper
/// attached to an end-effector frame into a joint torque command.
class ImpedanceController {
public:
  /// @brief Constructor.
  /// @param scene A shared pointer to the scene holding the robot model.
  /// @param end_effector_frame The name of the frame to control.
  /// @param options A struct containing the impedance control options.
  ImpedanceController(const std::shared_ptr<Scene>& scene, const std::string& end_effector_frame,
                      const ImpedanceControlOptions& options = ImpedanceControlOptions());

  /// @brief Computes the joint torque command (size model.nv) for Cartesian
  /// impedance control at the given state and desired end-effector motion.
  /// @param q The current joint positions (size model.nq).
  /// @param v The current joint velocities (size model.nv).
  /// @param desired_pose The desired end-effector pose, expressed in the world
  /// frame.
  /// @param desired_velocity The desired end-effector spatial velocity (world
  /// frame), with linear velocity first. Defaults to zero.
  /// @return The joint torque command vector.
  Eigen::VectorXd computeTorques(
      const Eigen::VectorXd& q, const Eigen::VectorXd& v, const Eigen::Matrix4d& desired_pose,
      const Eigen::Matrix<double, 6, 1>& desired_velocity = Eigen::Matrix<double, 6, 1>::Zero());

  /// @brief Computes the 6D Cartesian wrench produced by the virtual
  /// spring-damper before it is projected into joint space via the Jacobian
  /// transpose.
  /// @param q The current joint positions (size model.nq).
  /// @param v The current joint velocities (size model.nv).
  /// @param desired_pose The desired end-effector pose, expressed in the world
  /// frame.
  /// @param desired_velocity The desired end-effector spatial velocity (world
  /// frame). Defaults to zero.
  /// @return The Cartesian wrench vector (force and torque).
  Eigen::Matrix<double, 6, 1> computeCartesianForce(
      const Eigen::VectorXd& q, const Eigen::VectorXd& v, const Eigen::Matrix4d& desired_pose,
      const Eigen::Matrix<double, 6, 1>& desired_velocity = Eigen::Matrix<double, 6, 1>::Zero());

  /// @brief Gets the current control options.
  /// @return A const reference to the control options.
  const ImpedanceControlOptions& getOptions() const { return options_; }

  /// @brief Sets the control options.
  /// @param options The new control options.
  void setOptions(const ImpedanceControlOptions& options) { options_ = options; }

  /// @brief Gets the scene used by the controller.
  /// @return A shared pointer to the scene.
  const std::shared_ptr<Scene>& getScene() const { return scene_; }

  /// @brief Gets the name of the controlled end-effector frame.
  /// @return The end-effector frame name.
  const std::string& getEndEffectorFrame() const { return end_effector_frame_; }

  /// @brief Gets the most recently computed end-effector pose (world frame).
  /// @return The end-effector pose.
  const Eigen::Matrix4d& getEndEffectorPose() const { return end_effector_pose_; }

  /// @brief Gets the most recently computed world-frame end-effector Jacobian.
  /// @return The Jacobian matrix (6 x model.nv).
  const Eigen::MatrixXd& getJacobian() const { return jacobian_; }

  /// @brief Gets the most recently computed 6D Cartesian error
  /// (position error [m] and orientation error [rad], world frame).
  /// @return The Cartesian error vector.
  const Eigen::Matrix<double, 6, 1>& getCartesianError() const { return cartesian_error_; }

  /// @brief Gets the most recently computed end-effector spatial velocity
  /// (world frame).
  /// @return The Cartesian velocity vector.
  const Eigen::Matrix<double, 6, 1>& getCartesianVelocity() const { return cartesian_velocity_; }

  /// @brief Gets the most recently computed gravity compensation torques.
  /// @return The gravity torque vector.
  const Eigen::VectorXd& getGravityTorques() const { return gravity_torques_; }

private:
  /// @brief Updates the cached kinematics and dynamics terms for the given
  /// state.
  /// @param q The current joint positions (size model.nq).
  /// @param v The current joint velocities (size model.nv).
  void updateState(const Eigen::VectorXd& q, const Eigen::VectorXd& v);

  /// @brief A pointer to the scene.
  std::shared_ptr<Scene> scene_;

  /// @brief The name of the end-effector frame.
  std::string end_effector_frame_;

  /// @brief The struct containing the impedance control options.
  ImpedanceControlOptions options_;

  /// @brief The Pinocchio frame ID of the end-effector frame.
  pinocchio::FrameIndex frame_id_;

  /// @brief Pinocchio data for the controller's dynamics computations.
  pinocchio::Data data_;

  /// @brief The most recently computed end-effector pose (world frame).
  Eigen::Matrix4d end_effector_pose_;

  /// @brief The most recently computed world-frame end-effector Jacobian.
  Eigen::MatrixXd jacobian_;

  /// @brief The most recently computed Cartesian error vector.
  Eigen::Matrix<double, 6, 1> cartesian_error_;

  /// @brief The most recently computed end-effector spatial velocity.
  Eigen::Matrix<double, 6, 1> cartesian_velocity_;

  /// @brief The most recently computed gravity compensation torques.
  Eigen::VectorXd gravity_torques_;
};

}  // namespace robot_toolbox
