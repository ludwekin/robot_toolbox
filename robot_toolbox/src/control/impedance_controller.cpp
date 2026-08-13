#include <robot_toolbox/control/impedance_controller.hpp>

#include <stdexcept>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/spatial/explog.hpp>

namespace robot_toolbox {

namespace {

/// @brief Computes the world-frame orientation error between a desired and an
/// actual rotation.
/// @details The error is log3(R_d^T R) expressed in the desired frame, then
/// rotated into the world frame by the desired rotation.
/// @param desired_rotation The desired rotation matrix.
/// @param actual_rotation The actual rotation matrix.
/// @return The world-frame orientation error vector (radians).
Eigen::Vector3d orientationError(const Eigen::Matrix3d& desired_rotation,
                                 const Eigen::Matrix3d& actual_rotation) {
  const Eigen::Matrix3d relative_rotation = desired_rotation.transpose() * actual_rotation;
  return desired_rotation * pinocchio::log3(relative_rotation);
}

}  // namespace

ImpedanceController::ImpedanceController(const std::shared_ptr<Scene>& scene,
                                         const std::string& end_effector_frame,
                                         const ImpedanceControlOptions& options)
    : scene_{scene}, end_effector_frame_{end_effector_frame}, options_{options} {
  if (!scene_) {
    throw std::invalid_argument("ImpedanceController requires a valid scene.");
  }

  const auto maybe_frame_id = scene_->getFrameId(end_effector_frame);
  if (!maybe_frame_id) {
    throw std::runtime_error("Could not find end-effector frame '" + end_effector_frame +
                             "': " + maybe_frame_id.error());
  }
  frame_id_ = maybe_frame_id.value();

  const auto& model = scene_->getModel();
  data_ = pinocchio::Data(model);
  jacobian_ = Eigen::MatrixXd::Zero(6, model.nv);
  end_effector_pose_ = Eigen::Matrix4d::Identity();
  cartesian_error_ = Eigen::Matrix<double, 6, 1>::Zero();
  cartesian_velocity_ = Eigen::Matrix<double, 6, 1>::Zero();
  gravity_torques_ = Eigen::VectorXd::Zero(model.nv);
}

void ImpedanceController::updateState(const Eigen::VectorXd& q, const Eigen::VectorXd& v) {
  const auto& model = scene_->getModel();

  pinocchio::forwardKinematics(model, data_, q);
  pinocchio::framesForwardKinematics(model, data_, q);
  end_effector_pose_ = data_.oMf[frame_id_].toHomogeneousMatrix();

  jacobian_.setZero();
  pinocchio::computeFrameJacobian(model, data_, q, frame_id_, pinocchio::ReferenceFrame::WORLD,
                                  jacobian_);
  cartesian_velocity_ = jacobian_ * v;

  if (options_.gravity_compensation) {
    gravity_torques_ = pinocchio::computeGeneralizedGravity(model, data_, q);
  } else {
    gravity_torques_.setZero();
  }
}

Eigen::Matrix<double, 6, 1>
ImpedanceController::computeCartesianForce(const Eigen::VectorXd& q, const Eigen::VectorXd& v,
                                           const Eigen::Matrix4d& desired_pose,
                                           const Eigen::Matrix<double, 6, 1>& desired_velocity) {
  updateState(q, v);

  const Eigen::Matrix3d desired_rotation = desired_pose.block<3, 3>(0, 0);
  const Eigen::Vector3d desired_position = desired_pose.block<3, 1>(0, 3);
  const Eigen::Matrix3d actual_rotation = end_effector_pose_.block<3, 3>(0, 0);
  const Eigen::Vector3d actual_position = end_effector_pose_.block<3, 1>(0, 3);

  cartesian_error_.head<3>() = desired_position - actual_position;
  cartesian_error_.tail<3>() = orientationError(desired_rotation, actual_rotation);

  const Eigen::Vector3d velocity_error = desired_velocity.head<3>() - cartesian_velocity_.head<3>();
  const Eigen::Vector3d angular_velocity_error =
      desired_velocity.tail<3>() - cartesian_velocity_.tail<3>();

  Eigen::Matrix<double, 6, 1> force = Eigen::Matrix<double, 6, 1>::Zero();
  force.head<3>() = options_.translational_stiffness * cartesian_error_.head<3>() +
                    options_.translational_damping * velocity_error +
                    options_.desired_force.head<3>();
  force.tail<3>() = options_.rotational_stiffness * cartesian_error_.tail<3>() +
                    options_.rotational_damping * angular_velocity_error +
                    options_.desired_force.tail<3>();
  return force;
}

Eigen::VectorXd
ImpedanceController::computeTorques(const Eigen::VectorXd& q, const Eigen::VectorXd& v,
                                    const Eigen::Matrix4d& desired_pose,
                                    const Eigen::Matrix<double, 6, 1>& desired_velocity) {
  const auto& model = scene_->getModel();

  const Eigen::Matrix<double, 6, 1> cartesian_force =
      computeCartesianForce(q, v, desired_pose, desired_velocity);

  Eigen::VectorXd torque = jacobian_.transpose() * cartesian_force;

  if (options_.gravity_compensation) {
    torque += gravity_torques_;
  }

  if (options_.coriolis_compensation) {
    pinocchio::computeCoriolisMatrix(model, data_, q, v);
    torque += data_.C * v;
  }

  if (options_.nullspace_postural_task) {
    Eigen::MatrixXd jjt(6, 6);
    jjt.noalias() = jacobian_ * jacobian_.transpose();
    jjt.diagonal().array() += 1e-8;
    const Eigen::MatrixXd damped_pseudoinverse =
        jacobian_.transpose() * jjt.ldlt().solve(Eigen::MatrixXd::Identity(6, 6));
    const Eigen::MatrixXd nullspace =
        Eigen::MatrixXd::Identity(model.nv, model.nv) - damped_pseudoinverse * jacobian_;

    Eigen::VectorXd desired_configuration = options_.nullspace_configuration;
    if (desired_configuration.size() == 0) {
      desired_configuration = pinocchio::neutral(model);
    }
    const Eigen::VectorXd configuration_error =
        pinocchio::difference(model, q, desired_configuration);
    torque += nullspace *
              (options_.nullspace_stiffness * configuration_error - options_.nullspace_damping * v);
  }

  return torque;
}

}  // namespace robot_toolbox
