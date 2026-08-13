#include <cmath>
#include <memory>
#include <numbers>

#include <gtest/gtest.h>

#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/spatial/explog.hpp>

#include <robot_toolbox/control/impedance_controller.hpp>
#include <robot_toolbox_example_models/resources.hpp>

namespace robot_toolbox {

namespace {

using Vector6 = Eigen::Matrix<double, 6, 1>;

constexpr double kTolerance = 1e-6;

/// @brief Fixture with a UR5 scene and a controller for the tool0 frame.
class ImpedanceControllerTest : public ::testing::Test {
protected:
  void SetUp() override {
    const auto model_prefix = example_models::get_package_models_dir();
    scene = std::make_shared<Scene>(
        "test_scene", model_prefix / "ur_robot_model" / "ur5_gripper.urdf",
        model_prefix / "ur_robot_model" / "ur5_gripper.srdf",
        std::vector<std::filesystem::path>{example_models::get_package_share_dir()},
        model_prefix / "ur_robot_model" / "ur5_config.yaml");
    controller = std::make_unique<ImpedanceController>(scene, "tool0", options);
  }

  /// @brief A nominal reachable joint configuration for the UR5.
  Eigen::VectorXd homeConfiguration() const {
    Eigen::VectorXd q(6);
    q << 0.0, -std::numbers::pi / 2.0, std::numbers::pi / 2.0, -std::numbers::pi / 2.0,
        -std::numbers::pi / 2.0, 0.0;
    return q;
  }

  /// @brief The world-frame pose of the tool0 frame at a configuration.
  Eigen::Matrix4d tool0Pose(const Eigen::VectorXd& q) const {
    return scene->forwardKinematics(q, "tool0");
  }

  std::shared_ptr<Scene> scene;
  ImpedanceControlOptions options;
  std::unique_ptr<ImpedanceController> controller;
};

}  // namespace

TEST_F(ImpedanceControllerTest, InvalidSceneThrows) {
  EXPECT_THROW(ImpedanceController(nullptr, "tool0"), std::invalid_argument);
}

TEST_F(ImpedanceControllerTest, InvalidFrameThrows) {
  EXPECT_THROW(ImpedanceController(scene, "does_not_exist"), std::runtime_error);
}

TEST_F(ImpedanceControllerTest, ZeroErrorPoseProducesGravityTorques) {
  const Eigen::VectorXd q = homeConfiguration();
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(6);
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  // With the desired pose matching the current pose and zero velocity, the
  // Cartesian error vanishes and only gravity compensation remains.
  const Eigen::VectorXd torque = controller->computeTorques(q, v, current_pose);

  pinocchio::Data data(scene->getModel());
  const Eigen::VectorXd gravity = pinocchio::computeGeneralizedGravity(scene->getModel(), data, q);
  EXPECT_TRUE(torque.isApprox(gravity, kTolerance));
  EXPECT_TRUE(controller->getGravityTorques().isApprox(gravity, kTolerance));
  EXPECT_NEAR(controller->getCartesianError().norm(), 0.0, kTolerance);
}

TEST_F(ImpedanceControllerTest, PositionErrorProducesStiffnessForce) {
  const Eigen::VectorXd q = homeConfiguration();
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(6);
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  // Perturb the desired pose 10 cm along +x in the world frame.
  Eigen::Matrix4d desired_pose = current_pose;
  desired_pose(0, 3) += 0.1;

  const Vector6 force = controller->computeCartesianForce(q, v, desired_pose);

  const Eigen::Vector3d linear_force = force.head<3>();
  const Eigen::Vector3d expected_force =
      options.translational_stiffness * Eigen::Vector3d(0.1, 0.0, 0.0);
  EXPECT_TRUE(linear_force.isApprox(expected_force, kTolerance));
  EXPECT_NEAR(force.tail<3>().norm(), 0.0, kTolerance);
}

TEST_F(ImpedanceControllerTest, OrientationErrorProducesStiffnessMoment) {
  const Eigen::VectorXd q = homeConfiguration();
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(6);
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  // Add a 0.1 rad rotation about the world z axis to the desired pose.
  const Eigen::Matrix3d current_rotation = current_pose.block<3, 3>(0, 0);
  Eigen::Matrix4d desired_pose = current_pose;
  desired_pose.block<3, 3>(0, 0) =
      current_rotation * Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()).toRotationMatrix();

  const Vector6 force = controller->computeCartesianForce(q, v, desired_pose);

  // The world-frame orientation error is R_d * log3(R_d^T R_actual).
  const Eigen::Matrix3d desired_rotation = desired_pose.block<3, 3>(0, 0);
  const Eigen::Vector3d expected_error =
      desired_rotation * pinocchio::log3(desired_rotation.transpose() * current_rotation);
  const Eigen::Vector3d moment = force.tail<3>();
  const Eigen::Vector3d expected_moment = options.rotational_stiffness * expected_error;
  EXPECT_TRUE(moment.isApprox(expected_moment, kTolerance));
}

TEST_F(ImpedanceControllerTest, DesiredVelocityProducesDampingForce) {
  const Eigen::VectorXd q = homeConfiguration();
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(6);
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  // With a matching pose and a desired linear velocity along +x, only the
  // translational damping contributes to the force.
  Vector6 desired_velocity = Vector6::Zero();
  desired_velocity << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0;

  const Vector6 force = controller->computeCartesianForce(q, v, current_pose, desired_velocity);

  const Eigen::Vector3d linear_force = force.head<3>();
  const Eigen::Vector3d expected_force =
      options.translational_damping * Eigen::Vector3d(1.0, 0.0, 0.0);
  EXPECT_TRUE(linear_force.isApprox(expected_force, kTolerance));
  EXPECT_NEAR(force.tail<3>().norm(), 0.0, kTolerance);
}

TEST_F(ImpedanceControllerTest, FeedForwardForceAppearsInCartesianForce) {
  const Eigen::VectorXd q = homeConfiguration();
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(6);
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  options.desired_force << 5.0, -3.0, 2.0, 0.5, 0.25, 0.1;
  controller->setOptions(options);

  const Vector6 force = controller->computeCartesianForce(q, v, current_pose);
  EXPECT_TRUE(force.isApprox(options.desired_force, kTolerance));
}

TEST_F(ImpedanceControllerTest, CoriolisCompensationAddsCentrifugalTerm) {
  const Eigen::VectorXd q = homeConfiguration();
  Eigen::VectorXd v(6);
  v << 0.2, -0.1, 0.05, 0.0, 0.0, 0.0;
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  // Compare torques with and without Coriolis compensation. Their difference
  // should equal C(q, v) * v.
  const Eigen::VectorXd torque_with_coriolis = controller->computeTorques(q, v, current_pose);

  options.coriolis_compensation = false;
  controller->setOptions(options);
  const Eigen::VectorXd torque_without_coriolis = controller->computeTorques(q, v, current_pose);

  pinocchio::Data data(scene->getModel());
  pinocchio::computeCoriolisMatrix(scene->getModel(), data, q, v);
  const Eigen::VectorXd expected_coriolis = data.C * v;
  EXPECT_TRUE(
      (torque_with_coriolis - torque_without_coriolis).isApprox(expected_coriolis, kTolerance));
}

TEST_F(ImpedanceControllerTest, JacobianAndPoseCachedForInspection) {
  const Eigen::VectorXd q = homeConfiguration();
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(6);
  const Eigen::Matrix4d current_pose = tool0Pose(q);

  controller->computeTorques(q, v, current_pose);

  ASSERT_EQ(controller->getJacobian().rows(), 6);
  ASSERT_EQ(controller->getJacobian().cols(), scene->getModel().nv);
  EXPECT_TRUE(controller->getEndEffectorPose().isApprox(current_pose, kTolerance));
  EXPECT_TRUE(controller->getCartesianVelocity().isApprox(Vector6::Zero(), kTolerance));
}

/// @brief Tests the nullspace postural task on a kinematically redundant arm.
TEST(ImpedanceControllerNullspaceTest, PosturalTaskPullsTowardPreferredConfig) {
  // A minimal 7-DOF revolute arm: nv = 7, so the 6-DoF task has a 1-D nullspace.
  const std::string kSrdf = R"(
<robot name="redundant_arm">
  <disable_collisions link1="base_link" link2="link1" reason="Adjacent"/>
</robot>
)";
  const std::string kUrdf = R"(
<robot name="redundant_arm">
  <link name="base_link"/>
  <link name="link1">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link3">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link4">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link5">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link6">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link7">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
  <joint name="joint3" type="revolute">
    <parent link="link2"/><child link="link3"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
  <joint name="joint4" type="revolute">
    <parent link="link3"/><child link="link4"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
  <joint name="joint5" type="revolute">
    <parent link="link4"/><child link="link5"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
  <joint name="joint6" type="revolute">
    <parent link="link5"/><child link="link6"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
  <joint name="joint7" type="revolute">
    <parent link="link6"/><child link="link7"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.0"/>
  </joint>
</robot>
)";

  const auto scene = std::make_shared<Scene>("redundant_scene", kUrdf, kSrdf);
  Eigen::VectorXd q(7);
  q << 0.0, 0.3, -0.4, 0.5, -0.2, 0.1, 0.0;
  const Eigen::VectorXd v = Eigen::VectorXd::Zero(7);
  const Eigen::Matrix4d current_pose = scene->forwardKinematics(q, "link7");

  ImpedanceControlOptions options;
  options.nullspace_postural_task = true;
  options.nullspace_stiffness = 50.0;
  options.nullspace_damping = 5.0;
  ImpedanceController controller(scene, "link7", options);

  // With the preferred configuration equal to the current one, the postural
  // spring contributes nothing.
  options.nullspace_configuration = q;
  controller.setOptions(options);
  const Eigen::VectorXd torque_at_home = controller.computeTorques(q, v, current_pose);

  // Move the preferred configuration away from the current one; the postural
  // task should now pull the joints toward it, changing the torque command.
  options.nullspace_configuration = q;
  options.nullspace_configuration[0] += 0.1;
  controller.setOptions(options);
  const Eigen::VectorXd torque_offset = controller.computeTorques(q, v, current_pose);

  const Eigen::VectorXd difference = torque_offset - torque_at_home;
  EXPECT_GT(difference.norm(), 0.0);
  // The postural torque must live in the Jacobian nullspace, so it should not
  // disturb the end-effector wrench: J * (tau difference) ~ 0.
  const Eigen::VectorXd projected = controller.getJacobian() * difference;
  EXPECT_LT(projected.norm(), 1e-6);
}

}  // namespace robot_toolbox
