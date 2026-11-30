#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <robot_toolbox/core/scene.hpp>
#include <robot_toolbox_dls_ik/dls_ik.hpp>

#include <modules/dls_ik.hpp>

namespace robot_toolbox {

using namespace nanobind::literals;

void init_dls_ik(nanobind::module_& m) {

  nanobind::class_<DlsIkOptions>(m, "DlsIkOptions", "Options struct for simple IK solver.")
      .def(nanobind::init<const std::string&, size_t, double, size_t, size_t, double, double,
                           double, double, bool, bool>(),
           "group_name"_a = "", "max_iters"_a = 100, "max_time"_a = 0.005, "max_restarts"_a = 2,
           "random_restart_max_samples"_a = 1000, "step_size"_a = 0.25, "damping"_a = 0.001,
           "max_linear_error_norm"_a = 0.001, "max_angular_error_norm"_a = 0.001,
           "check_collisions"_a = true, "fast_return"_a = true)
      .def_rw("group_name", &DlsIkOptions::group_name,
              "The joint group name to be used by the solver.")
      .def_rw("max_iters", &DlsIkOptions::max_iters, "Max iterations for one try of the solver.")
      .def_rw("max_time", &DlsIkOptions::max_time, "Max total computation time, in seconds.")
      .def_rw("max_restarts", &DlsIkOptions::max_restarts,
              "Maximum number of restarts until success.")
      .def_rw("random_restart_max_samples", &DlsIkOptions::random_restart_max_samples,
              "Max random samples per restart when drawing a collision-free restart "
              "configuration.")
      .def_rw("step_size", &DlsIkOptions::step_size, "The integration step for the solver.")
      .def_rw("damping", &DlsIkOptions::damping, "Damping value for the Jacobian pseudoinverse.")
      .def_rw("max_linear_error_norm", &DlsIkOptions::max_linear_error_norm,
              "The maximum linear error norm, in meters.")
      .def_rw("max_angular_error_norm", &DlsIkOptions::max_angular_error_norm,
              "The maximum angular error norm, in radians.")
      .def_rw("check_collisions", &DlsIkOptions::check_collisions,
              "Whether to check collisions.")
      .def_rw("fast_return", &DlsIkOptions::fast_return,
              "If true, returns when the first ik solution is found.");

  nanobind::class_<DlsIk>(
      m, "DlsIk", "Simple inverse kinematics (IK) solver based on the Jacobian pseudoinverse.")
      .def(nanobind::init<const std::shared_ptr<Scene>, const DlsIkOptions&>(), "scene"_a,
           "options"_a)
      .def("solveIk",
           nanobind::overload_cast<const CartesianConfiguration&, const JointConfiguration&,
                                   JointConfiguration&>(&DlsIk::solveIk),
           "Solves inverse kinematics (single goal).", "goal"_a, "start"_a, "solution"_a)
      .def("solveIk",
           nanobind::overload_cast<const std::vector<CartesianConfiguration>&,
                                   const JointConfiguration&, JointConfiguration&>(
               &DlsIk::solveIk),
           "Solves inverse kinematics (multiple goal).", "goals"_a, "start"_a, "solution"_a);
}

}  // namespace robot_toolbox
