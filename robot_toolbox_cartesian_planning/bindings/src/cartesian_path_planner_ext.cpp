#include <nanobind/nanobind.h>

#include <modules/cartesian_path_planner.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.cartesian_planning` Python package.
NB_MODULE(_cartesian_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  // Ensure core types (e.g. Scene, CartesianPath) are registered before referencing them.
  nanobind::module_::import_("robot_toolbox.core");
  // Ensure Oink types are registered so the custom-components constructor can accept them.
  nanobind::module_::import_("robot_toolbox.optimal_ik");

  init_cartesian_path_planner(m);
}

}  // namespace robot_toolbox
