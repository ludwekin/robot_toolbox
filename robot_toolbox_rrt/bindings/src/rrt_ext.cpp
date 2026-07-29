#include <nanobind/nanobind.h>

#include <robot_toolbox_rrt_bindings/rrt.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.rrt` Python package.
NB_MODULE(_rrt_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  // Ensure the core extension is imported first so that its types (e.g. Scene)
  // are registered in nanobind's process-wide type registry before this module
  // references them across the extension boundary.
  nanobind::module_::import_("robot_toolbox.core");

  initRrt(m);
}

}  // namespace robot_toolbox
