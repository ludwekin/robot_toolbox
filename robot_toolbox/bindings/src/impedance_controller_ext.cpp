#include <nanobind/nanobind.h>

#include <robot_toolbox_bindings/impedance_controller.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.control` Python package.
NB_MODULE(_control_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  init_impedance_controller(m);
}

}  // namespace robot_toolbox
