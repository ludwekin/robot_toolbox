#include <nanobind/nanobind.h>

#include <modules/simple_ik.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.simple_ik` Python package.
NB_MODULE(_simple_ik_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  // Ensure core types (e.g. Scene) are registered before referencing them.
  nanobind::module_::import_("robot_toolbox.core");

  init_simple_ik(m);
}

}  // namespace robot_toolbox
