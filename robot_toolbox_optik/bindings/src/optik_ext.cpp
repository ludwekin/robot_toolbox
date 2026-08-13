#include <nanobind/nanobind.h>

#include <modules/optik.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.optik` Python package.
NB_MODULE(_optik_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  // Ensure core types (e.g. Scene) are registered before referencing them.
  nanobind::module_::import_("robot_toolbox.core");

  init_optik(m);
}

}  // namespace robot_toolbox
