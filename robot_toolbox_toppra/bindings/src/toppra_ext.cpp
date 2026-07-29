#include <nanobind/nanobind.h>

#include <modules/toppra.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.toppra` Python package.
NB_MODULE(_toppra_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  // Ensure core types (e.g. Scene) are registered before referencing them.
  nanobind::module_::import_("robot_toolbox.core");

  init_toppra(m);
}

}  // namespace robot_toolbox
