#include <nanobind/nanobind.h>

#include <modules/dls_ik.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.dls_ik` Python package.
NB_MODULE(_dls_ik_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  // Ensure core types (e.g. Scene) are registered before referencing them.
  nanobind::module_::import_("robot_toolbox.core");

  init_dls_ik(m);
}

}  // namespace robot_toolbox
