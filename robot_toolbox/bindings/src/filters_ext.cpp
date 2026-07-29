#include <nanobind/nanobind.h>

#include <robot_toolbox_bindings/filters.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.filters` Python package.
NB_MODULE(_filters_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  init_filters(m);
}

}  // namespace robot_toolbox
