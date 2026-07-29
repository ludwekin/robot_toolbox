#include <nanobind/nanobind.h>

#include <modules/example_models.hpp>

namespace robot_toolbox {

// Compiled extension backing the `robot_toolbox.example_models` Python package.
NB_MODULE(_example_models_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  init_example_models(m);
}

}  // namespace robot_toolbox
