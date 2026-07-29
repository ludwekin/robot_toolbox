function(robot_toolbox_configure_scikit_build_prefix)
  find_package(Python COMPONENTS Interpreter REQUIRED)
  execute_process(
    COMMAND
      "${Python_EXECUTABLE}"
      -c
      "import pathlib, sysconfig; prefix = pathlib.Path(sysconfig.get_path('purelib')) / 'cmeel.prefix'; print(prefix if prefix.exists() else '')"
    OUTPUT_VARIABLE ROBOT_TOOLBOX_CMEEL_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  set(ROBOT_TOOLBOX_CMEEL_PREFIX "${ROBOT_TOOLBOX_CMEEL_PREFIX}" PARENT_SCOPE)
  if(ROBOT_TOOLBOX_CMEEL_PREFIX)
    list(PREPEND CMAKE_PREFIX_PATH "${ROBOT_TOOLBOX_CMEEL_PREFIX}")
    set(CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH}" PARENT_SCOPE)
  endif()
endfunction()

function(robot_toolbox_register_build_tree_package package_name)
  set(options)
  set(one_value_args)
  set(multi_value_args ALIASES)
  cmake_parse_arguments(ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

  set(_package_dir "${PROJECT_BINARY_DIR}/packaging-python-package-configs/${package_name}")
  file(MAKE_DIRECTORY "${_package_dir}")
  set(_config_file "${_package_dir}/${package_name}Config.cmake")
  file(WRITE "${_config_file}" "# Generated for the packaging/python build tree.\n")

  foreach(alias_pair IN LISTS ARG_ALIASES)
    string(REPLACE "=" ";" alias_parts "${alias_pair}")
    list(GET alias_parts 0 namespaced_target)
    list(GET alias_parts 1 local_target)
    file(APPEND "${_config_file}"
      "if(TARGET ${local_target} AND NOT TARGET ${namespaced_target})\n"
      "  add_library(${namespaced_target} ALIAS ${local_target})\n"
      "endif()\n"
    )
  endforeach()

  set(${package_name}_DIR "${_package_dir}" CACHE PATH "Build-tree ${package_name} package config" FORCE)
endfunction()

function(robot_toolbox_register_build_tree_packages)
  robot_toolbox_register_build_tree_package(robot_toolbox_example_models
    ALIASES robot_toolbox_example_models::robot_toolbox_example_models=robot_toolbox_example_models)
  robot_toolbox_register_build_tree_package(robot_toolbox
    ALIASES robot_toolbox::robot_toolbox=robot_toolbox robot_toolbox::filters=filters)
  robot_toolbox_register_build_tree_package(robot_toolbox_simple_ik
    ALIASES robot_toolbox_simple_ik::robot_toolbox_simple_ik=robot_toolbox_simple_ik)
  robot_toolbox_register_build_tree_package(robot_toolbox_oink
    ALIASES robot_toolbox_oink::robot_toolbox_oink=robot_toolbox_oink)
  robot_toolbox_register_build_tree_package(robot_toolbox_rrt
    ALIASES robot_toolbox_rrt::robot_toolbox_rrt=robot_toolbox_rrt)
  robot_toolbox_register_build_tree_package(robot_toolbox_toppra
    ALIASES robot_toolbox_toppra::robot_toolbox_toppra=robot_toolbox_toppra)
  robot_toolbox_register_build_tree_package(robot_toolbox_cartesian_planning
    ALIASES robot_toolbox_cartesian_planning::robot_toolbox_cartesian_planning=robot_toolbox_cartesian_planning)
endfunction()

function(robot_toolbox_install_matching_libraries pattern)
  foreach(search_root IN ITEMS
      "$ENV{CONDA_PREFIX}/lib"
      "${ROBOT_TOOLBOX_CMEEL_PREFIX}/lib")
    if(search_root)
      file(GLOB matched_libraries LIST_DIRECTORIES false "${search_root}/${pattern}")
      foreach(matched_library IN LISTS matched_libraries)
        install(FILES "${matched_library}" DESTINATION lib)
        file(REAL_PATH "${matched_library}" matched_real_library)
        install(FILES "${matched_real_library}" DESTINATION lib)
      endforeach()
    endif()
  endforeach()
  foreach(search_prefix IN LISTS CMAKE_PREFIX_PATH)
    if(search_prefix)
      file(GLOB matched_libraries LIST_DIRECTORIES false "${search_prefix}/lib/${pattern}")
      foreach(matched_library IN LISTS matched_libraries)
        install(FILES "${matched_library}" DESTINATION lib)
        file(REAL_PATH "${matched_library}" matched_real_library)
        install(FILES "${matched_real_library}" DESTINATION lib)
      endforeach()
    endif()
  endforeach()
endfunction()

function(robot_toolbox_configure_unified_python_wheel)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(ROBOT_TOOLBOX_UNIFIED_PATCHELF patchelf REQUIRED)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    find_program(ROBOT_TOOLBOX_UNIFIED_INSTALL_NAME_TOOL install_name_tool REQUIRED)
  endif()

  if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(ROBOT_TOOLBOX_UNIFIED_LIBRARY_INSTALL_RPATH "@loader_path")
    set(ROBOT_TOOLBOX_UNIFIED_EXTENSION_INSTALL_RPATH "@loader_path/../../lib")
  else()
    set(ROBOT_TOOLBOX_UNIFIED_LIBRARY_INSTALL_RPATH "$ORIGIN")
    set(ROBOT_TOOLBOX_UNIFIED_EXTENSION_INSTALL_RPATH "$ORIGIN/../../lib")
  endif()

  foreach(target IN ITEMS
      robot_toolbox_example_models
      robot_toolbox
      filters
      robot_toolbox_simple_ik
      robot_toolbox_oink
      robot_toolbox_rrt
      robot_toolbox_toppra
      robot_toolbox_cartesian_planning)
    if(TARGET ${target})
      set_property(TARGET ${target} PROPERTY INSTALL_RPATH "${ROBOT_TOOLBOX_UNIFIED_LIBRARY_INSTALL_RPATH}")
    endif()
  endforeach()

  foreach(target IN ITEMS
      _example_models_ext
      _core_ext
      _filters_ext
      _simple_ik_ext
      _optimal_ik_ext
      _rrt_ext
      _toppra_ext
      _cartesian_ext)
    if(TARGET ${target})
      set_property(TARGET ${target} PROPERTY INSTALL_RPATH "${ROBOT_TOOLBOX_UNIFIED_EXTENSION_INSTALL_RPATH}")
    endif()
  endforeach()

  foreach(library IN ITEMS
      boost_atomic
      boost_filesystem
      boost_serialization
      boost_system
      coal
      console_bridge
      gz-math
      gz-utils
      octomap
      octomath
      pinocchio_collision
      pinocchio_default
      pinocchio_extra
      pinocchio_parsers
      proxsuite
      qdldl
      qhull_r
      sdformat
      tinyxml2
      toppra
      urdfdom_model
      urdfdom_sensor
      urdfdom_world
      yaml-cpp)
    find_library(ROBOT_TOOLBOX_UNIFIED_${library}_LIBRARY NAMES ${library})
    if(ROBOT_TOOLBOX_UNIFIED_${library}_LIBRARY)
      install(FILES "${ROBOT_TOOLBOX_UNIFIED_${library}_LIBRARY}" DESTINATION lib)
      file(REAL_PATH "${ROBOT_TOOLBOX_UNIFIED_${library}_LIBRARY}" ROBOT_TOOLBOX_UNIFIED_${library}_REAL_LIBRARY)
      install(FILES "${ROBOT_TOOLBOX_UNIFIED_${library}_REAL_LIBRARY}" DESTINATION lib)
    endif()
  endforeach()

  foreach(library_pattern IN ITEMS
      "libassimp.so.*"
      "libboost_atomic.so.*"
      "libboost_filesystem.so.*"
      "libboost_serialization.so.*"
      "libboost_system.so.*"
      "libconsole_bridge.so.*"
      "libgz-math.so.*"
      "libgz-utils.so.*"
      "liboctomap.so.*"
      "liboctomath.so.*"
      "libqhull_r.so.*"
      "libsdformat.so.*"
      "libtinyxml2.so.*"
      "liburdfdom_model.so.*"
      "liburdfdom_sensor.so.*"
      "liburdfdom_world.so.*"
      "libyaml-cpp.so.*"
      "libassimp.*.dylib"
      "libboost_atomic.*.dylib"
      "libboost_filesystem.*.dylib"
      "libboost_serialization.*.dylib"
      "libboost_system.*.dylib"
      "libconsole_bridge.*.dylib"
      "libgz-math.*.dylib"
      "libgz-utils.*.dylib"
      "liboctomap.*.dylib"
      "liboctomath.*.dylib"
      "libqhull_r.*.dylib"
      "libsdformat.*.dylib"
      "libtinyxml2.*.dylib"
      "liburdfdom_model.*.dylib"
      "liburdfdom_sensor.*.dylib"
      "liburdfdom_world.*.dylib"
      "libyaml-cpp.*.dylib")
    robot_toolbox_install_matching_libraries("${library_pattern}")
  endforeach()

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    configure_file(
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/repair_unified_rpaths.cmake.in"
      "${PROJECT_BINARY_DIR}/robot_toolbox_repair_unified_rpaths.cmake"
      @ONLY
    )
    install(SCRIPT "${PROJECT_BINARY_DIR}/robot_toolbox_repair_unified_rpaths.cmake")
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    configure_file(
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/repair_unified_macos_rpaths.cmake.in"
      "${PROJECT_BINARY_DIR}/robot_toolbox_repair_unified_macos_rpaths.cmake"
      @ONLY
    )
    install(SCRIPT "${PROJECT_BINARY_DIR}/robot_toolbox_repair_unified_macos_rpaths.cmake")
  endif()
endfunction()
