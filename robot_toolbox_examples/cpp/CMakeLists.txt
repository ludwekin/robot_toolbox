add_executable(example_scene example_scene.cpp)
target_link_libraries(example_scene
    robot_toolbox::robot_toolbox
    robot_toolbox_example_models::robot_toolbox_example_models
)
set_property(TARGET example_scene PROPERTY CXX_STANDARD 20)
target_include_directories(example_scene PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(example_ik example_ik.cpp)
target_link_libraries(example_ik
    robot_toolbox::robot_toolbox
    robot_toolbox_example_models::robot_toolbox_example_models
    robot_toolbox_dls_ik::robot_toolbox_dls_ik
)
set_property(TARGET example_ik PROPERTY CXX_STANDARD 20)
target_include_directories(example_ik PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(example_optik example_optik.cpp)
target_link_libraries(example_optik
    robot_toolbox::robot_toolbox
    robot_toolbox_example_models::robot_toolbox_example_models
    robot_toolbox_optik::robot_toolbox_optik
)
set_property(TARGET example_optik PROPERTY CXX_STANDARD 20)
target_include_directories(example_optik PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(example_rrt example_rrt.cpp)
target_link_libraries(example_rrt
    robot_toolbox::robot_toolbox
    robot_toolbox_example_models::robot_toolbox_example_models
    robot_toolbox_rrt::robot_toolbox_rrt
    robot_toolbox_toppra::robot_toolbox_toppra
)
set_property(TARGET example_rrt PROPERTY CXX_STANDARD 20)
target_include_directories(example_rrt PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(example_cartesian_planning example_cartesian_planning.cpp)
target_link_libraries(example_cartesian_planning
    robot_toolbox::robot_toolbox
    robot_toolbox_example_models::robot_toolbox_example_models
    robot_toolbox_cartesian_planning::robot_toolbox_cartesian_planning
)
set_property(TARGET example_cartesian_planning PROPERTY CXX_STANDARD 20)
target_include_directories(example_cartesian_planning PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

install(
  TARGETS
    example_scene
    example_ik
    example_optik
    example_rrt
    example_cartesian_planning
    DESTINATION lib/robot_toolbox_examples
)
