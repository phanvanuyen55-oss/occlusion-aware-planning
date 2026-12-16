cmake_minimum_required(VERSION 3.13)
project(planner_experiment LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(EM_BUILD_DEMO "Build the original Python/Matplotlib drawing demo" ON)
set(EM_OSQP_ROOT "" CACHE PATH "OSQP 0.4.1 install prefix; use a native Windows build on Windows")
if(WIN32 AND NOT EM_OSQP_ROOT)
  message(FATAL_ERROR "Set EM_OSQP_ROOT to native Windows OSQP 0.4.1 headers/library; bundled Linux binaries are incompatible.")
endif()

find_path(EM_OSQP_INCLUDE_DIR osqp.h
  HINTS "${EM_OSQP_ROOT}/include/osqp" "${EM_OSQP_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/common/osqp/include")
find_library(EM_OSQP_LIBRARY NAMES osqp
  HINTS "${EM_OSQP_ROOT}/lib" "${CMAKE_CURRENT_SOURCE_DIR}/common/osqp/lib")
if(NOT EM_OSQP_INCLUDE_DIR OR NOT EM_OSQP_LIBRARY)
  message(FATAL_ERROR "OSQP 0.4.1 headers/library missing. Set EM_OSQP_ROOT to a native build.")
endif()
file(STRINGS "${EM_OSQP_INCLUDE_DIR}/constants.h" EM_OSQP_VERSION_LINE REGEX "OSQP_VERSION")
if(NOT EM_OSQP_VERSION_LINE MATCHES "0\\.4\\.1")
  message(FATAL_ERROR "This adapter targets OSQP 0.4.1; do not mix in the 1.x C API.")
endif()

add_library(em_planner_core
  common/cartesian_frenet_conversion.cc common/discrete_points_math.cc
  common/speed_initial_state.cc emplanner/src/em_planner.cpp
  emplanner/src/sl_dp.cpp emplanner/src/sl_qp.cpp
  emplanner/src/st_dp.cpp emplanner/src/st_qp.cpp emplanner/src/online_em.cpp)
target_include_directories(em_planner_core PUBLIC
  "${EM_OSQP_INCLUDE_DIR}" common common/eigen3 emplanner/include)
target_link_libraries(em_planner_core PUBLIC "${EM_OSQP_LIBRARY}")
if(UNIX)
  target_link_libraries(em_planner_core PUBLIC m)
endif()

if(EM_BUILD_DEMO)
  find_package(Python3 3.8 COMPONENTS Interpreter Development NumPy REQUIRED)
  add_executable(planner_experiment main.cpp scenario/src/sce1.cpp
    scenario/src/sce2.cpp scenario/src/sce3.cpp)
  target_include_directories(planner_experiment PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" common scenario)
  target_link_libraries(planner_experiment PRIVATE em_planner_core Python3::Python Python3::NumPy)
endif()

include(CTest)
add_executable(online_em_worker tests/online_em_worker.cpp)
target_link_libraries(online_em_worker PRIVATE em_planner_core)
# Separate executable preserves the frozen 20m/s worker used by saved runs.
add_executable(online_em_worker_configurable tests/online_em_worker.cpp)
target_link_libraries(online_em_worker_configurable PRIVATE em_planner_core)
if(BUILD_TESTING)
  add_executable(test_speed_initial_state tests/test_speed_initial_state.cpp)
  target_link_libraries(test_speed_initial_state PRIVATE em_planner_core)
  add_test(NAME speed_initial_state COMMAND test_speed_initial_state)
endif()
