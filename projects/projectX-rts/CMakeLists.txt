# CMakeLists.txt : CMake project for RTSGame
cmake_minimum_required (VERSION 3.14)

# Allow older third-party CMakeLists (e.g. enet) to configure on modern CMake 4.x
if (NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

# Enable Hot Reload for MSVC compilers if supported.
if (POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<AND:$<C_COMPILER_ID:MSVC>,$<CXX_COMPILER_ID:MSVC>>,$<$<CONFIG:Debug,RelWithDebInfo>:EditAndContinue>,$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>>")
endif()

project ("RTSGame")

include(FetchContent)

# raylib, fetched and built from source at configure time
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  raylib
  GIT_REPOSITORY https://github.com/raysan5/raylib.git
  GIT_TAG 5.5
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(raylib)

# enet, fetched and built from source at configure time
FetchContent_Declare(
  enet
  GIT_REPOSITORY https://github.com/lsalzman/enet.git
  GIT_TAG v1.3.18
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(enet)
target_include_directories(enet PUBLIC "${enet_SOURCE_DIR}/include")
if (WIN32)
  target_link_libraries(enet PUBLIC ws2_32 winmm)
endif()

# Headless deterministic simulation + lockstep networking library (Zero Raylib dependency)
add_library(RTSSim STATIC
  "rt_memory.h"
  "rt_memory.cpp"
  "rt_fixed.h"
  "rt_fixed.cpp"
  "rt_defs.h"
  "rt_cmd.h"
  "rt_map.h"
  "rt_map.cpp"
  "rt_path.h"
  "rt_path.cpp"
  "rt_sim.h"
  "rt_sim.cpp"
  "rt_net.h"
  "rt_net_local.cpp"
  "rt_net_enet.cpp"
  "rt_lockstep.h"
  "rt_lockstep.cpp"
)
target_link_libraries(RTSSim PUBLIC enet)
target_compile_features(RTSSim PUBLIC cxx_std_20)
set_target_properties(RTSSim PROPERTIES CXX_EXTENSIONS OFF)

# Main Raylib RTS executable
add_executable(RTSGame
  "rt_main.cpp"
  "rt_lib.h"
  "rt_lib.cpp"
  "rt_sprites.h"
  "rt_sprites.cpp"
  "rt_render.h"
  "rt_render.cpp"
  "rt_input.h"
  "rt_input.cpp"
  "rt_hud.h"
  "rt_hud.cpp"
)
target_link_libraries(RTSGame PRIVATE RTSSim raylib)
target_compile_features(RTSGame PRIVATE cxx_std_20)
set_target_properties(RTSGame PROPERTIES CXX_EXTENSIONS OFF)

# Headless automated verification test suite
add_executable(RTSGameTests
  "rt_tests.cpp"
)
target_link_libraries(RTSGameTests PRIVATE RTSSim)
target_compile_features(RTSGameTests PRIVATE cxx_std_20)
set_target_properties(RTSGameTests PROPERTIES CXX_EXTENSIONS OFF)
