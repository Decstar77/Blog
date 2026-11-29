# CMakeLists.txt : CMake project for ProjectX RTS (Game, Map Editor & Headless Tests)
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

# -----------------------------------------------------------------------------
# Third-party dependencies (fetched at configure time)
# -----------------------------------------------------------------------------

# raylib
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  raylib
  GIT_REPOSITORY https://github.com/raysan5/raylib.git
  GIT_TAG 5.5
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(raylib)

# enet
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

# nlohmann/json (JSON map serialization)
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# Dear ImGui + rlImGui (for standalone RTSEditor, pinned to Raylib 5.5 compatible versions)
FetchContent_Declare(
  imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG v1.92.7
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(imgui)

FetchContent_Declare(
  rlimgui
  GIT_REPOSITORY https://github.com/raylib-extras/rlImGui.git
  GIT_TAG Raylib_5_5
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(rlimgui)

add_library(rlImGui STATIC
  "${imgui_SOURCE_DIR}/imgui.cpp"
  "${imgui_SOURCE_DIR}/imgui_draw.cpp"
  "${imgui_SOURCE_DIR}/imgui_tables.cpp"
  "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
  "${rlimgui_SOURCE_DIR}/rlImGui.cpp"
)
target_include_directories(rlImGui PUBLIC
  "${imgui_SOURCE_DIR}"
  "${rlimgui_SOURCE_DIR}"
)
target_link_libraries(rlImGui PUBLIC raylib)
target_compile_features(rlImGui PUBLIC cxx_std_20)

# -----------------------------------------------------------------------------
# RTSSim : Headless deterministic simulation, JSON map IO & lockstep net (Zero Raylib)
# -----------------------------------------------------------------------------
add_library(RTSSim STATIC
  "src/core/rt_defs.h"
  "src/core/rt_memory.h"
  "src/core/rt_memory.cpp"
  "src/core/rt_fixed.h"
  "src/core/rt_fixed.cpp"
  "src/core/rt_lib.h"
  "src/core/rt_lib.cpp"
  "src/core/rt_assets.h"
  "src/core/rt_assets.cpp"
  "src/sim/rt_cmd.h"
  "src/sim/rt_map.h"
  "src/sim/rt_map.cpp"
  "src/sim/rt_map_io.h"
  "src/sim/rt_map_io.cpp"
  "src/sim/rt_path.h"
  "src/sim/rt_path.cpp"
  "src/sim/rt_sim.h"
  "src/sim/rt_sim.cpp"
  "src/net/rt_net.h"
  "src/net/rt_net_local.cpp"
  "src/net/rt_net_enet.cpp"
  "src/net/rt_lockstep.h"
  "src/net/rt_lockstep.cpp"
)
target_include_directories(RTSSim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(RTSSim PUBLIC RT_SOURCE_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets")
target_link_libraries(RTSSim PUBLIC enet nlohmann_json::nlohmann_json)
target_compile_features(RTSSim PUBLIC cxx_std_20)
set_target_properties(RTSSim PROPERTIES CXX_EXTENSIONS OFF)

# -----------------------------------------------------------------------------
# RTSGfx : Shared Raylib rendering, camera & sprite bank (RTSGame + RTSEditor)
# -----------------------------------------------------------------------------
add_library(RTSGfx STATIC
  "src/gfx/rt_camera.h"
  "src/gfx/rt_camera.cpp"
  "src/gfx/rt_sprites.h"
  "src/gfx/rt_sprites.cpp"
  "src/gfx/rt_map_render.h"
  "src/gfx/rt_map_render.cpp"
)
target_include_directories(RTSGfx PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(RTSGfx PUBLIC RTSSim raylib)
target_compile_features(RTSGfx PUBLIC cxx_std_20)
set_target_properties(RTSGfx PROPERTIES CXX_EXTENSIONS OFF)

# -----------------------------------------------------------------------------
# RTSGame : Main Raylib playable RTS executable
# -----------------------------------------------------------------------------
add_executable(RTSGame
  "src/game/rt_main.cpp"
  "src/game/rt_render.h"
  "src/game/rt_render.cpp"
  "src/game/rt_input.h"
  "src/game/rt_input.cpp"
  "src/game/rt_hud.h"
  "src/game/rt_hud.cpp"
)
target_link_libraries(RTSGame PRIVATE RTSGfx RTSSim raylib)
target_compile_features(RTSGame PRIVATE cxx_std_20)
set_target_properties(RTSGame PROPERTIES CXX_EXTENSIONS OFF)

# -----------------------------------------------------------------------------
# RTSEditor : Standalone Dear ImGui Map Editor executable
# -----------------------------------------------------------------------------
add_executable(RTSEditor
  "src/editor/ed_main.cpp"
  "src/editor/ed_state.h"
  "src/editor/ed_state.cpp"
  "src/editor/ed_ui.h"
  "src/editor/ed_ui.cpp"
)
target_link_libraries(RTSEditor PRIVATE RTSGfx RTSSim raylib rlImGui)
target_compile_features(RTSEditor PRIVATE cxx_std_20)
set_target_properties(RTSEditor PROPERTIES CXX_EXTENSIONS OFF)

# -----------------------------------------------------------------------------
# RTSGameTests : Headless automated verification test suite
# -----------------------------------------------------------------------------
add_executable(RTSGameTests
  "tests/rt_tests.cpp"
)
target_link_libraries(RTSGameTests PRIVATE RTSSim)
target_compile_features(RTSGameTests PRIVATE cxx_std_20)
set_target_properties(RTSGameTests PROPERTIES CXX_EXTENSIONS OFF)
