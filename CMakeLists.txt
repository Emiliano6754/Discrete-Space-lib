cmake_minimum_required(VERSION 3.24)
project(DiscreteSpace LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(DS_NATIVE      "Compile with -march=native (must match between the library and anything linking it, since it sets Eigen's alignment)" ON)
option(DS_FAST_MATH   "Compile the library and apps with -ffast-math (tests are always compiled without it, so NaN checks keep working)" ON)
option(DS_BUILD_APPS  "Build the executables in apps/" ON)
option(DS_BUILD_TESTS "Build the tests in tests/" ON)
option(DS_WITH_VIZ    "Build the VTK visualization components (disabled automatically if VTK is not found)" ON)

set(DS_EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lib/eigen" CACHE PATH
    "Eigen source tree. If it does not exist, a system Eigen3 is used instead")
# TEMPORARY: the tests and apps still resolve data/ and ../lib/nauty relative to the current
# directory, so ctest runs them from the old StabilizerStates folder until those paths are fixed
set(DS_TEST_WORKING_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../StabilizerStates" CACHE PATH
    "Working directory used by ctest")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Keep assert() active in every build type, as in the old build scripts: test_kravchuk checks
# everything through assert() and gmnk.h uses it for argument checks
foreach(cfg RELEASE RELWITHDEBINFO MINSIZEREL)
    string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_${cfg} "${CMAKE_CXX_FLAGS_${cfg}}")
endforeach()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

if(EXISTS "${DS_EIGEN_DIR}/Eigen/Core")
    add_library(ds_eigen INTERFACE)
    target_include_directories(ds_eigen SYSTEM INTERFACE "${DS_EIGEN_DIR}")
    message(STATUS "Using Eigen from ${DS_EIGEN_DIR}")
else()
    find_package(Eigen3 REQUIRED NO_MODULE)
    add_library(ds_eigen INTERFACE)
    target_link_libraries(ds_eigen INTERFACE Eigen3::Eigen)
    message(STATUS "Using system Eigen3 ${Eigen3_VERSION}")
endif()

# Flags shared by everything that touches Eigen types across the library boundary
add_library(ds_flags INTERFACE)
if(DS_NATIVE)
    target_compile_options(ds_flags INTERFACE -march=native)
endif()

# -ffast-math, applied privately to the library and apps only
add_library(ds_fast_math INTERFACE)
if(DS_FAST_MATH)
    target_compile_options(ds_fast_math INTERFACE -ffast-math)
endif()

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
add_library(discrete_space STATIC
    src/discrete_math.cpp
    src/GF2N.cpp
    src/GF2N_matrix.cpp
    src/sym_space.cpp
    src/Qfunc.cpp
    src/displaced_Qfunc.cpp
    src/states.cpp
    src/kravchuk.cpp
    src/Pauli.cpp
    src/star_product.cpp
    src/sym_Q.cpp
    src/sym_dynamics.cpp
    src/orbit_transforms.cpp
    src/sym_function.cpp
    src/ising_dynamics.cpp
    # Formerly StabilizerStates
    src/graph.cpp
    src/graph_state.cpp
    src/graph_generator.cpp
)
target_include_directories(discrete_space PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(discrete_space
    PUBLIC ds_eigen ds_flags OpenMP::OpenMP_CXX Threads::Threads
    PRIVATE ds_fast_math)
# GF2N uses AVX2 intrinsics explicitly (redundant with -march=native on AVX2 machines)
set_source_files_properties(src/GF2N.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
add_library(DiscreteSpace::discrete_space ALIAS discrete_space)

# ---------------------------------------------------------------------------
# Visualization (VTK)
# ---------------------------------------------------------------------------
set(DS_VTK_COMPONENTS
    CommonCore CommonDataModel
    FiltersSources
    RenderingCore RenderingOpenGL2 RenderingFreeType RenderingAnnotation
    InteractionStyle
    IOImage IOFFMPEG)

set(DS_HAVE_VIZ OFF)
if(DS_WITH_VIZ)
    # Some VTK packages (e.g. Arch) always define VTK::mpi, whose link interface needs MPI::MPI_C
    # to exist even when no MPI module is requested. Finding MPI first is harmless elsewhere
    # (FindMPI's C component needs the C language enabled)
    enable_language(C)
    find_package(MPI QUIET COMPONENTS C)
    find_package(VTK QUIET COMPONENTS ${DS_VTK_COMPONENTS})
    if(VTK_FOUND)
        set(DS_HAVE_VIZ ON)
        message(STATUS "VTK ${VTK_VERSION} found: visualization enabled")

        # Plots of functions on the symmetric space. VTK stays private: the public headers
        # (sym_plot.h, sym_plot_styles.h) hold no VTK types
        add_library(discrete_space_viz STATIC src/sym_plot.cpp src/sym_animation.cpp)
        target_link_libraries(discrete_space_viz PUBLIC discrete_space PRIVATE ${VTK_LIBRARIES})
        vtk_module_autoinit(TARGETS discrete_space_viz MODULES ${VTK_LIBRARIES})
        add_library(DiscreteSpace::discrete_space_viz ALIAS discrete_space_viz)
    else()
        message(WARNING "VTK not found: visualization disabled (set VTK_DIR or pass -DDS_WITH_VIZ=OFF to silence)")
    endif()
endif()

# ---------------------------------------------------------------------------
# Apps
# ---------------------------------------------------------------------------
if(DS_BUILD_APPS)
    foreach(app compute relevant_states)
        add_executable(${app} apps/${app}.cpp)
        target_link_libraries(${app} PRIVATE discrete_space ds_fast_math)
    endforeach()
    if(DS_HAVE_VIZ)
        add_executable(twisting_animation apps/twisting_animation.cpp)
        target_link_libraries(twisting_animation PRIVATE discrete_space_viz)
        add_executable(ising_animation apps/ising_animation.cpp)
        target_link_libraries(ising_animation PRIVATE discrete_space_viz)
        add_executable(compare_twisting apps/compare_twisting.cpp)
        target_link_libraries(compare_twisting PRIVATE discrete_space_viz)
    endif()
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(DS_BUILD_TESTS)
    enable_testing()
    set(DS_TESTS
        test_distances
        test_kravchuk
        test_pauli
        test_pauli_projection
        test_star_product
        test_sym_Q_product
        test_sym_dynamics
        test_ising_dynamics
        test_sym_function
        test_graph_states
        test_graph_generator)
    foreach(t ${DS_TESTS})
        add_executable(${t} tests/${t}.cpp)
        target_link_libraries(${t} PRIVATE discrete_space)
        add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY "${DS_TEST_WORKING_DIR}")
    endforeach()

    if(DS_HAVE_VIZ)
        add_executable(test_vtk_offscreen tests/test_vtk_offscreen.cpp)
        target_link_libraries(test_vtk_offscreen PRIVATE discrete_space ${VTK_LIBRARIES})
        vtk_module_autoinit(TARGETS test_vtk_offscreen MODULES ${VTK_LIBRARIES})
        add_test(NAME test_vtk_offscreen
                 COMMAND test_vtk_offscreen 40 "${CMAKE_CURRENT_BINARY_DIR}/test_vtk_offscreen.png")

        add_executable(test_sym_plot tests/test_sym_plot.cpp)
        target_link_libraries(test_sym_plot PRIVATE discrete_space_viz ${VTK_LIBRARIES})
        vtk_module_autoinit(TARGETS test_sym_plot MODULES ${VTK_LIBRARIES})
        add_test(NAME test_sym_plot COMMAND test_sym_plot "${CMAKE_CURRENT_BINARY_DIR}/plots")

        add_executable(test_animation tests/test_animation.cpp)
        target_link_libraries(test_animation PRIVATE discrete_space_viz)
        add_test(NAME test_animation COMMAND test_animation "${CMAKE_CURRENT_BINARY_DIR}/plots")
    endif()
endif()
