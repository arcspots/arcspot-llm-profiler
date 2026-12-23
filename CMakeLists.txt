cmake_minimum_required(VERSION 3.20)
project(arcspot_llm_profiler VERSION 0.1.0 LANGUAGES C CXX)

# The profiler reads internal llama.cpp structures, so it is pinned to one tag
# and the commit behind it is checked after download.
set(ARCSPOT_LLAMA_CPP_TAG "v1.2.0")
set(ARCSPOT_LLAMA_CPP_COMMIT "7b923e60af99239b876f33c192b736623ab573cf")
set(ARCSPOT_LLAMA_CPP_DIR "" CACHE PATH "Existing llama.cpp checkout to use instead of downloading one")
option(ARCSPOT_BUILD_TESTS "Build the tests" ON)
option(ARCSPOT_TEST_GPU "Also run the tests that need a GPU backend" OFF)
option(ARCSPOT_PORTABLE "Build an executable that runs on other machines" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(ARCSPOT_PORTABLE)
    # No CPU features beyond AVX2, and no compiler libraries to install. OpenMP
    # is one of those, so ggml uses its own thread pool instead.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    if(CMAKE_COMPILER_IS_GNUCXX)
        add_link_options(-static-libgcc -static-libstdc++)
    endif()
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Static libraries keep the result a single executable, with no DLL search
# path to configure on Windows.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries")
foreach(component COMMON TESTS TOOLS EXAMPLES SERVER APP)
    set(LLAMA_BUILD_${component} OFF CACHE BOOL "" FORCE)
endforeach()

if(ARCSPOT_LLAMA_CPP_DIR)
    set(llama_source "${ARCSPOT_LLAMA_CPP_DIR}")
    add_subdirectory("${llama_source}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    # Some llama.cpp paths exceed the 260 characters Windows allows by default.
    FetchContent_Declare(llama_cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG ${ARCSPOT_LLAMA_CPP_TAG}
        GIT_SHALLOW TRUE
        GIT_CONFIG core.longpaths=true
        GIT_PROGRESS TRUE)
    FetchContent_MakeAvailable(llama_cpp)
    set(llama_source "${llama_cpp_SOURCE_DIR}")
endif()

find_package(Git REQUIRED)
execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
    WORKING_DIRECTORY "${llama_source}"
    OUTPUT_VARIABLE llama_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT llama_commit STREQUAL ARCSPOT_LLAMA_CPP_COMMIT)
    if(ARCSPOT_LLAMA_CPP_DIR)
        message(WARNING "llama.cpp is at ${llama_commit}; tested with ${ARCSPOT_LLAMA_CPP_COMMIT}")
    else()
        message(FATAL_ERROR "llama.cpp ${ARCSPOT_LLAMA_CPP_TAG} resolved to ${llama_commit}, expected ${ARCSPOT_LLAMA_CPP_COMMIT}")
    endif()
endif()

find_package(Threads REQUIRED)

add_library(profiler_core STATIC
    src/analysis.cpp
    src/config.cpp
    src/engine.cpp
    src/gpu_monitor.cpp
    src/memory.cpp
    src/report.cpp
    src/timeline.cpp
    src/tracer.cpp)
target_include_directories(profiler_core PUBLIC src)
# Internal headers: warnings inside them are not ours to fix.
target_include_directories(profiler_core SYSTEM PRIVATE
    "${llama_source}/ggml/src"
    "${llama_source}/src")
target_compile_features(profiler_core PUBLIC cxx_std_17)
target_compile_definitions(profiler_core PRIVATE
    ARCSPOT_VERSION="${PROJECT_VERSION}"
    ARCSPOT_LLAMA_COMMIT="${llama_commit}"
    ARCSPOT_BUILD_TYPE="$<CONFIG>")
target_link_libraries(profiler_core PUBLIC llama ggml Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_compile_definitions(profiler_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(profiler_core PRIVATE psapi)
endif()

add_executable(arcspot-llm-profiler src/main.cpp)
target_link_libraries(arcspot-llm-profiler PRIVATE profiler_core)

set(own_targets profiler_core arcspot-llm-profiler)

# llama.cpp has install rules of its own, so the package holds one component.
install(TARGETS arcspot-llm-profiler RUNTIME DESTINATION . COMPONENT profiler)
install(FILES README.md LICENSE DESTINATION . COMPONENT profiler)
install(FILES "${llama_source}/LICENSE" DESTINATION licenses RENAME LICENSE-llama.cpp COMPONENT profiler)
set(package_variant cpu)
if(GGML_VULKAN)
    set(package_variant vulkan)
    install(FILES "${llama_source}/licenses/LICENSE-shaderc" DESTINATION licenses COMPONENT profiler)
endif()
if(WIN32)
    set(package_system windows)
    set(CPACK_GENERATOR ZIP)
else()
    string(TOLOWER "${CMAKE_SYSTEM_NAME}" package_system)
    set(CPACK_GENERATOR TGZ)
endif()
set(CPACK_PACKAGE_FILE_NAME
    "arcspot-llm-profiler-${PROJECT_VERSION}-${package_system}-x64-${package_variant}")
set(CPACK_COMPONENTS_ALL profiler)
set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)
set(CPACK_COMPONENT_INCLUDE_TOPLEVEL_DIRECTORY ON)
set(CPACK_COMPONENTS_GROUPING ALL_COMPONENTS_IN_ONE)
include(CPack)

if(ARCSPOT_BUILD_TESTS)
    enable_testing()

    add_executable(unit-tests tests/unit_tests.cpp)
    target_link_libraries(unit-tests PRIVATE profiler_core)
    # Replaces the NVIDIA driver library, which CI machines do not have.
    add_library(fake-nvml MODULE tests/fake_nvml.cpp)
    add_dependencies(unit-tests fake-nvml)
    add_test(NAME unit COMMAND unit-tests "$<TARGET_FILE:fake-nvml>")

    # A random-weight model generated on the spot takes the same code path as a
    # real one, so the tests need no download.
    add_executable(make-tiny-model tests/make_tiny_model.cpp)
    target_link_libraries(make-tiny-model PRIVATE ggml)
    target_compile_features(make-tiny-model PRIVATE cxx_std_17)
    set(tiny_model "${CMAKE_BINARY_DIR}/tiny-random.gguf")
    add_test(NAME make_tiny_model COMMAND make-tiny-model "${tiny_model}")
    set_tests_properties(make_tiny_model PROPERTIES FIXTURES_SETUP tiny_model)

    add_executable(integration-tests tests/integration_tests.cpp)
    target_link_libraries(integration-tests PRIVATE profiler_core)
    add_test(NAME integration_cpu COMMAND integration-tests "${tiny_model}")
    set(model_tests integration_cpu)
    if(ARCSPOT_TEST_GPU)
        add_test(NAME integration_gpu COMMAND integration-tests "${tiny_model}" --expect-gpu)
        list(APPEND model_tests integration_gpu)
    endif()

    set(workload --prompt-tokens 40 --gen-tokens 4 --repetitions 2)
    add_test(NAME profile COMMAND arcspot-llm-profiler profile --model "${tiny_model}"
        ${workload} --config threads=2 --output-dir "${CMAKE_BINARY_DIR}/smoke")
    add_test(NAME compare COMMAND arcspot-llm-profiler compare --model "${tiny_model}"
        ${workload} --baseline threads=1 --candidate threads=2 --rounds 3
        --output-dir "${CMAKE_BINARY_DIR}/smoke")
    # A limit this loose always passes; the unit tests cover the other results.
    add_test(NAME gate COMMAND arcspot-llm-profiler compare --model "${tiny_model}" ${workload}
        --candidate-model "${tiny_model}" --baseline threads=1 --rounds 3 --max-slowdown 99
        --output-dir "${CMAKE_BINARY_DIR}/smoke-gate")
    list(APPEND model_tests profile compare gate)
    set_tests_properties(${model_tests} PROPERTIES FIXTURES_REQUIRED tiny_model TIMEOUT 300)

    add_test(NAME version COMMAND arcspot-llm-profiler --version)
    set_tests_properties(version PROPERTIES
        PASS_REGULAR_EXPRESSION "arcspot-llm-profiler ${PROJECT_VERSION}")

    add_test(NAME missing_model COMMAND arcspot-llm-profiler profile --model missing.gguf)
    set_tests_properties(missing_model PROPERTIES WILL_FAIL TRUE)
    list(APPEND own_targets unit-tests integration-tests make-tiny-model fake-nvml)
endif()

foreach(target IN LISTS own_targets)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endforeach()
