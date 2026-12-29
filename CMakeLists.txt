cmake_minimum_required(VERSION 3.16)

project(slam-pointcloud-project VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SLAM_WARNINGS_AS_ERRORS "Treat warnings from project code as errors" ON)

set(SLAM_SANITIZER "" CACHE STRING
    "Optional sanitizer build: empty, address (ASan+UBSan), or thread (TSan)")
set_property(CACHE SLAM_SANITIZER PROPERTY STRINGS "" address thread)
set(SLAM_TEST_ENVIRONMENT "")
if(NOT SLAM_SANITIZER STREQUAL "")
    if(SLAM_SANITIZER STREQUAL "address")
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=address,undefined)
        # Eigen disables its "malloc is already aligned" fast path under ASan.
        # System PCL/Eigen libraries are not sanitizer-instrumented, so keep the
        # same allocator convention to avoid cross-library mismatches.
        add_compile_definitions(EIGEN_MALLOC_ALREADY_ALIGNED=1)
        list(APPEND SLAM_TEST_ENVIRONMENT
            "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1"
            "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1"
        )
    elseif(SLAM_SANITIZER STREQUAL "thread")
        add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=thread)
        list(APPEND SLAM_TEST_ENVIRONMENT
            "TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1"
        )
    else()
        message(FATAL_ERROR
            "Unsupported SLAM_SANITIZER='${SLAM_SANITIZER}'. Use empty, address, or thread.")
    endif()
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(PCL 1.12 REQUIRED COMPONENTS common filters registration)

function(slam_set_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        if(SLAM_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
        if(SLAM_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

add_library(slam_core
    src/point_cloud.cpp
    src/slam.cpp
)
add_library(slam::core ALIAS slam_core)
target_include_directories(slam_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_include_directories(slam_core PRIVATE ${PCL_INCLUDE_DIRS})
target_link_directories(slam_core PRIVATE ${PCL_LIBRARY_DIRS})
target_link_libraries(slam_core
    PUBLIC
        Eigen3::Eigen
    PRIVATE
        ${PCL_LIBRARIES}
)
# PCL emits a spurious alignment #warning when sanitizer allocators are active.
target_compile_definitions(slam_core PRIVATE PCL_SILENCE_MALLOC_WARNING=1)
slam_set_warnings(slam_core)

add_executable(slam_cli apps/slam_cli.cpp)
target_link_libraries(slam_cli PRIVATE slam::core)
slam_set_warnings(slam_cli)

include(CTest)
if(BUILD_TESTING)
    find_package(GTest REQUIRED)

    function(slam_add_test target)
        target_link_libraries(${target} PRIVATE slam::core GTest::gtest_main)
        slam_set_warnings(${target})
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES TIMEOUT 120)
        if(SLAM_TEST_ENVIRONMENT)
            set_tests_properties(${target} PROPERTIES
                ENVIRONMENT "${SLAM_TEST_ENVIRONMENT}")
        endif()
    endfunction()

    add_executable(point_cloud_tests tests/point_cloud_test.cpp)
    slam_add_test(point_cloud_tests)

    add_executable(slam_tests tests/slam_test.cpp)
    slam_add_test(slam_tests)

    add_executable(concurrency_tests tests/concurrency_test.cpp)
    slam_add_test(concurrency_tests)
    set_tests_properties(concurrency_tests PROPERTIES TIMEOUT 180)

    add_executable(cli_tests tests/cli_test.cpp)
    slam_add_test(cli_tests)
    target_compile_definitions(cli_tests PRIVATE
        SLAM_CLI_EXECUTABLE="$<TARGET_FILE:slam_cli>"
    )
    add_dependencies(cli_tests slam_cli)
endif()
