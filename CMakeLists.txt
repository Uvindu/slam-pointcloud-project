project(slam-pointcloud-project CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(
    src/include
    ext
)

file(GLOB SOURCES
    src/main.cpp
    src/slam/slam.cpp
    src/pointcloud/pointcloud.cpp
)

add_executable(slam-pointcloud ${SOURCES})