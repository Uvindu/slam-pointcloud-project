#include <iostream>
#include "slam.hpp"
#include "pointcloud.hpp"

int main() {
    // Initialize the SLAM system
    SLAM slamSystem;
    slamSystem.initialize();

    // Load point cloud data
    PointCloud pointCloud;
    pointCloud.loadData("path/to/pointcloud/data");

    // Process the point cloud and update the SLAM map
    slamSystem.processPointCloud(pointCloud);
    slamSystem.updateMap();

    std::cout << "SLAM mapping completed successfully." << std::endl;
    return 0;
}