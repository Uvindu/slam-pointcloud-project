#include "pointcloud.hpp"
#include "../../ext/pcl/io/pcd_io.h"
#include "../../ext/pcl/filters/voxel_grid.h"
#include "../../ext/pcl/common/transforms.h"
#include <utility>

PointCloud::PointCloud()
    : cloud(new pcl::PointCloud<pcl::PointXYZ>()) {}

bool PointCloud::loadData(const std::string& filePath) {
    std::lock_guard<std::mutex> lock(mtx);
    return pcl::io::loadPCDFile<pcl::PointXYZ>(filePath, *cloud) == 0;
}

bool PointCloud::saveData(const std::string& filePath) const {
    std::lock_guard<std::mutex> lock(mtx);
    return pcl::io::savePCDFileBinary(filePath, *cloud) == 0;
}

void PointCloud::filter(float voxelSize) {
    std::lock_guard<std::mutex> lock(mtx);
    pcl::VoxelGrid<pcl::PointXYZ> vg;
    vg.setInputCloud(cloud);
    vg.setLeafSize(voxelSize, voxelSize, voxelSize);
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>());
    vg.filter(*filtered);
    cloud = filtered;
}

void PointCloud::transform(const Eigen::Matrix4f& transformationMatrix) {
    std::lock_guard<std::mutex> lock(mtx);
    pcl::transformPointCloud(*cloud, *cloud, transformationMatrix);
}

void PointCloud::merge(const PointCloud& other) {
    if (this == &other) return;
    std::scoped_lock lock(mtx, other.mtx);
    *cloud += *(other.cloud);
}

pcl::PointCloud<pcl::PointXYZ>::Ptr PointCloud::getCloud() {
    std::lock_guard<std::mutex> lock(mtx);
    return cloud;
}

pcl::PointCloud<pcl::PointXYZ>::ConstPtr PointCloud::getCloud() const {
    std::lock_guard<std::mutex> lock(mtx);
    return cloud;
}

// Copy constructor
PointCloud::PointCloud(const PointCloud& other)
    : cloud(new pcl::PointCloud<pcl::PointXYZ>()) {
    std::lock_guard<std::mutex> lock(other.mtx);
    *cloud = *(other.cloud);
}

// Move constructor
PointCloud::PointCloud(PointCloud&& other) noexcept
    : cloud(std::move(other.cloud)) {}

// Copy assignment
PointCloud& PointCloud::operator=(const PointCloud& other) {
    if (this != &other) {
        std::scoped_lock lock(mtx, other.mtx);
        if (!cloud) cloud.reset(new pcl::PointCloud<pcl::PointXYZ>());
        *cloud = *(other.cloud);
    }
    return *this;
}

// Move assignment
PointCloud& PointCloud::operator=(PointCloud&& other) noexcept {
    if (this != &other) {
        std::lock_guard<std::mutex> lock(mtx);
        cloud = std::move(other.cloud);
    }
    return *this;
}