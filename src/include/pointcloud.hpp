#ifndef POINTCLOUD_HPP
#define POINTCLOUD_HPP

#include "ext/pcl/point_cloud.h"
#include "ext/pcl/point_types.h"
#include "ext/eigen/Eigen/Dense"
#include <string>
#include <mutex>
#include <memory>

/**
 * @brief Wrapper class for PCL point cloud with utility functions for SLAM.
 */
class PointCloud {
public:
    /**
     * @brief Default constructor.
     */
    PointCloud();

    /**
     * @brief Load point cloud from file.
     * @param filePath Path to the file.
     * @return True if successful.
     */
    bool loadData(const std::string& filePath);

    /**
     * @brief Save point cloud to file.
     * @param filePath Path to the file.
     * @return True if successful.
     */
    bool saveData(const std::string& filePath) const;

    /**
     * @brief Filter the point cloud using voxel grid.
     * @param voxelSize Size of the voxel grid.
     */
    void filter(float voxelSize = 0.01f);

    /**
     * @brief Apply a rigid transformation to the point cloud.
     * @param transformationMatrix 4x4 transformation matrix.
     */
    void transform(const Eigen::Matrix4f& transformationMatrix);

    /**
     * @brief Merge another point cloud into this one.
     * @param other The other point cloud.
     */
    void merge(const PointCloud& other);

    /**
     * @brief Get a mutable pointer to the underlying PCL cloud.
     */
    pcl::PointCloud<pcl::PointXYZ>::Ptr getCloud();

    /**
     * @brief Get a const pointer to the underlying PCL cloud.
     */
    pcl::PointCloud<pcl::PointXYZ>::ConstPtr getCloud() const;

    // Copy/move constructors and assignment operators
    PointCloud(const PointCloud& other);
    PointCloud(PointCloud&& other) noexcept;
    PointCloud& operator=(const PointCloud& other);
    PointCloud& operator=(PointCloud&& other) noexcept;

private:
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;
    mutable std::mutex mtx; // For thread safety
};

#endif // POINTCLOUD_HPP