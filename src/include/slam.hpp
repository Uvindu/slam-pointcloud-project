#ifndef SLAM_HPP
#define SLAM_HPP

#include <vector>
#include <string>
#include <mutex>
#include "pointcloud.hpp"
#include "ext/eigen/Eigen/Dense"

/**
 * @brief Represents a 3D pose (position + orientation).
 */
struct Pose3D {
    float x, y, z;
    float roll, pitch, yaw;
};

/**
 * @brief SLAM system class for managing mapping and localization.
 */
class SLAM {
public:
    SLAM();

    /**
     * @brief Initialize the SLAM system.
     */
    void initialize();

    /**
     * @brief Process an incoming point cloud.
     */
    void processPointCloud(const PointCloud& pointCloud);

    /**
     * @brief Update the internal map.
     */
    void updateMap();

    /**
     * @brief Estimate the current pose from the latest point cloud.
     */
    void estimatePose(const PointCloud& pointCloud);

    /**
     * @brief Save the map to a file.
     */
    bool saveMap(const std::string& filename) const;

    /**
     * @brief Load the map from a file.
     */
    bool loadMap(const std::string& filename);

    /**
     * @brief Get the current trajectory.
     */
    std::vector<Pose3D> getTrajectory() const;

    /**
     * @brief Get the current pose.
     */
    Pose3D getCurrentPose() const;

private:
    PointCloud map_;
    std::vector<Pose3D> trajectory_;
    Pose3D current_pose_;
    mutable std::mutex mtx;
};

#endif // SLAM_HPP