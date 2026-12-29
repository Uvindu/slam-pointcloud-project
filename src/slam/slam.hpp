#ifndef SLAM_HPP
#define SLAM_HPP

#include <vector>
#include <string>
#include <mutex>
#include "pointcloud.hpp"

struct Pose3D {
    float x, y, z;
    float roll, pitch, yaw;
};

class SLAM {
public:
    SLAM();
    void initialize();
    void processPointCloud(const PointCloud& pointCloud);
    void updateMap();

    // New functionalities
    void estimatePose(const PointCloud& pointCloud);
    bool saveMap(const std::string& filename) const;
    bool loadMap(const std::string& filename);
    std::vector<Pose3D> getTrajectory() const;

private:
    PointCloud map_;
    std::vector<Pose3D> trajectory_;
    Pose3D current_pose_;
    mutable std::mutex mtx;
};

#endif // SLAM_HPP
