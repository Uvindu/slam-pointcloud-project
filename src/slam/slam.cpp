#include "slam.hpp"
#include <fstream>
#include <iostream>
#include <cmath>

SLAM::SLAM() : current_pose_{0, 0, 0, 0, 0, 0} {
    initialize();
}

void SLAM::initialize() {
    std::lock_guard<std::mutex> lock(mtx);
    map_ = PointCloud();
    trajectory_.clear();
    current_pose_ = {0, 0, 0, 0, 0, 0};
}

void SLAM::processPointCloud(const PointCloud& pointCloud) {
    std::lock_guard<std::mutex> lock(mtx);
    PointCloud filtered = pointCloud;
    filtered.filter(0.05f);
    map_.merge(filtered);
    estimatePose(filtered);
}

void SLAM::updateMap() {
    std::lock_guard<std::mutex> lock(mtx);
    std::cout << "Map updated. Total points: " << map_.getCloud()->size() << std::endl;
    std::cout << "Trajectory length: " << trajectory_.size() << std::endl;
}

void SLAM::estimatePose(const PointCloud& /*pointCloud*/) {
    current_pose_.x += 0.1f;
    trajectory_.push_back(current_pose_);
}

bool SLAM::saveMap(const std::string& filename) const {
    std::lock_guard<std::mutex> lock(mtx);
    return map_.saveData(filename);
}

bool SLAM::loadMap(const std::string& filename) {
    std::lock_guard<std::mutex> lock(mtx);
    return map_.loadData(filename);
}

std::vector<Pose3D> SLAM::getTrajectory() const {
    std::lock_guard<std::mutex> lock(mtx);
    return trajectory_;
}

Pose3D SLAM::getCurrentPose() const {
    std::lock_guard<std::mutex> lock(mtx);
    return current_pose_;
}