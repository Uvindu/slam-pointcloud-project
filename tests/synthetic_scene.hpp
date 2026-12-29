#pragma once

#include "slam/point_cloud.hpp"
#include "slam/slam.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace test_support {

using Points = slam::PointCloud::Points;
using Pose = slam::Pose;

inline double radians(double degrees) {
    return degrees * 3.14159265358979323846 / 180.0;
}

inline Pose makePose(double x, double y, double z, double rollDegrees,
                     double pitchDegrees, double yawDegrees) {
    Pose pose = Pose::Identity();
    const Eigen::AngleAxisd roll(radians(rollDegrees), Eigen::Vector3d::UnitX());
    const Eigen::AngleAxisd pitch(radians(pitchDegrees),
                                  Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd yaw(radians(yawDegrees), Eigen::Vector3d::UnitZ());
    pose.linear() = (yaw * pitch * roll).toRotationMatrix();
    pose.translation() = Eigen::Vector3d(x, y, z);
    return pose;
}

inline void addBox(Points& points, const Eigen::Vector3d& center,
                   const Eigen::Vector3d& halfExtents, double yawDegrees,
                   double spacing) {
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(radians(yawDegrees), Eigen::Vector3d::UnitZ())
            .toRotationMatrix();

    auto addFace = [&](int fixedAxis, double fixedValue, int axisA, int axisB) {
        const double halfA = halfExtents[axisA];
        const double halfB = halfExtents[axisB];
        const int countA =
            std::max(1, static_cast<int>(std::lround(2.0 * halfA / spacing)));
        const int countB =
            std::max(1, static_cast<int>(std::lround(2.0 * halfB / spacing)));
        for (int i = 0; i <= countA; ++i) {
            for (int j = 0; j <= countB; ++j) {
                Eigen::Vector3d local = Eigen::Vector3d::Zero();
                local[fixedAxis] = fixedValue;
                local[axisA] = -halfA + 2.0 * halfA * i / countA;
                local[axisB] = -halfB + 2.0 * halfB * j / countB;
                const Eigen::Vector3d world = rotation * local + center;
                points.emplace_back(static_cast<float>(world.x()),
                                    static_cast<float>(world.y()),
                                    static_cast<float>(world.z()));
            }
        }
    };

    for (int axis = 0; axis < 3; ++axis) {
        const int axisA = (axis + 1) % 3;
        const int axisB = (axis + 2) % 3;
        addFace(axis, halfExtents[axis], axisA, axisB);
        addFace(axis, -halfExtents[axis], axisA, axisB);
    }
}

/// Asymmetric arrangement of dense rotated boxes around the origin.
inline Points makeWorldScene() {
    Points world;
    addBox(world, {1.6, 0.0, 0.8}, {0.55, 0.85, 0.75}, 12.0, 0.08);
    addBox(world, {0.0, 1.6, 0.7}, {0.9, 0.35, 0.65}, -18.0, 0.08);
    addBox(world, {0.2, -1.5, 0.85}, {0.85, 0.45, 0.8}, 22.0, 0.08);
    addBox(world, {-0.9, 0.1, 0.45}, {0.3, 0.4, 0.45}, 40.0, 0.08);
    addBox(world, {2.8, 1.8, 1.0}, {0.45, 0.65, 1.0}, 30.0, 0.08);
    return world;
}

/// Sample the world points visible in a forward-looking sensor frustum.
inline Points makeScan(const Points& world, const Pose& worldFromSensor,
                       double noiseSigma = 0.0, std::uint32_t noiseSeed = 1) {
    const Eigen::Matrix4d sensorFromWorld =
        worldFromSensor.inverse().matrix();
    constexpr double kMinRadius = 0.5;
    constexpr double kMaxRadius = 4.2;
    constexpr double kMinCosHalfFov = 0.42261826174;  // cos(65 degrees)

    std::mt19937 generator(noiseSeed);
    // libstdc++ asserts on a zero standard deviation even when the
    // distribution is never sampled.
    std::normal_distribution<double> noise(0.0,
                                           noiseSigma > 0.0 ? noiseSigma : 1.0);

    Points scan;
    for (const auto& worldPoint : world) {
        const Eigen::Vector4d homogeneous(worldPoint.x(), worldPoint.y(),
                                          worldPoint.z(), 1.0);
        const Eigen::Vector3d local =
            (sensorFromWorld * homogeneous).head<3>();
        const double distance = local.norm();
        if (distance < kMinRadius || distance > kMaxRadius ||
            local.x() / distance < kMinCosHalfFov) {
            continue;
        }
        Eigen::Vector3d noisy = local;
        if (noiseSigma > 0.0) {
            noisy += Eigen::Vector3d(noise(generator), noise(generator),
                                     noise(generator));
        }
        scan.emplace_back(static_cast<float>(noisy.x()),
                          static_cast<float>(noisy.y()),
                          static_cast<float>(noisy.z()));
    }
    return scan;
}

inline std::vector<Pose> makeTrajectory() {
    return {
        makePose(0.00, 0.00, 0.00, 0.0, 0.0, 0.0),
        makePose(0.10, 0.02, 0.00, 0.0, 1.0, 4.0),
        makePose(0.18, 0.06, 0.01, 1.0, 0.0, 8.0),
        makePose(0.22, 0.14, 0.02, 0.0, 1.0, 5.0),
        makePose(0.30, 0.20, 0.00, -1.0, 0.0, -1.0),
    };
}

inline slam::SlamConfig makeConfig() {
    slam::SlamConfig config;
    config.voxelSize = 0.06f;
    config.mapVoxelSize = 0.06f;
    config.maxCorrespondenceDistance = 0.4;
    config.maxIterations = 60;
    config.maxFitnessScore = 0.005;
    config.minPoints = 50;
    config.maxTranslationStep = 0.5;
    config.maxRotationStepRadians = 0.35;
    return config;
}

inline double translationError(const Pose& estimate, const Pose& truth) {
    return (estimate.translation() - truth.translation()).norm();
}

inline double rotationErrorRadians(const Pose& estimate, const Pose& truth) {
    const Eigen::Matrix3d difference =
        estimate.linear().transpose() * truth.linear();
    return Eigen::AngleAxisd(difference).angle();
}

}  // namespace test_support
