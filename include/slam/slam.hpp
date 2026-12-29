#pragma once

#include "slam/point_cloud.hpp"

#include <Eigen/Geometry>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace slam {

/// Rigid world-from-sensor transform (T_world_sensor).
using Pose = Eigen::Isometry3d;

struct SlamConfig {
    /// Voxel size used to filter incoming scans, in metres.
    float voxelSize = 0.05f;

    /// Voxel size used for the accumulated world map, in metres.
    float mapVoxelSize = 0.05f;

    /// Maximum source-to-target correspondence distance passed to ICP.
    double maxCorrespondenceDistance = 0.5;

    /// Maximum number of ICP iterations per scan.
    int maxIterations = 50;

    /// ICP convergence threshold on the incremental transform.
    double transformationEpsilon = 1e-8;

    /// ICP convergence threshold on the mean squared correspondence error.
    double euclideanFitnessEpsilon = 1e-6;

    /**
     * Maximum accepted ICP fitness score (mean squared distance, in m^2) for
     * correspondences within maxCorrespondenceDistance. Lower is better.
     */
    double maxFitnessScore = 0.01;

    /// Minimum number of points required after filtering an incoming scan.
    std::size_t minPoints = 10;

    /// Reject an ICP result that moves further than this from the prior pose.
    double maxTranslationStep = 0.5;

    /// Reject an ICP result that rotates further than this from the prior pose.
    double maxRotationStepRadians = 0.35;
};

/// Validate configuration values. On failure, writes a reason when error is set.
bool validateSlamConfig(const SlamConfig& config, std::string* error = nullptr);

struct TrajectoryEntry {
    std::size_t frameId = 0;
    std::optional<double> timestampSeconds;
    Pose pose = Pose::Identity();
};

enum class ProcessStatus {
    Accepted,
    Rejected,
};

struct ProcessResult {
    ProcessStatus status = ProcessStatus::Rejected;
    std::string message;

    /**
     * Frame index for an accepted scan. For a rejected scan this is the next
     * available index, which is not consumed.
     */
    std::size_t frameId = 0;

    /// Estimated pose on acceptance, or the unchanged current pose on rejection.
    Pose pose = Pose::Identity();

    /// ICP fitness score, present once ICP was run.
    std::optional<double> fitnessScore;

    std::size_t inputPoints = 0;
    std::size_t filteredPoints = 0;
    std::size_t mapPoints = 0;

    bool accepted() const noexcept { return status == ProcessStatus::Accepted; }
};

/**
 * @brief ICP scan registration, trajectory tracking, and an incremental map.
 *
 * Incoming scans are expressed in the sensor frame. Accepted scans are
 * registered against the world-frame map, transformed by their estimated pose,
 * merged into the map, and recorded in the trajectory. Rejected scans leave the
 * map, pose, trajectory, and frame counter unchanged.
 *
 * Processing calls are serialized. Getters and save operations are safe to call
 * concurrently with processing. Map-only loading resets tracking; use session
 * persistence to resume with the saved pose and trajectory.
 *
 * This class provides odometry and mapping. It does not implement loop closure,
 * relocalization, or global drift correction.
 */
class SLAM {
public:
    explicit SLAM(const SlamConfig& config = SlamConfig{});
    ~SLAM();

    SLAM(const SLAM&) = delete;
    SLAM& operator=(const SLAM&) = delete;
    SLAM(SLAM&&) = delete;
    SLAM& operator=(SLAM&&) = delete;

    const SlamConfig& config() const noexcept;

    /// Clear the map, trajectory, pose, and frame counter.
    void reset();

    /**
     * @brief Process one scan in the sensor frame.
     *
     * The first valid scan initializes the map at identity pose. Later scans
     * are registered with ICP starting from the current pose.
     */
    ProcessResult processPointCloud(
        const PointCloud& pointCloud,
        std::optional<double> timestampSeconds = std::nullopt);

    /// Save the world-frame map as a binary PCD file.
    bool saveMap(const std::string& filename) const;

    /**
     * @brief Replace the map from a PCD file and reset tracking state.
     *
     * The next scan will be registered against this map starting from identity
     * pose. Existing state is preserved if loading fails.
     */
    bool loadMap(const std::string& filename);

    /**
     * @brief Save map, trajectory, and tracking state into a new directory.
     *
     * The destination must not exist or must be an empty directory. On success
     * it contains map.pcd and session.txt.
     */
    bool saveSession(const std::string& directory) const;

    /**
     * @brief Load a directory written by saveSession().
     *
     * The session is fully validated before any state is replaced. Loading
     * failure leaves the current map, trajectory, and pose unchanged.
     */
    bool loadSession(const std::string& directory);

    std::vector<TrajectoryEntry> getTrajectory() const;
    Pose getCurrentPose() const;
    PointCloud getMap() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slam
