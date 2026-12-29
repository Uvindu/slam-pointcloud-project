#include "slam/slam.hpp"

#include "file_utils.hpp"
#include "pcl_console_guard.hpp"
#include "rigid_transform.hpp"

#include <pcl/common/transforms.h>
#include <pcl/registration/icp.h>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace slam {

namespace {

using PclCloud = pcl::PointCloud<pcl::PointXYZ>;
using PclCloudPtr = PclCloud::Ptr;

constexpr double kFloatRigidTolerance = 1e-3;
constexpr double kSessionRigidTolerance = 1e-6;
constexpr std::size_t kMaxSessionEntries = 1'000'000;

bool failConfig(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

PclCloudPtr toPclCloud(const PointCloud::Points& points) {
    auto cloud = std::make_shared<PclCloud>();
    cloud->points.reserve(points.size());
    for (const auto& point : points) {
        cloud->points.emplace_back(point.x(), point.y(), point.z());
    }
    cloud->width = static_cast<std::uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = true;
    return cloud;
}

// ICP works in single precision and returns a rotation that can drift a few
// ULPs from exact orthonormality. Project it back onto SO(3) before using the
// pose so downstream rigid-transform validation succeeds consistently.
Eigen::Matrix4d projectToRigidTransform(const Eigen::Matrix4f& transform) {
    const Eigen::Matrix3d rotation =
        transform.topLeftCorner<3, 3>().cast<double>();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        rotation, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d u = svd.matrixU();
    const Eigen::Matrix3d v = svd.matrixV();
    Eigen::Matrix3d projected = u * v.transpose();
    if (projected.determinant() < 0.0) {
        u.col(2) *= -1.0;
        projected = u * v.transpose();
    }

    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.topLeftCorner<3, 3>() = projected;
    result.topRightCorner<3, 1>() =
        transform.topRightCorner<3, 1>().cast<double>();
    return result;
}

bool parseUnsigned(const std::string& token, std::size_t& value) {
    if (token.empty()) {
        return false;
    }
    std::size_t parsed = 0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    value = parsed;
    return true;
}

bool parseFiniteDouble(const std::string& token, double& value) {
    if (token.empty()) {
        return false;
    }
    std::istringstream stream(token);
    stream.imbue(std::locale::classic());
    double parsed = 0.0;
    if (!(stream >> parsed)) {
        return false;
    }
    std::string extra;
    if (stream >> extra) {
        return false;
    }
    if (!std::isfinite(parsed)) {
        return false;
    }
    value = parsed;
    return true;
}

bool parseMatrix(std::istringstream& stream, Eigen::Matrix4d& matrix) {
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            std::string token;
            double value = 0.0;
            if (!(stream >> token) || !parseFiniteDouble(token, value)) {
                return false;
            }
            matrix(row, column) = value;
        }
    }
    return true;
}

bool hasOnlyTrailingWhitespace(std::istringstream& stream) {
    std::string extra;
    return !(stream >> extra);
}

struct SessionSnapshot {
    PointCloud map;
    std::vector<TrajectoryEntry> trajectory;
    Pose currentPose = Pose::Identity();
    std::size_t nextFrameId = 0;
};

struct ParsedSession {
    std::vector<TrajectoryEntry> trajectory;
    Pose currentPose = Pose::Identity();
    std::size_t nextFrameId = 0;
};

std::string serializeSession(const SessionSnapshot& snapshot) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10);

    output << "SLAM_SESSION 1\n";
    output << "next_frame_id " << snapshot.nextFrameId << '\n';
    output << "trajectory_count " << snapshot.trajectory.size() << '\n';

    output << "current_pose";
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            output << ' ' << snapshot.currentPose.matrix()(row, column);
        }
    }
    output << '\n';

    for (const auto& entry : snapshot.trajectory) {
        output << "entry " << entry.frameId << ' ';
        if (entry.timestampSeconds.has_value()) {
            output << *entry.timestampSeconds;
        } else {
            output << "none";
        }
        for (int row = 0; row < 4; ++row) {
            for (int column = 0; column < 4; ++column) {
                output << ' ' << entry.pose.matrix()(row, column);
            }
        }
        output << '\n';
    }
    return output.str();
}

bool parseSessionMetadata(std::istream& input, ParsedSession& parsed) {
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(std::move(line));
        if (lines.size() > kMaxSessionEntries + 4) {
            return false;
        }
    }
    if (!input.eof() || lines.size() < 4) {
        return false;
    }
    if (lines[0] != "SLAM_SESSION 1") {
        return false;
    }

    std::size_t nextFrameId = 0;
    {
        std::istringstream stream(lines[1]);
        stream.imbue(std::locale::classic());
        std::string keyword;
        std::string token;
        if (!(stream >> keyword >> token) || keyword != "next_frame_id" ||
            !parseUnsigned(token, nextFrameId) ||
            !hasOnlyTrailingWhitespace(stream)) {
            return false;
        }
    }

    std::size_t entryCount = 0;
    {
        std::istringstream stream(lines[2]);
        stream.imbue(std::locale::classic());
        std::string keyword;
        std::string token;
        if (!(stream >> keyword >> token) || keyword != "trajectory_count" ||
            !parseUnsigned(token, entryCount) ||
            !hasOnlyTrailingWhitespace(stream)) {
            return false;
        }
    }
    if (entryCount > kMaxSessionEntries || lines.size() != entryCount + 4) {
        return false;
    }

    Pose storedPose = Pose::Identity();
    {
        std::istringstream stream(lines[3]);
        stream.imbue(std::locale::classic());
        std::string keyword;
        if (!(stream >> keyword) || keyword != "current_pose") {
            return false;
        }
        Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
        if (!parseMatrix(stream, matrix) || !hasOnlyTrailingWhitespace(stream)) {
            return false;
        }
        if (!detail::isValidRigidTransform(matrix, kSessionRigidTolerance)) {
            return false;
        }
        storedPose.matrix() = matrix;
    }

    if (entryCount != nextFrameId) {
        return false;
    }

    std::vector<TrajectoryEntry> trajectory;
    trajectory.reserve(entryCount);
    for (std::size_t index = 0; index < entryCount; ++index) {
        std::istringstream stream(lines[index + 4]);
        stream.imbue(std::locale::classic());
        std::string keyword;
        std::string frameToken;
        std::string timestampToken;
        if (!(stream >> keyword >> frameToken >> timestampToken) ||
            keyword != "entry") {
            return false;
        }

        std::size_t frameId = 0;
        if (!parseUnsigned(frameToken, frameId) || frameId != index) {
            return false;
        }

        TrajectoryEntry entry;
        entry.frameId = frameId;
        if (timestampToken != "none") {
            double timestamp = 0.0;
            if (!parseFiniteDouble(timestampToken, timestamp)) {
                return false;
            }
            entry.timestampSeconds = timestamp;
        }

        Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
        if (!parseMatrix(stream, matrix) || !hasOnlyTrailingWhitespace(stream)) {
            return false;
        }
        if (!detail::isValidRigidTransform(matrix, kSessionRigidTolerance)) {
            return false;
        }
        entry.pose.matrix() = matrix;
        trajectory.push_back(std::move(entry));
    }

    const Eigen::Matrix4d expectedPose =
        trajectory.empty() ? Eigen::Matrix4d::Identity()
                           : trajectory.back().pose.matrix();
    if ((storedPose.matrix() - expectedPose).cwiseAbs().maxCoeff() > 1e-9) {
        return false;
    }

    parsed.trajectory = std::move(trajectory);
    parsed.currentPose = storedPose;
    parsed.nextFrameId = nextFrameId;
    return true;
}

}  // namespace

bool validateSlamConfig(const SlamConfig& config, std::string* error) {
    if (!std::isfinite(config.voxelSize) || config.voxelSize <= 0.0f) {
        return failConfig(error, "voxelSize must be finite and positive");
    }
    if (!std::isfinite(config.mapVoxelSize) || config.mapVoxelSize <= 0.0f) {
        return failConfig(error, "mapVoxelSize must be finite and positive");
    }
    if (!std::isfinite(config.maxCorrespondenceDistance) ||
        config.maxCorrespondenceDistance <= 0.0) {
        return failConfig(
            error, "maxCorrespondenceDistance must be finite and positive");
    }
    if (config.maxIterations < 1) {
        return failConfig(error, "maxIterations must be at least 1");
    }
    if (!std::isfinite(config.transformationEpsilon) ||
        config.transformationEpsilon < 0.0) {
        return failConfig(error,
                          "transformationEpsilon must be finite and non-negative");
    }
    if (!std::isfinite(config.euclideanFitnessEpsilon) ||
        config.euclideanFitnessEpsilon < 0.0) {
        return failConfig(
            error, "euclideanFitnessEpsilon must be finite and non-negative");
    }
    if (!std::isfinite(config.maxFitnessScore) ||
        config.maxFitnessScore <= 0.0) {
        return failConfig(error, "maxFitnessScore must be finite and positive");
    }
    if (config.minPoints < 3) {
        return failConfig(error, "minPoints must be at least 3");
    }
    if (!std::isfinite(config.maxTranslationStep) ||
        config.maxTranslationStep <= 0.0) {
        return failConfig(error,
                          "maxTranslationStep must be finite and positive");
    }
    if (!std::isfinite(config.maxRotationStepRadians) ||
        config.maxRotationStepRadians <= 0.0 ||
        config.maxRotationStepRadians > 3.14159265358979323846) {
        return failConfig(
            error, "maxRotationStepRadians must be in the range (0, pi]");
    }
    return true;
}

struct SLAM::Impl {
    explicit Impl(const SlamConfig& configuration) : config(configuration) {}

    const SlamConfig config;
    mutable std::mutex mtx;
    PointCloud map;
    std::vector<TrajectoryEntry> trajectory;
    Pose currentPose = Pose::Identity();
    std::size_t nextFrameId = 0;
};

SLAM::SLAM(const SlamConfig& config) {
    std::string error;
    if (!validateSlamConfig(config, &error)) {
        throw std::invalid_argument("Invalid SLAM configuration: " + error);
    }
    impl_ = std::make_unique<Impl>(config);
}

SLAM::~SLAM() = default;

const SlamConfig& SLAM::config() const noexcept {
    return impl_->config;
}

void SLAM::reset() {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->map = PointCloud();
    impl_->trajectory.clear();
    impl_->currentPose = Pose::Identity();
    impl_->nextFrameId = 0;
}

ProcessResult SLAM::processPointCloud(const PointCloud& pointCloud,
                                      std::optional<double> timestampSeconds) {
    // Snapshot external input before locking SLAM state to keep lock ordering
    // simple and to avoid holding the SLAM lock while waiting on another object.
    const PointCloud::Points input = pointCloud.snapshot();

    std::lock_guard<std::mutex> lock(impl_->mtx);
    const SlamConfig& cfg = impl_->config;

    ProcessResult result;
    result.frameId = impl_->nextFrameId;
    result.pose = impl_->currentPose;
    result.inputPoints = input.size();
    result.mapPoints = impl_->map.size();

    auto reject = [&](std::string message) {
        result.status = ProcessStatus::Rejected;
        result.message = std::move(message);
        result.pose = impl_->currentPose;
        result.mapPoints = impl_->map.size();
        return result;
    };

    if (timestampSeconds.has_value() &&
        !std::isfinite(*timestampSeconds)) {
        return reject("timestamp must be finite");
    }

    PointCloud filteredCloud(input);
    if (!filteredCloud.filter(cfg.voxelSize)) {
        return reject("input filtering failed");
    }
    result.filteredPoints = filteredCloud.size();
    if (result.filteredPoints < cfg.minPoints) {
        return reject("not enough finite points after filtering");
    }

    // First valid scan establishes the map at the identity pose.
    if (impl_->map.empty()) {
        PointCloud initialMap(input);
        if (!initialMap.filter(cfg.mapVoxelSize) || initialMap.empty()) {
            return reject("map filtering failed");
        }

        TrajectoryEntry entry;
        entry.frameId = impl_->nextFrameId;
        entry.timestampSeconds = timestampSeconds;
        entry.pose = Pose::Identity();

        std::vector<TrajectoryEntry> newTrajectory = impl_->trajectory;
        newTrajectory.push_back(std::move(entry));

        impl_->map = std::move(initialMap);
        impl_->currentPose = Pose::Identity();
        impl_->trajectory = std::move(newTrajectory);
        ++impl_->nextFrameId;

        result.status = ProcessStatus::Accepted;
        result.message = "initialized map";
        result.pose = impl_->currentPose;
        result.mapPoints = impl_->map.size();
        return result;
    }

    const Eigen::Matrix4d previousPose = impl_->currentPose.matrix();
    PclCloudPtr targetCloud;
    {
        const PointCloud mapCopy = impl_->map;
        targetCloud = toPclCloud(mapCopy.snapshot());
    }
    const PclCloudPtr sourceCloud = toPclCloud(filteredCloud.snapshot());
    if (targetCloud->empty() || sourceCloud->empty()) {
        return reject("registration input is empty");
    }

    const Eigen::Matrix4f initialGuess = previousPose.cast<float>();
    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(sourceCloud);
    icp.setInputTarget(targetCloud);
    icp.setMaximumIterations(cfg.maxIterations);
    icp.setMaxCorrespondenceDistance(cfg.maxCorrespondenceDistance);
    icp.setTransformationEpsilon(cfg.transformationEpsilon);
    icp.setEuclideanFitnessEpsilon(cfg.euclideanFitnessEpsilon);

    Eigen::Matrix4f finalTransform = Eigen::Matrix4f::Identity();
    double fitnessScore = 0.0;
    bool converged = false;
    std::string icpFailure;
    try {
        // Keep the guard scope free of PointCloud/SLAM lock acquisitions so
        // the observed lock order is always object mutex -> PCL console guard.
        detail::PclConsoleGuard quiet;
        PclCloud aligned;
        icp.align(aligned, initialGuess);
        converged = icp.hasConverged();
        if (converged) {
            finalTransform = icp.getFinalTransformation();
            fitnessScore = icp.getFitnessScore(cfg.maxCorrespondenceDistance);
        }
    } catch (const std::exception& exception) {
        icpFailure = std::string("ICP registration failed: ") + exception.what();
    }
    if (!icpFailure.empty()) {
        return reject(icpFailure);
    }
    if (!converged) {
        return reject("ICP did not converge");
    }

    result.fitnessScore = fitnessScore;
    if (!std::isfinite(fitnessScore)) {
        return reject("ICP found no valid correspondences");
    }
    if (fitnessScore > cfg.maxFitnessScore) {
        std::ostringstream message;
        message << "ICP fitness score " << fitnessScore
                << " exceeds maximum " << cfg.maxFitnessScore;
        return reject(message.str());
    }

    if (!finalTransform.allFinite()) {
        return reject("ICP produced a non-finite transform");
    }
    const Eigen::Matrix4d rawCandidate = finalTransform.cast<double>();
    if (!detail::isValidRigidTransform(rawCandidate, kFloatRigidTolerance)) {
        return reject("ICP produced an invalid rigid transform");
    }
    const Eigen::Matrix4d candidateMatrix =
        projectToRigidTransform(finalTransform);
    if (!detail::isValidRigidTransform(candidateMatrix,
                                       kSessionRigidTolerance)) {
        return reject("ICP produced an invalid rigid transform");
    }

    const Eigen::Matrix4d delta = previousPose.inverse() * candidateMatrix;
    if (!delta.allFinite()) {
        return reject("could not evaluate pose change");
    }
    const double translationStep = delta.topRightCorner<3, 1>().norm();
    const double rotationStep =
        Eigen::AngleAxisd(delta.topLeftCorner<3, 3>()).angle();
    if (translationStep > cfg.maxTranslationStep) {
        std::ostringstream message;
        message << "pose translation step " << translationStep
                << " m exceeds maximum " << cfg.maxTranslationStep << " m";
        return reject(message.str());
    }
    if (rotationStep > cfg.maxRotationStepRadians) {
        std::ostringstream message;
        message << "pose rotation step " << rotationStep
                << " rad exceeds maximum " << cfg.maxRotationStepRadians
                << " rad";
        return reject(message.str());
    }

    PointCloud worldScan = filteredCloud;
    if (!worldScan.transform(candidateMatrix)) {
        return reject("could not transform scan into the world frame");
    }

    PointCloud newMap = impl_->map;
    newMap.merge(worldScan);
    if (!newMap.filter(cfg.mapVoxelSize)) {
        return reject("map filtering failed");
    }

    Pose candidatePose = Pose::Identity();
    candidatePose.matrix() = candidateMatrix;

    TrajectoryEntry entry;
    entry.frameId = impl_->nextFrameId;
    entry.timestampSeconds = timestampSeconds;
    entry.pose = candidatePose;

    std::vector<TrajectoryEntry> newTrajectory = impl_->trajectory;
    newTrajectory.push_back(std::move(entry));

    // Commit point: all operations above are prepared without altering state.
    impl_->map = std::move(newMap);
    impl_->currentPose = candidatePose;
    impl_->trajectory = std::move(newTrajectory);
    ++impl_->nextFrameId;

    result.status = ProcessStatus::Accepted;
    result.message = "tracked";
    result.pose = impl_->currentPose;
    result.mapPoints = impl_->map.size();
    return result;
}

bool SLAM::saveMap(const std::string& filename) const {
    PointCloud mapCopy;
    {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        mapCopy = impl_->map;
    }
    if (mapCopy.empty()) {
        return false;
    }
    return mapCopy.saveData(filename);
}

bool SLAM::loadMap(const std::string& filename) {
    PointCloud loadedMap;
    if (!loadedMap.loadData(filename)) {
        return false;
    }

    const PointCloud::Points mapPoints = loadedMap.snapshot();
    if (mapPoints.empty()) {
        return false;
    }
    for (const auto& point : mapPoints) {
        if (!point.allFinite()) {
            return false;
        }
    }

    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->map = std::move(loadedMap);
    impl_->trajectory.clear();
    impl_->currentPose = Pose::Identity();
    impl_->nextFrameId = 0;
    return true;
}

bool SLAM::saveSession(const std::string& directory) const {
    if (directory.empty()) {
        return false;
    }
    std::filesystem::path target(directory);
    while (target.filename().empty()) {
        if (!target.has_parent_path() || target == target.root_path()) {
            return false;
        }
        target = target.parent_path();
    }
    if (target.empty()) {
        return false;
    }

    SessionSnapshot snapshot;
    {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (impl_->map.empty()) {
            return false;
        }
        snapshot.map = impl_->map;
        snapshot.trajectory = impl_->trajectory;
        snapshot.currentPose = impl_->currentPose;
        snapshot.nextFrameId = impl_->nextFrameId;
    }

    std::error_code ec;
    const bool targetExists = std::filesystem::exists(target, ec);
    if (ec) {
        return false;
    }
    if (targetExists) {
        if (!std::filesystem::is_directory(target, ec) || ec) {
            return false;
        }
        if (!std::filesystem::is_empty(target, ec) || ec) {
            return false;
        }
    }

    const std::filesystem::path staging(
        detail::makeTemporarySiblingPath(target.string()));
    if (!std::filesystem::create_directory(staging, ec) || ec) {
        return false;
    }

    auto cleanupStaging = [&staging]() {
        std::error_code cleanupError;
        std::filesystem::remove_all(staging, cleanupError);
    };

    const std::string metadata = serializeSession(snapshot);
    if (!snapshot.map.saveData((staging / "map.pcd").string()) ||
        !detail::writeTextFile((staging / "session.txt").string(), metadata)) {
        cleanupStaging();
        return false;
    }

    if (targetExists) {
        std::error_code removeError;
        std::filesystem::remove(target, removeError);
        if (removeError) {
            cleanupStaging();
            return false;
        }
    }

    std::error_code renameError;
    std::filesystem::rename(staging, target, renameError);
    if (renameError) {
        cleanupStaging();
        if (targetExists) {
            std::error_code restoreError;
            std::filesystem::create_directory(target, restoreError);
        }
        return false;
    }
    return true;
}

bool SLAM::loadSession(const std::string& directory) {
    if (directory.empty()) {
        return false;
    }
    const std::filesystem::path source(directory);
    std::error_code ec;
    if (!std::filesystem::is_directory(source, ec) || ec) {
        return false;
    }

    std::ifstream metadataFile(source / "session.txt", std::ios::binary);
    if (!metadataFile) {
        return false;
    }
    ParsedSession parsed;
    if (!parseSessionMetadata(metadataFile, parsed)) {
        return false;
    }

    PointCloud loadedMap;
    if (!loadedMap.loadData((source / "map.pcd").string())) {
        return false;
    }
    const PointCloud::Points mapPoints = loadedMap.snapshot();
    if (mapPoints.empty()) {
        return false;
    }
    for (const auto& point : mapPoints) {
        if (!point.allFinite()) {
            return false;
        }
    }

    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->map = std::move(loadedMap);
    impl_->trajectory = std::move(parsed.trajectory);
    impl_->currentPose = parsed.currentPose;
    impl_->nextFrameId = parsed.nextFrameId;
    return true;
}

std::vector<TrajectoryEntry> SLAM::getTrajectory() const {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->trajectory;
}

Pose SLAM::getCurrentPose() const {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->currentPose;
}

PointCloud SLAM::getMap() const {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->map;
}

}  // namespace slam
