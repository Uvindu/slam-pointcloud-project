#include "slam/point_cloud.hpp"
#include "slam/slam.hpp"

#include "synthetic_scene.hpp"
#include "test_files.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using slam::PointCloud;
using slam::Pose;
using slam::ProcessResult;
using slam::ProcessStatus;
using slam::SLAM;
using slam::SlamConfig;
using slam::TrajectoryEntry;
using test_support::Points;

struct StateSnapshot {
    Points map;
    std::vector<TrajectoryEntry> trajectory;
    Pose pose = Pose::Identity();
};

StateSnapshot captureState(const SLAM& system) {
    StateSnapshot state;
    state.map = system.getMap().snapshot();
    state.trajectory = system.getTrajectory();
    state.pose = system.getCurrentPose();
    return state;
}

void expectSameState(const StateSnapshot& before, const StateSnapshot& after) {
    ASSERT_EQ(before.map.size(), after.map.size());
    for (std::size_t index = 0; index < before.map.size(); ++index) {
        EXPECT_EQ(before.map[index], after.map[index]);
    }
    ASSERT_EQ(before.trajectory.size(), after.trajectory.size());
    for (std::size_t index = 0; index < before.trajectory.size(); ++index) {
        EXPECT_EQ(before.trajectory[index].frameId,
                  after.trajectory[index].frameId);
        EXPECT_EQ(before.trajectory[index].timestampSeconds,
                  after.trajectory[index].timestampSeconds);
        EXPECT_TRUE(before.trajectory[index].pose.matrix().isApprox(
            after.trajectory[index].pose.matrix(), 0.0));
    }
    EXPECT_TRUE(before.pose.matrix().isApprox(after.pose.matrix(), 0.0));
}

std::string readText(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream content;
    content << input.rdbuf();
    return content.str();
}

double nearestWorldDistance(const Eigen::Vector3f& point,
                            const Points& world) {
    const Eigen::Vector3d target = point.cast<double>();
    double bestSquared = std::numeric_limits<double>::infinity();
    for (const auto& worldPoint : world) {
        const double squared =
            (worldPoint.cast<double>() - target).squaredNorm();
        if (squared < bestSquared) {
            bestSquared = squared;
            if (bestSquared == 0.0) {
                break;
            }
        }
    }
    return std::sqrt(bestSquared);
}

class TrackingTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        world = test_support::makeWorldScene();
        groundTruth = test_support::makeTrajectory();
        scans.clear();
        for (std::size_t index = 0; index < groundTruth.size(); ++index) {
            scans.push_back(test_support::makeScan(
                world, groundTruth[index], 0.0,
                static_cast<std::uint32_t>(100 + index)));
        }
    }

    inline static Points world;
    inline static std::vector<Pose> groundTruth;
    inline static std::vector<Points> scans;
};

TEST(SlamConfigTest, DefaultsAreValid) {
    std::string error = "unchanged";
    const SlamConfig config;
    EXPECT_TRUE(slam::validateSlamConfig(config, &error));
    EXPECT_EQ(error, "unchanged");
    EXPECT_NO_THROW(SLAM system(config));
}

TEST(SlamConfigTest, InvalidValuesAreRejectedWithReasons) {
    struct Case {
        const char* name;
        void (*mutate)(SlamConfig&);
    };
    const std::vector<Case> cases = {
        {"voxel zero", [](SlamConfig& c) { c.voxelSize = 0.0f; }},
        {"voxel negative", [](SlamConfig& c) { c.voxelSize = -0.1f; }},
        {"voxel nan",
         [](SlamConfig& c) {
             c.voxelSize = std::numeric_limits<float>::quiet_NaN();
         }},
        {"map voxel invalid", [](SlamConfig& c) { c.mapVoxelSize = 0.0f; }},
        {"max correspondence invalid",
         [](SlamConfig& c) { c.maxCorrespondenceDistance = 0.0; }},
        {"iterations zero", [](SlamConfig& c) { c.maxIterations = 0; }},
        {"negative transformation epsilon",
         [](SlamConfig& c) { c.transformationEpsilon = -1e-6; }},
        {"negative fitness epsilon",
         [](SlamConfig& c) { c.euclideanFitnessEpsilon = -1e-6; }},
        {"max fitness zero", [](SlamConfig& c) { c.maxFitnessScore = 0.0; }},
        {"max fitness inf",
         [](SlamConfig& c) {
             c.maxFitnessScore = std::numeric_limits<double>::infinity();
         }},
        {"min points too small", [](SlamConfig& c) { c.minPoints = 2; }},
        {"translation step zero",
         [](SlamConfig& c) { c.maxTranslationStep = 0.0; }},
        {"rotation step zero",
         [](SlamConfig& c) { c.maxRotationStepRadians = 0.0; }},
        {"rotation step above pi",
         [](SlamConfig& c) { c.maxRotationStepRadians = 3.15; }},
    };

    for (const auto& testCase : cases) {
        SlamConfig config;
        testCase.mutate(config);
        std::string error;
        EXPECT_FALSE(slam::validateSlamConfig(config, &error))
            << testCase.name;
        EXPECT_FALSE(error.empty()) << testCase.name;
        EXPECT_THROW(SLAM system(config), std::invalid_argument)
            << testCase.name;
    }
}

TEST_F(TrackingTest, PreconditionsProduceEnoughSyntheticPoints) {
    ASSERT_GT(world.size(), 1000U);
    for (std::size_t index = 0; index < scans.size(); ++index) {
        EXPECT_GT(scans[index].size(), 200U) << "scan " << index;
    }
}

TEST_F(TrackingTest, FirstValidScanInitializesMapAtIdentity) {
    std::string error;
    const SlamConfig config = test_support::makeConfig();
    ASSERT_TRUE(slam::validateSlamConfig(config, &error)) << error;
    SLAM system(config);

    PointCloud scan(scans[0]);
    const ProcessResult result = system.processPointCloud(scan, 12.5);
    ASSERT_TRUE(result.accepted()) << result.message;
    EXPECT_EQ(result.message, "initialized map");
    EXPECT_EQ(result.status, ProcessStatus::Accepted);
    EXPECT_EQ(result.frameId, 0U);
    EXPECT_EQ(result.inputPoints, scans[0].size());
    EXPECT_GT(result.filteredPoints, 0U);
    EXPECT_FALSE(result.fitnessScore.has_value());
    EXPECT_TRUE(result.pose.matrix().isApprox(Eigen::Matrix4d::Identity(), 0.0));
    EXPECT_GT(result.mapPoints, 0U);
    EXPECT_EQ(result.mapPoints, system.getMap().size());

    const std::vector<TrajectoryEntry> trajectory = system.getTrajectory();
    ASSERT_EQ(trajectory.size(), 1U);
    EXPECT_EQ(trajectory[0].frameId, 0U);
    ASSERT_TRUE(trajectory[0].timestampSeconds.has_value());
    EXPECT_DOUBLE_EQ(*trajectory[0].timestampSeconds, 12.5);
    EXPECT_TRUE(
        trajectory[0].pose.matrix().isApprox(Eigen::Matrix4d::Identity(), 0.0));
    EXPECT_TRUE(system.getCurrentPose().matrix().isApprox(
        Eigen::Matrix4d::Identity(), 0.0));

    for (const auto& point : system.getMap().snapshot()) {
        EXPECT_TRUE(point.allFinite());
    }

    const PointCloud mapCopy = system.getMap();
    EXPECT_EQ(mapCopy.size(), system.getMap().size());
}

TEST_F(TrackingTest, InvalidInitialScansDoNotInitializeState) {
    SLAM system(test_support::makeConfig());

    auto expectEmptyState = [&]() {
        EXPECT_TRUE(system.getMap().empty());
        EXPECT_TRUE(system.getTrajectory().empty());
        EXPECT_TRUE(system.getCurrentPose().matrix().isApprox(
            Eigen::Matrix4d::Identity(), 0.0));
    };

    PointCloud empty;
    ProcessResult result = system.processPointCloud(empty);
    EXPECT_EQ(result.status, ProcessStatus::Rejected);
    EXPECT_EQ(result.frameId, 0U);
    EXPECT_FALSE(result.message.empty());
    expectEmptyState();

    const float nan = std::numeric_limits<float>::quiet_NaN();
    PointCloud nonFinite(Points(100, Eigen::Vector3f(nan, 0.0f, 0.0f)));
    result = system.processPointCloud(nonFinite);
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, 0U);
    expectEmptyState();

    PointCloud tooSmall(scans[0]);
    ASSERT_TRUE(tooSmall.filter(0.5f));
    SlamConfig largeMinimum = test_support::makeConfig();
    largeMinimum.minPoints = tooSmall.size() + 1;
    SLAM strictSystem(largeMinimum);
    result = strictSystem.processPointCloud(tooSmall);
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, 0U);
    EXPECT_TRUE(strictSystem.getMap().empty());
    EXPECT_TRUE(strictSystem.getTrajectory().empty());

    PointCloud first(scans[0]);
    result = system.processPointCloud(
        first, std::numeric_limits<double>::quiet_NaN());
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, 0U);
    expectEmptyState();

    result = system.processPointCloud(first, 1.0);
    ASSERT_TRUE(result.accepted()) << result.message;
    EXPECT_EQ(result.frameId, 0U);
    EXPECT_EQ(system.getTrajectory().size(), 1U);
}

TEST_F(TrackingTest, RepeatedStationaryScansDoNotDriftOrGrowMap) {
    SLAM system(test_support::makeConfig());
    PointCloud scan(scans[0]);

    const ProcessResult first = system.processPointCloud(scan);
    ASSERT_TRUE(first.accepted()) << first.message;
    const std::size_t initialMapPoints = first.mapPoints;

    constexpr int kRepeats = 6;
    for (int iteration = 0; iteration < kRepeats; ++iteration) {
        const ProcessResult result = system.processPointCloud(scan, 1.0 + iteration);
        ASSERT_TRUE(result.accepted()) << result.message;
        EXPECT_EQ(result.frameId, static_cast<std::size_t>(iteration + 1));
        EXPECT_LT(test_support::translationError(
                      result.pose, test_support::makePose(0, 0, 0, 0, 0, 0)),
                  2e-3);
        EXPECT_LT(test_support::rotationErrorRadians(
                      result.pose, test_support::makePose(0, 0, 0, 0, 0, 0)),
                  2e-3);
        ASSERT_TRUE(result.fitnessScore.has_value());
        EXPECT_GE(*result.fitnessScore, 0.0);
    }

    const std::vector<TrajectoryEntry> trajectory = system.getTrajectory();
    ASSERT_EQ(trajectory.size(), static_cast<std::size_t>(kRepeats + 1));
    for (std::size_t index = 0; index < trajectory.size(); ++index) {
        EXPECT_EQ(trajectory[index].frameId, index);
    }
    EXPECT_FALSE(trajectory[0].timestampSeconds.has_value());
    ASSERT_TRUE(trajectory[1].timestampSeconds.has_value());
    EXPECT_DOUBLE_EQ(*trajectory[1].timestampSeconds, 1.0);

    // Repeated registration of the same scan can split voxels along the moving
    // grid boundary by a small amount, but growth must remain bounded.
    EXPECT_LE(system.getMap().size(), initialMapPoints + initialMapPoints / 4 + 10);
    EXPECT_GE(system.getMap().size(), initialMapPoints / 2);
}

TEST_F(TrackingTest, KnownTrajectoryIsRecoveredWithinTolerance) {
    SLAM system(test_support::makeConfig());
    std::vector<Pose> estimated;
    double squaredErrorSum = 0.0;
    double maxTranslationError = 0.0;
    double maxRotationError = 0.0;

    for (std::size_t index = 0; index < scans.size(); ++index) {
        PointCloud scan(scans[index]);
        const ProcessResult result =
            system.processPointCloud(scan, 10.0 + 0.1 * index);
        ASSERT_TRUE(result.accepted())
            << "frame " << index << ": " << result.message;
        ASSERT_EQ(result.frameId, index);
        if (index == 0) {
            EXPECT_FALSE(result.fitnessScore.has_value());
        } else {
            ASSERT_TRUE(result.fitnessScore.has_value());
            EXPECT_GE(*result.fitnessScore, 0.0);
        }
        EXPECT_NEAR(result.inputPoints, scans[index].size(), 0.0);
        EXPECT_GT(result.filteredPoints, 0U);
        EXPECT_EQ(result.mapPoints, system.getMap().size());

        const double translation =
            test_support::translationError(result.pose, groundTruth[index]);
        const double rotation = test_support::rotationErrorRadians(
            result.pose, groundTruth[index]);
        maxTranslationError = std::max(maxTranslationError, translation);
        maxRotationError = std::max(maxRotationError, rotation);
        squaredErrorSum += translation * translation;
        estimated.push_back(result.pose);
    }

    const std::vector<TrajectoryEntry> trajectory = system.getTrajectory();
    ASSERT_EQ(trajectory.size(), scans.size());
    for (std::size_t index = 0; index < trajectory.size(); ++index) {
        EXPECT_EQ(trajectory[index].frameId, index);
        ASSERT_TRUE(trajectory[index].timestampSeconds.has_value());
        EXPECT_DOUBLE_EQ(*trajectory[index].timestampSeconds,
                         10.0 + 0.1 * index);
        EXPECT_TRUE(trajectory[index].pose.matrix().isApprox(
            estimated[index].matrix(), 1e-12));
    }
    EXPECT_TRUE(system.getCurrentPose().matrix().isApprox(
        estimated.back().matrix(), 1e-12));

    const double ateRmse = std::sqrt(squaredErrorSum / scans.size());
    EXPECT_LE(maxTranslationError, 0.02);
    EXPECT_LE(maxRotationError, test_support::radians(1.0));
    EXPECT_LE(ateRmse, 0.02);

    const Points mapPoints = system.getMap().snapshot();
    ASSERT_FALSE(mapPoints.empty());
    std::vector<double> distances;
    distances.reserve(mapPoints.size());
    for (const auto& point : mapPoints) {
        ASSERT_TRUE(point.allFinite());
        distances.push_back(nearestWorldDistance(point, world));
    }
    std::sort(distances.begin(), distances.end());
    const std::size_t percentileIndex =
        static_cast<std::size_t>(0.95 * (distances.size() - 1));
    EXPECT_LE(distances[percentileIndex], 0.15);
    EXPECT_LE(distances.back(), 0.30);
}

TEST_F(TrackingTest, NoisySequenceDegradesWithinLooserTolerance) {
    SlamConfig config = test_support::makeConfig();
    config.maxFitnessScore = 0.01;
    SLAM system(config);

    constexpr double kNoiseSigma = 0.005;
    double maxTranslationError = 0.0;
    double maxRotationError = 0.0;
    for (std::size_t index = 0; index < groundTruth.size(); ++index) {
        const Points noisyScan =
            test_support::makeScan(world, groundTruth[index], kNoiseSigma,
                                   static_cast<std::uint32_t>(500 + index));
        PointCloud scan(noisyScan);
        const ProcessResult result = system.processPointCloud(scan);
        ASSERT_TRUE(result.accepted())
            << "frame " << index << ": " << result.message;
        maxTranslationError =
            std::max(maxTranslationError,
                     test_support::translationError(result.pose,
                                                    groundTruth[index]));
        maxRotationError =
            std::max(maxRotationError,
                     test_support::rotationErrorRadians(result.pose,
                                                        groundTruth[index]));
    }
    EXPECT_EQ(system.getTrajectory().size(), groundTruth.size());
    EXPECT_LE(maxTranslationError, 0.05);
    EXPECT_LE(maxRotationError, test_support::radians(3.0));
}

TEST_F(TrackingTest, MapVoxelSizeControlsMapDensity) {
    PointCloud scan(scans[0]);

    SlamConfig fineConfig = test_support::makeConfig();
    fineConfig.mapVoxelSize = 0.05f;
    SLAM fine(fineConfig);
    ASSERT_TRUE(fine.processPointCloud(scan).accepted());

    SlamConfig coarseConfig = test_support::makeConfig();
    coarseConfig.mapVoxelSize = 0.25f;
    SLAM coarse(coarseConfig);
    const ProcessResult coarseResult = coarse.processPointCloud(scan);
    ASSERT_TRUE(coarseResult.accepted()) << coarseResult.message;

    EXPECT_LT(coarse.getMap().size(), fine.getMap().size());
    EXPECT_GT(coarse.getMap().size(), 0U);
    EXPECT_EQ(coarseResult.mapPoints, coarse.getMap().size());
    for (const auto& point : coarse.getMap().snapshot()) {
        EXPECT_TRUE(point.allFinite());
    }
}

TEST_F(TrackingTest, RejectedScansLeaveStateUnchangedAndDoNotConsumeFrameId) {
    SLAM system(test_support::makeConfig());
    PointCloud first(scans[0]);
    PointCloud second(scans[1]);
    ASSERT_TRUE(system.processPointCloud(first).accepted());
    ASSERT_TRUE(system.processPointCloud(second).accepted());

    const std::size_t nextFrame = system.getTrajectory().size();
    const StateSnapshot before = captureState(system);

    PointCloud empty;
    ProcessResult result = system.processPointCloud(empty);
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, nextFrame);
    expectSameState(before, captureState(system));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    PointCloud invalid(Points(100, Eigen::Vector3f(0.0f, nan, 0.0f)));
    result = system.processPointCloud(invalid);
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, nextFrame);
    expectSameState(before, captureState(system));

    PointCloud third(scans[2]);
    result = system.processPointCloud(
        third, std::numeric_limits<double>::quiet_NaN());
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, nextFrame);
    expectSameState(before, captureState(system));

    Points displaced = scans[2];
    for (auto& point : displaced) {
        point += Eigen::Vector3f(20.0f, 0.0f, 0.0f);
    }
    PointCloud wrongPlace(displaced);
    result = system.processPointCloud(wrongPlace);
    EXPECT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, nextFrame);
    EXPECT_EQ(result.pose.matrix(), before.pose.matrix());
    expectSameState(before, captureState(system));

    result = system.processPointCloud(third);
    ASSERT_TRUE(result.accepted()) << result.message;
    EXPECT_EQ(result.frameId, nextFrame);
    EXPECT_EQ(system.getTrajectory().size(), nextFrame + 1);
    EXPECT_EQ(system.getTrajectory().back().frameId, nextFrame);
}

TEST_F(TrackingTest, FitnessThresholdRejectionIsAtomic) {
    SlamConfig config = test_support::makeConfig();
    config.maxFitnessScore = 1e-14;
    SLAM system(config);

    PointCloud first(scans[0]);
    ASSERT_TRUE(system.processPointCloud(first).accepted());
    const StateSnapshot before = captureState(system);

    const Points noisy =
        test_support::makeScan(world, groundTruth[1], 0.003, 77);
    PointCloud second(noisy);
    const ProcessResult result = system.processPointCloud(second);
    ASSERT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, 1U);
    EXPECT_NE(result.message.find("fitness"), std::string::npos)
        << result.message;
    ASSERT_TRUE(result.fitnessScore.has_value());
    EXPECT_GT(*result.fitnessScore, config.maxFitnessScore);
    expectSameState(before, captureState(system));
}

TEST_F(TrackingTest, MotionGateRejectionIsAtomic) {
    SlamConfig config = test_support::makeConfig();
    config.maxTranslationStep = 0.02;
    config.maxRotationStepRadians = test_support::radians(1.0);
    SLAM system(config);

    PointCloud first(scans[0]);
    ASSERT_TRUE(system.processPointCloud(first).accepted());
    const StateSnapshot before = captureState(system);

    PointCloud second(scans[1]);
    const ProcessResult result = system.processPointCloud(second);
    ASSERT_FALSE(result.accepted());
    EXPECT_EQ(result.frameId, 1U);
    ASSERT_TRUE(result.fitnessScore.has_value());
    EXPECT_NE(result.message.find("exceeds maximum"), std::string::npos)
        << result.message;
    expectSameState(before, captureState(system));
}

TEST_F(TrackingTest, ResetClearsMapPoseTrajectoryAndFrames) {
    SLAM system(test_support::makeConfig());
    PointCloud first(scans[0]);
    PointCloud second(scans[1]);
    ASSERT_TRUE(system.processPointCloud(first).accepted());
    ASSERT_TRUE(system.processPointCloud(second).accepted());
    ASSERT_FALSE(system.getMap().empty());
    ASSERT_EQ(system.getTrajectory().size(), 2U);

    system.reset();
    EXPECT_TRUE(system.getMap().empty());
    EXPECT_TRUE(system.getTrajectory().empty());
    EXPECT_TRUE(system.getCurrentPose().matrix().isApprox(
        Eigen::Matrix4d::Identity(), 0.0));

    const ProcessResult result = system.processPointCloud(first);
    ASSERT_TRUE(result.accepted()) << result.message;
    EXPECT_EQ(result.frameId, 0U);
    EXPECT_TRUE(result.message == "initialized map");
    EXPECT_EQ(system.getTrajectory().size(), 1U);
}

TEST_F(TrackingTest, MapSaveLoadAndFailureSemantics) {
    test_support::TempDir directory("maps");
    SLAM source(test_support::makeConfig());
    PointCloud empty;
    EXPECT_FALSE(source.saveMap(directory.file("empty_map.pcd")));
    EXPECT_FALSE(std::filesystem::exists(directory.file("empty_map.pcd")));

    for (std::size_t index = 0; index < 3; ++index) {
        PointCloud scan(scans[index]);
        ASSERT_TRUE(source.processPointCloud(scan).accepted());
    }
    const Points sourceMap = source.getMap().snapshot();
    const std::string mapPath = directory.file("saved_map.pcd");
    ASSERT_TRUE(source.saveMap(mapPath));

    PointCloud directlyLoaded;
    ASSERT_TRUE(directlyLoaded.loadData(mapPath));
    ASSERT_EQ(directlyLoaded.size(), sourceMap.size());
    for (std::size_t index = 0; index < sourceMap.size(); ++index) {
        EXPECT_EQ(directlyLoaded.snapshot()[index], sourceMap[index]);
    }

    const StateSnapshot preserved = captureState(source);
    EXPECT_FALSE(source.loadMap(directory.file("missing.pcd")));
    expectSameState(preserved, captureState(source));
    const std::string corrupt = directory.file("corrupt.pcd");
    ASSERT_TRUE(test_support::writeText(corrupt, "not a pcd\n"));
    EXPECT_FALSE(source.loadMap(corrupt));
    expectSameState(preserved, captureState(source));
    EXPECT_FALSE(source.saveMap(directory.file("missing_dir/map.pcd")));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    PointCloud nonFiniteMap(Points{{nan, 0.0f, 0.0f}, {1.0f, 2.0f, 3.0f}});
    const std::string nonFiniteMapPath = directory.file("nonfinite_map.pcd");
    ASSERT_TRUE(nonFiniteMap.saveData(nonFiniteMapPath));
    EXPECT_FALSE(source.loadMap(nonFiniteMapPath));
    expectSameState(preserved, captureState(source));

    SLAM restored(test_support::makeConfig());
    PointCloud other(scans[2]);
    ASSERT_TRUE(restored.processPointCloud(other).accepted());
    ASSERT_TRUE(restored.loadMap(mapPath));
    EXPECT_TRUE(restored.getTrajectory().empty());
    EXPECT_TRUE(restored.getCurrentPose().matrix().isApprox(
        Eigen::Matrix4d::Identity(), 0.0));
    const Points restoredMap = restored.getMap().snapshot();
    ASSERT_EQ(restoredMap.size(), sourceMap.size());
    for (std::size_t index = 0; index < sourceMap.size(); ++index) {
        EXPECT_EQ(restoredMap[index], sourceMap[index]);
    }

    PointCloud scanAtOrigin(scans[0]);
    const ProcessResult result =
        restored.processPointCloud(scanAtOrigin, 20.0);
    ASSERT_TRUE(result.accepted()) << result.message;
    EXPECT_EQ(result.frameId, 0U);
    EXPECT_LT(test_support::translationError(
                  result.pose, test_support::makePose(0, 0, 0, 0, 0, 0)),
              0.01);
    EXPECT_EQ(restored.getTrajectory().size(), 1U);
}

TEST_F(TrackingTest, SessionRoundTripRestoresStateAndContinuesTracking) {
    test_support::TempDir directory("session_roundtrip");
    SLAM source(test_support::makeConfig());

    std::vector<std::optional<double>> timestamps = {100.25, std::nullopt,
                                                     100.75};
    for (std::size_t index = 0; index < 3; ++index) {
        PointCloud scan(scans[index]);
        ASSERT_TRUE(source.processPointCloud(scan, timestamps[index]).accepted());
    }

    const StateSnapshot before = captureState(source);
    const std::string sessionPath = directory.file("session");
    ASSERT_TRUE(source.saveSession(sessionPath));
    EXPECT_TRUE(std::filesystem::is_regular_file(
        std::filesystem::path(sessionPath) / "map.pcd"));
    EXPECT_TRUE(std::filesystem::is_regular_file(
        std::filesystem::path(sessionPath) / "session.txt"));

    SLAM resumed(test_support::makeConfig());
    ASSERT_TRUE(resumed.loadSession(sessionPath));
    const StateSnapshot restored = captureState(resumed);
    expectSameState(before, restored);

    PointCloud nextScan(scans[3]);
    const ProcessResult result = resumed.processPointCloud(
        nextScan, 101.0);
    ASSERT_TRUE(result.accepted()) << result.message;
    EXPECT_EQ(result.frameId, 3U);
    EXPECT_LT(test_support::translationError(result.pose, groundTruth[3]),
              0.02);
    EXPECT_EQ(resumed.getTrajectory().size(), 4U);
    EXPECT_EQ(resumed.getTrajectory().back().frameId, 3U);
}

TEST_F(TrackingTest, EmptySessionIsNotSavedAndExistingDestinationRulesApply) {
    test_support::TempDir directory("session_destination");
    SLAM emptySystem(test_support::makeConfig());
    EXPECT_FALSE(emptySystem.saveSession(directory.file("empty")));
    EXPECT_FALSE(std::filesystem::exists(directory.file("empty")));

    SLAM source(test_support::makeConfig());
    PointCloud scan(scans[0]);
    ASSERT_TRUE(source.processPointCloud(scan).accepted());

    const std::string filePath = directory.file("a_file");
    ASSERT_TRUE(test_support::writeText(filePath, "content"));
    EXPECT_FALSE(source.saveSession(filePath));

    const std::string nonEmpty = directory.file("nonempty");
    ASSERT_TRUE(std::filesystem::create_directory(nonEmpty));
    ASSERT_TRUE(test_support::writeText(
        std::filesystem::path(nonEmpty) / "keep.txt", "keep"));
    EXPECT_FALSE(source.saveSession(nonEmpty));
    EXPECT_TRUE(std::filesystem::exists(
        std::filesystem::path(nonEmpty) / "keep.txt"));

    const std::string emptyDirectory = directory.file("empty_dir");
    ASSERT_TRUE(std::filesystem::create_directory(emptyDirectory));
    EXPECT_TRUE(source.saveSession(emptyDirectory));
    EXPECT_TRUE(std::filesystem::exists(
        std::filesystem::path(emptyDirectory) / "session.txt"));

    const std::string trailingSlashDirectory =
        directory.file("trailing_slash") + "/";
    EXPECT_TRUE(source.saveSession(trailingSlashDirectory));
    EXPECT_TRUE(std::filesystem::is_regular_file(
        std::filesystem::path(trailingSlashDirectory) / "map.pcd"));
    EXPECT_TRUE(std::filesystem::is_regular_file(
        std::filesystem::path(trailingSlashDirectory) / "session.txt"));

    EXPECT_FALSE(source.saveSession(""));
    const std::string missingParent =
        (std::filesystem::path(directory.file("missing_parent")) / "session")
            .string();
    EXPECT_FALSE(source.saveSession(missingParent));
}

TEST_F(TrackingTest, InvalidSessionsDoNotModifyExistingState) {
    test_support::TempDir directory("invalid_sessions");
    SLAM source(test_support::makeConfig());
    for (std::size_t index = 0; index < 2; ++index) {
        PointCloud scan(scans[index]);
        ASSERT_TRUE(source.processPointCloud(scan).accepted());
    }
    const StateSnapshot sourceState = captureState(source);
    const std::string goodSession = directory.file("good");
    ASSERT_TRUE(source.saveSession(goodSession));

    SLAM target(test_support::makeConfig());
    PointCloud targetScan(scans[0]);
    ASSERT_TRUE(target.processPointCloud(targetScan).accepted());
    const StateSnapshot before = captureState(target);

    auto makeCopy = [&](const std::string& name) {
        const std::filesystem::path copyPath =
            directory.path() / name;
        std::filesystem::copy(std::filesystem::path(goodSession), copyPath,
                              std::filesystem::copy_options::recursive);
        return copyPath;
    };

    EXPECT_FALSE(target.loadSession(directory.file("does_not_exist")));
    expectSameState(before, captureState(target));

    EXPECT_FALSE(target.loadSession(""));
    expectSameState(before, captureState(target));

    {
        const auto path = makeCopy("missing_metadata");
        std::filesystem::remove(path / "session.txt");
        EXPECT_FALSE(target.loadSession(path.string()));
        expectSameState(before, captureState(target));
    }
    {
        const auto path = makeCopy("missing_map");
        std::filesystem::remove(path / "map.pcd");
        EXPECT_FALSE(target.loadSession(path.string()));
        expectSameState(before, captureState(target));
    }
    {
        const auto path = makeCopy("corrupt_map");
        ASSERT_TRUE(test_support::writeText(path / "map.pcd", "garbage"));
        EXPECT_FALSE(target.loadSession(path.string()));
        expectSameState(before, captureState(target));
    }
    {
        const auto path = makeCopy("nonfinite_map");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        PointCloud nonFiniteMap(Points{{nan, 0.0f, 0.0f}, {1.0f, 2.0f, 3.0f}});
        ASSERT_TRUE(nonFiniteMap.saveData((path / "map.pcd").string()));
        EXPECT_FALSE(target.loadSession(path.string()));
        expectSameState(before, captureState(target));
    }

    const std::string validMetadata =
        readText(std::filesystem::path(goodSession) / "session.txt");
    ASSERT_FALSE(validMetadata.empty());

    const std::vector<std::pair<std::string, std::string>> corruptions = {
        {"bad_version",
         "SLAM_SESSION 2\nnext_frame_id 0\ntrajectory_count 0\n"
         "current_pose 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"},
        {"wrong_count",
         "SLAM_SESSION 1\nnext_frame_id 2\ntrajectory_count 1\n"
         "current_pose 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"},
        {"frame_gap",
         "SLAM_SESSION 1\nnext_frame_id 1\ntrajectory_count 1\n"
         "current_pose 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"
         "entry 5 none 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"},
        {"non_rigid_pose",
         "SLAM_SESSION 1\nnext_frame_id 1\ntrajectory_count 1\n"
         "current_pose 2 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"
         "entry 0 none 2 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"},
        {"mismatched_current_pose",
         "SLAM_SESSION 1\nnext_frame_id 1\ntrajectory_count 1\n"
         "current_pose 1 0 0 1 0 1 0 0 0 0 1 0 0 0 0 1\n"
         "entry 0 none 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"},
        {"non_finite_timestamp",
         "SLAM_SESSION 1\nnext_frame_id 1\ntrajectory_count 1\n"
         "current_pose 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"
         "entry 0 nan 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"},
        {"extra_line", validMetadata + "extra\n"},
        {"truncated_matrix",
         "SLAM_SESSION 1\nnext_frame_id 1\ntrajectory_count 1\n"
         "current_pose 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"
         "entry 0 none 1 0 0 0 0 1 0\n"},
    };

    for (const auto& [name, metadata] : corruptions) {
        const auto path = makeCopy(name);
        ASSERT_TRUE(test_support::writeText(path / "session.txt", metadata));
        EXPECT_FALSE(target.loadSession(path.string())) << name;
        expectSameState(before, captureState(target));
    }

    // A valid load still works after every failure.
    ASSERT_TRUE(target.loadSession(goodSession));
    const StateSnapshot reloaded = captureState(target);
    expectSameState(sourceState, reloaded);
}

}  // namespace
