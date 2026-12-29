#include "slam/point_cloud.hpp"
#include "slam/slam.hpp"

#include "synthetic_scene.hpp"
#include "test_files.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using slam::PointCloud;
using slam::ProcessResult;
using slam::SLAM;
using test_support::Points;

Eigen::Matrix4d rotationAndTranslation(double degrees, double x, double y,
                                       double z) {
    Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
    transform.topLeftCorner<3, 3>() =
        Eigen::AngleAxisd(degrees * 3.14159265358979323846 / 180.0,
                          Eigen::Vector3d::UnitZ())
            .toRotationMatrix();
    transform(0, 3) = x;
    transform(1, 3) = y;
    transform(2, 3) = z;
    return transform;
}

Points gridPoints(int count, float offset) {
    Points points;
    points.reserve(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        points.emplace_back(offset + 0.07f * static_cast<float>(index % 7),
                            offset - 0.05f * static_cast<float>((index / 7) % 5),
                            0.03f * static_cast<float>(index % 11));
    }
    return points;
}

TEST(PointCloudConcurrencyTest, ConcurrentReadsMutationsCopiesAndSaves) {
    test_support::TempDir directory("cloud_concurrency");

    PointCloud shared(gridPoints(300, 0.0f));
    PointCloud other(gridPoints(40, 0.31f));
    const Eigen::Matrix4d transformA = rotationAndTranslation(1.5, 0.01, 0.02, 0.0);
    const Eigen::Matrix4d transformB = rotationAndTranslation(-1.5, -0.01, -0.02, 0.0);

    std::atomic<int> saveFailures{0};
    std::vector<std::thread> threads;

    auto makeWriter = [&](int id) {
        return std::thread([&, id]() {
            for (int iteration = 0; iteration < 20; ++iteration) {
                const Eigen::Matrix4d& transform =
                    ((iteration + id) % 2 == 0) ? transformA : transformB;
                shared.transform(transform);
                shared.merge(other);
                shared.filter(0.15f);
                PointCloud copy(shared);
                copy.filter(0.3f);
                if (id % 2 == 0) {
                    shared = copy;
                }
                const Points snapshot = shared.snapshot();
                EXPECT_FALSE(snapshot.empty());
                for (const auto& point : snapshot) {
                    EXPECT_TRUE(point.allFinite());
                }
            }
        });
    };

    auto makeReader = [&]() {
        return std::thread([&]() {
            for (int iteration = 0; iteration < 40; ++iteration) {
                const Points snapshot = shared.snapshot();
                for (const auto& point : snapshot) {
                    EXPECT_TRUE(point.allFinite());
                }
                PointCloud copy(shared);
                EXPECT_EQ(copy.empty(), copy.size() == 0U);
                EXPECT_LE(copy.size(), 1000U);
                const Points copySnapshot = copy.snapshot();
                for (const auto& point : copySnapshot) {
                    EXPECT_TRUE(point.allFinite());
                }
                copy.filter(0.25f);
            }
        });
    };

    auto makeSaver = [&](int id) {
        return std::thread([&, id]() {
            for (int iteration = 0; iteration < 3; ++iteration) {
                const std::string path = directory.file(
                    "cloud_" + std::to_string(id) + "_" +
                    std::to_string(iteration) + ".pcd");
                if (!shared.saveData(path)) {
                    ++saveFailures;
                }
            }
        });
    };

    for (int index = 0; index < 3; ++index) {
        threads.push_back(makeWriter(index));
    }
    for (int index = 0; index < 2; ++index) {
        threads.push_back(makeReader());
    }
    for (int index = 0; index < 2; ++index) {
        threads.push_back(makeSaver(index));
    }
    for (auto& thread : threads) {
        thread.join();
    }

    EXPECT_EQ(saveFailures.load(), 0);
    for (int id = 0; id < 2; ++id) {
        for (int iteration = 0; iteration < 3; ++iteration) {
            const std::string path = directory.file(
                "cloud_" + std::to_string(id) + "_" +
                std::to_string(iteration) + ".pcd");
            PointCloud loaded;
            EXPECT_TRUE(loaded.loadData(path)) << path;
            EXPECT_FALSE(loaded.empty());
            for (const auto& point : loaded.snapshot()) {
                EXPECT_TRUE(point.allFinite());
            }
        }
    }
}

TEST(PointCloudConcurrencyTest, DefaultConstructedCloudSupportsConcurrentUse) {
    PointCloud shared;
    PointCloud other(gridPoints(25, 0.0f));
    const Eigen::Matrix4d identity = Eigen::Matrix4d::Identity();

    std::vector<std::thread> threads;
    for (int worker = 0; worker < 4; ++worker) {
        threads.emplace_back([&]() {
            for (int iteration = 0; iteration < 50; ++iteration) {
                EXPECT_TRUE(shared.filter(0.2f));
                EXPECT_TRUE(shared.transform(identity));
                shared.merge(other);
                EXPECT_EQ(shared.empty(), shared.size() == 0U);
                const Points snapshot = shared.snapshot();
                for (const auto& point : snapshot) {
                    EXPECT_TRUE(point.allFinite());
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    EXPECT_FALSE(shared.empty());
    EXPECT_LE(shared.size(), 2000U);
}

TEST(PointCloudConcurrencyTest, OppositeOrderMergesDoNotDeadlock) {
    PointCloud first(gridPoints(8, 0.0f));
    PointCloud second(gridPoints(9, 0.11f));
    const Eigen::Matrix4d rotate = rotationAndTranslation(0.2, 0.0, 0.0, 0.0);

    auto worker = [&](PointCloud& target, PointCloud& source) {
        for (int iteration = 0; iteration < 100; ++iteration) {
            target.merge(source);
            target.filter(0.5f);
            target.transform(rotate);
        }
    };

    std::thread a(worker, std::ref(first), std::ref(second));
    std::thread b(worker, std::ref(second), std::ref(first));
    a.join();
    b.join();

    EXPECT_GT(first.size(), 0U);
    EXPECT_GT(second.size(), 0U);
    EXPECT_LT(first.size(), 500U);
    EXPECT_LT(second.size(), 500U);
    for (const auto& point : first.snapshot()) {
        EXPECT_TRUE(point.allFinite());
    }
    for (const auto& point : second.snapshot()) {
        EXPECT_TRUE(point.allFinite());
    }
}

TEST(SlamConcurrencyTest, ConcurrentProcessingGettersAndSavesStayConsistent) {
    test_support::TempDir directory("slam_concurrency");
    const Points world = test_support::makeWorldScene();
    const Points scanPoints = test_support::makeScan(
        world, test_support::makePose(0, 0, 0, 0, 0, 0), 0.0, 11);

    SLAM system(test_support::makeConfig());
    PointCloud scan(scanPoints);
    const ProcessResult initial = system.processPointCloud(scan);
    ASSERT_TRUE(initial.accepted()) << initial.message;
    const std::size_t initialMapPoints = initial.mapPoints;

    constexpr int kProducers = 2;
    constexpr int kIterations = 3;
    constexpr int kExpectedFrames =
        1 + kProducers * kIterations;

    std::mutex resultsMutex;
    std::vector<ProcessResult> results;
    std::atomic<int> saveFailures{0};
    std::vector<std::thread> threads;

    for (int producer = 0; producer < kProducers; ++producer) {
        threads.emplace_back([&, producer]() {
            for (int iteration = 0; iteration < kIterations; ++iteration) {
                const ProcessResult result =
                    system.processPointCloud(scan, 10.0 * producer + iteration);
                std::lock_guard<std::mutex> lock(resultsMutex);
                results.push_back(result);
            }
        });
    }

    threads.emplace_back([&]() {
        for (int iteration = 0; iteration < 30; ++iteration) {
            const auto trajectory = system.getTrajectory();
            for (std::size_t index = 0; index < trajectory.size(); ++index) {
                EXPECT_EQ(trajectory[index].frameId, index);
                EXPECT_TRUE(trajectory[index].pose.matrix().allFinite());
            }
            const slam::Pose pose = system.getCurrentPose();
            EXPECT_TRUE(pose.matrix().allFinite());
            const PointCloud map = system.getMap();
            for (const auto& point : map.snapshot()) {
                EXPECT_TRUE(point.allFinite());
            }
        }
    });

    for (int saver = 0; saver < 2; ++saver) {
        threads.emplace_back([&, saver]() {
            for (int iteration = 0; iteration < 2; ++iteration) {
                const std::string path = directory.file(
                    "map_" + std::to_string(saver) + "_" +
                    std::to_string(iteration) + ".pcd");
                if (!system.saveMap(path)) {
                    ++saveFailures;
                }
            }
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }

    ASSERT_EQ(results.size(), static_cast<std::size_t>(kProducers * kIterations));
    const slam::Pose identity = slam::Pose::Identity();
    for (const auto& result : results) {
        ASSERT_TRUE(result.accepted()) << result.message;
        ASSERT_TRUE(result.fitnessScore.has_value());
        EXPECT_GE(*result.fitnessScore, 0.0);
        EXPECT_LT(test_support::translationError(result.pose, identity), 2e-3);
    }

    const auto trajectory = system.getTrajectory();
    ASSERT_EQ(trajectory.size(), static_cast<std::size_t>(kExpectedFrames));
    std::vector<std::size_t> acceptedFrames;
    for (std::size_t index = 0; index < trajectory.size(); ++index) {
        EXPECT_EQ(trajectory[index].frameId, index);
    }
    for (const auto& result : results) {
        acceptedFrames.push_back(result.frameId);
    }
    std::sort(acceptedFrames.begin(), acceptedFrames.end());
    EXPECT_EQ(acceptedFrames,
              (std::vector<std::size_t>{1, 2, 3, 4, 5, 6}));
    EXPECT_TRUE(system.getCurrentPose().matrix().isApprox(
        trajectory.back().pose.matrix(), 1e-12));
    EXPECT_LE(system.getMap().size(),
              initialMapPoints + initialMapPoints / 4 + 10);

    EXPECT_EQ(saveFailures.load(), 0);
    for (int saver = 0; saver < 2; ++saver) {
        for (int iteration = 0; iteration < 2; ++iteration) {
            const std::string path = directory.file(
                "map_" + std::to_string(saver) + "_" +
                std::to_string(iteration) + ".pcd");
            PointCloud loaded;
            ASSERT_TRUE(loaded.loadData(path)) << path;
            EXPECT_FALSE(loaded.empty());
            for (const auto& point : loaded.snapshot()) {
                EXPECT_TRUE(point.allFinite());
            }
        }
    }
}

TEST(SlamConcurrencyTest, MutatingInputCloudDuringProcessingIsSafe) {
    const Points world = test_support::makeWorldScene();
    PointCloud input(test_support::makeScan(
        world, test_support::makePose(0, 0, 0, 0, 0, 0), 0.0, 12));
    SLAM system(test_support::makeConfig());

    const Eigen::Matrix4d forward = rotationAndTranslation(15.0, 0.05, 0.0, 0.0);
    const Eigen::Matrix4d backward = forward.inverse();
    std::atomic<bool> stop{false};

    std::thread mutator([&]() {
        int iteration = 0;
        while (!stop.load()) {
            input.transform((iteration++ % 2 == 0) ? forward : backward);
        }
    });

    std::size_t accepted = 0;
    for (int iteration = 0; iteration < 8; ++iteration) {
        const ProcessResult result = system.processPointCloud(input);
        if (result.accepted()) {
            EXPECT_EQ(result.frameId, accepted);
            ++accepted;
        } else {
            EXPECT_FALSE(result.message.empty());
        }
    }
    stop.store(true);
    mutator.join();

    const auto trajectory = system.getTrajectory();
    ASSERT_EQ(trajectory.size(), accepted);
    ASSERT_GT(accepted, 0U);
    for (std::size_t index = 0; index < trajectory.size(); ++index) {
        EXPECT_EQ(trajectory[index].frameId, index);
        EXPECT_TRUE(trajectory[index].pose.matrix().allFinite());
    }
    EXPECT_TRUE(system.getCurrentPose().matrix().isApprox(
        trajectory.back().pose.matrix(), 1e-12));
    EXPECT_FALSE(system.getMap().empty());
    for (const auto& point : system.getMap().snapshot()) {
        EXPECT_TRUE(point.allFinite());
    }
}

}  // namespace
