#include "slam/point_cloud.hpp"

#include "test_files.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using slam::PointCloud;
using Points = PointCloud::Points;

bool pointsNear(const Points& actual, const Points& expected, float tolerance) {
    if (actual.size() != expected.size()) {
        return false;
    }
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if ((actual[index] - expected[index]).norm() > tolerance) {
            return false;
        }
    }
    return true;
}

bool containsPointNear(const Points& points, const Eigen::Vector3f& expected,
                       float tolerance) {
    return std::any_of(points.begin(), points.end(), [&](const auto& point) {
        return (point - expected).norm() <= tolerance;
    });
}

Eigen::Matrix4d translationMatrix(double x, double y, double z) {
    Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
    matrix(0, 3) = x;
    matrix(1, 3) = y;
    matrix(2, 3) = z;
    return matrix;
}

Eigen::Matrix4d rotationZMatrix(double degrees) {
    Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
    matrix.topLeftCorner<3, 3>() =
        Eigen::AngleAxisd(degrees * 3.14159265358979323846 / 180.0,
                          Eigen::Vector3d::UnitZ())
            .toRotationMatrix();
    return matrix;
}

TEST(PointCloudTest, DefaultAndPointConstruction) {
    PointCloud empty;
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(empty.size(), 0U);
    EXPECT_TRUE(empty.snapshot().empty());

    const Points input = {{1.0f, 2.0f, 3.0f}, {-4.0f, 5.5f, 6.0f}};
    PointCloud cloud(input);
    EXPECT_FALSE(cloud.empty());
    EXPECT_EQ(cloud.size(), 2U);
    EXPECT_TRUE(pointsNear(cloud.snapshot(), input, 0.0f));

    Points movedInput = {{7.0f, 8.0f, 9.0f}};
    PointCloud movedCloud(std::move(movedInput));
    EXPECT_EQ(movedCloud.size(), 1U);
    EXPECT_EQ(movedCloud.snapshot()[0], Eigen::Vector3f(7.0f, 8.0f, 9.0f));
}

TEST(PointCloudTest, PcdRoundTripPreservesPoints) {
    test_support::TempDir directory("pcd_roundtrip");
    const std::string path = directory.file("cloud.pcd");

    const Points input = {{1.25f, -2.5f, 3.75f}, {0.0f, 0.125f, -8.0f},
                          {42.0f, 1.0f, 0.5f}};
    PointCloud cloud(input);
    ASSERT_TRUE(cloud.saveData(path));

    std::size_t fileCount = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory.path())) {
        EXPECT_EQ(entry.path().filename().string().find(".tmp-"),
                  std::string::npos);
        ++fileCount;
    }
    EXPECT_EQ(fileCount, 1U);

    PointCloud loaded;
    ASSERT_TRUE(loaded.loadData(path));
    EXPECT_EQ(loaded.size(), input.size());
    EXPECT_TRUE(pointsNear(loaded.snapshot(), input, 0.0f));
}

TEST(PointCloudTest, LoadsAsciiPcdWithExtraFieldsAndComments) {
    test_support::TempDir directory("ascii_pcd");
    const std::string path = directory.file("ascii.pcd");
    ASSERT_TRUE(test_support::writeText(
        path,
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS intensity x y z\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        "WIDTH 2\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        "POINTS 2\n"
        "DATA ascii\n"
        "\n"
        "7 +1.5 -2.25 3.0\n"
        "9 -4.0 5.5 6.125\n"));

    PointCloud cloud;
    ASSERT_TRUE(cloud.loadData(path));
    const Points expected = {{1.5f, -2.25f, 3.0f}, {-4.0f, 5.5f, 6.125f}};
    EXPECT_TRUE(pointsNear(cloud.snapshot(), expected, 0.0f));
}

TEST(PointCloudTest, LoadsBinaryPcdWithReorderedFields) {
    test_support::TempDir directory("reordered_binary_pcd");
    const std::string path = directory.file("reordered.pcd");
    {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(output.good());
        output << "# .PCD v0.7 - Point Cloud Data file format\n"
               << "VERSION 0.7\n"
               << "FIELDS z intensity x y\n"
               << "SIZE 4 4 4 4\n"
               << "TYPE F F F F\n"
               << "COUNT 1 1 1 1\n"
               << "WIDTH 2\n"
               << "HEIGHT 1\n"
               << "POINTS 2\n"
               << "DATA binary\n";
        const float data[] = {
            2.5f, 99.0f, 1.25f, -3.5f,
            -4.0f, 12.0f, 5.5f, 6.0f,
        };
        output.write(reinterpret_cast<const char*>(data),
                     static_cast<std::streamsize>(sizeof(data)));
        ASSERT_TRUE(output.good());
    }

    PointCloud cloud;
    ASSERT_TRUE(cloud.loadData(path));
    const Points expected = {{1.25f, -3.5f, 2.5f}, {5.5f, 6.0f, -4.0f}};
    EXPECT_TRUE(pointsNear(cloud.snapshot(), expected, 0.0f));
}

TEST(PointCloudTest, RejectsUnsupportedAndMalformedHeaders) {
    test_support::TempDir directory("bad_pcd_headers");
    PointCloud cloud(Points{{1.0f, 2.0f, 3.0f}});

    const std::string compressed = directory.file("compressed.pcd");
    ASSERT_TRUE(test_support::writeText(
        compressed,
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH 1\n"
        "HEIGHT 1\n"
        "POINTS 1\n"
        "DATA binary_compressed\n"));
    EXPECT_FALSE(cloud.loadData(compressed));
    EXPECT_EQ(cloud.size(), 1U);

    const std::string missingCoordinate = directory.file("missing_z.pcd");
    ASSERT_TRUE(test_support::writeText(
        missingCoordinate,
        "VERSION 0.7\n"
        "FIELDS x y\n"
        "SIZE 4 4\n"
        "TYPE F F\n"
        "COUNT 1 1\n"
        "WIDTH 1\n"
        "HEIGHT 1\n"
        "POINTS 1\n"
        "DATA ascii\n"
        "1 2\n"));
    EXPECT_FALSE(cloud.loadData(missingCoordinate));
    EXPECT_EQ(cloud.size(), 1U);

    const std::string mismatchedCount = directory.file("mismatch.pcd");
    ASSERT_TRUE(test_support::writeText(
        mismatchedCount,
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH 2\n"
        "HEIGHT 1\n"
        "POINTS 3\n"
        "DATA ascii\n"
        "1 2 3\n4 5 6\n"));
    EXPECT_FALSE(cloud.loadData(mismatchedCount));
    EXPECT_EQ(cloud.size(), 1U);
}

TEST(PointCloudTest, SavingEmptyCloudFailsCleanly) {
    test_support::TempDir directory("empty_save");
    PointCloud empty;
    EXPECT_FALSE(empty.saveData(directory.file("empty.pcd")));
    EXPECT_FALSE(std::filesystem::exists(directory.file("empty.pcd")));
}

TEST(PointCloudTest, FailedLoadPreservesExistingPoints) {
    test_support::TempDir directory("failed_load");
    const Points original = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
    PointCloud cloud(original);

    EXPECT_FALSE(cloud.loadData(directory.file("missing.pcd")));
    EXPECT_TRUE(pointsNear(cloud.snapshot(), original, 0.0f));

    const std::string corrupt = directory.file("corrupt.pcd");
    ASSERT_TRUE(test_support::writeText(corrupt, "this is not a PCD file\n"));
    EXPECT_FALSE(cloud.loadData(corrupt));
    EXPECT_TRUE(pointsNear(cloud.snapshot(), original, 0.0f));

    const std::string emptyPath = directory.file("empty_file.pcd");
    ASSERT_TRUE(test_support::writeText(emptyPath, ""));
    EXPECT_FALSE(cloud.loadData(emptyPath));
    EXPECT_TRUE(pointsNear(cloud.snapshot(), original, 0.0f));

    EXPECT_FALSE(cloud.loadData(""));
}

TEST(PointCloudTest, TruncatedBinaryPcdIsRejectedWithoutMutation) {
    test_support::TempDir directory("truncated");
    const std::string path = directory.file("truncated.pcd");
    Points points;
    for (int index = 0; index < 100; ++index) {
        points.emplace_back(static_cast<float>(index), 1.0f, -2.0f);
    }
    PointCloud source(points);
    ASSERT_TRUE(source.saveData(path));
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 100);

    PointCloud cloud(points);
    EXPECT_FALSE(cloud.loadData(path));
    EXPECT_TRUE(pointsNear(cloud.snapshot(), points, 0.0f));
}

TEST(PointCloudTest, SaveFailureDoesNotLeaveTemporaryFiles) {
    test_support::TempDir directory("save_failure");
    PointCloud cloud(Points{{1.0f, 2.0f, 3.0f}});

    EXPECT_FALSE(cloud.saveData(""));
    EXPECT_FALSE(cloud.saveData(directory.file("missing/cloud.pcd")));

    const std::string targetDirectory = directory.file("target.pcd");
    ASSERT_TRUE(std::filesystem::create_directory(targetDirectory));
    EXPECT_FALSE(cloud.saveData(targetDirectory));
    EXPECT_TRUE(std::filesystem::is_directory(targetDirectory));

    std::size_t entries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory.path())) {
        EXPECT_EQ(entry.path().filename().string().find(".tmp-"),
                  std::string::npos);
        ++entries;
    }
    EXPECT_EQ(entries, 1U);
}

TEST(PointCloudTest, VoxelFilterMergesKnownVoxels) {
    PointCloud cloud(Points{{0.01f, 0.02f, 0.03f},
                            {0.03f, 0.02f, 0.03f},
                            {0.70f, 0.02f, 0.03f}});
    ASSERT_TRUE(cloud.filter(0.5f));
    ASSERT_EQ(cloud.size(), 2U);
    const Points filtered = cloud.snapshot();
    EXPECT_TRUE(containsPointNear(filtered, {0.02f, 0.02f, 0.03f}, 1e-6f));
    EXPECT_TRUE(containsPointNear(filtered, {0.70f, 0.02f, 0.03f}, 1e-6f));
}

TEST(PointCloudTest, LargeVoxelCollapsesCloudToCentroid) {
    const Points input = {{0.0f, 0.0f, 0.0f},
                          {1.0f, 2.0f, 3.0f},
                          {2.0f, 4.0f, 6.0f},
                          {3.0f, 6.0f, 9.0f}};
    PointCloud cloud(input);
    ASSERT_TRUE(cloud.filter(1000.0f));
    ASSERT_EQ(cloud.size(), 1U);
    EXPECT_TRUE(containsPointNear(cloud.snapshot(), {1.5f, 3.0f, 4.5f}, 1e-4f));
}

TEST(PointCloudTest, FilterDropsNonFinitePoints) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    PointCloud cloud(Points{{0.2f, 0.2f, 0.2f},
                            {nan, 0.0f, 0.0f},
                            {0.0f, inf, 0.0f},
                            {0.0f, 0.0f, -inf},
                            {0.3f, 0.2f, 0.2f}});
    ASSERT_TRUE(cloud.filter(0.5f));
    EXPECT_EQ(cloud.size(), 1U);
    EXPECT_TRUE(cloud.snapshot()[0].allFinite());
}

TEST(PointCloudTest, FilterHandlesEmptyAndAllInvalidClouds) {
    PointCloud empty;
    EXPECT_TRUE(empty.filter(0.1f));
    EXPECT_TRUE(empty.empty());

    const float nan = std::numeric_limits<float>::quiet_NaN();
    PointCloud invalid(Points{{nan, nan, nan}});
    EXPECT_TRUE(invalid.filter(0.1f));
    EXPECT_TRUE(invalid.empty());
}

TEST(PointCloudTest, InvalidVoxelSizesLeaveCloudUnchanged) {
    const Points original = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const float voxel : {0.0f, -0.5f, nan, inf, -inf}) {
        PointCloud cloud(original);
        EXPECT_FALSE(cloud.filter(voxel));
        EXPECT_TRUE(pointsNear(cloud.snapshot(), original, 0.0f));
    }
}

TEST(PointCloudTest, TooSmallVoxelGridLeavesCloudUnchanged) {
    const Points original = {{0.0f, 0.0f, 0.0f}, {1000.0f, 0.0f, 0.0f}};
    PointCloud cloud(original);
    EXPECT_FALSE(cloud.filter(1e-9f));
    EXPECT_TRUE(pointsNear(cloud.snapshot(), original, 0.0f));
}

TEST(PointCloudTest, TransformAppliesRigidMotions) {
    PointCloud cloud(Points{{1.0f, 0.0f, 0.0f}});

    Eigen::Matrix4d transform = rotationZMatrix(90.0);
    transform(0, 3) = 2.0;
    transform(1, 3) = 3.0;
    transform(2, 3) = -1.0;
    ASSERT_TRUE(cloud.transform(transform));
    EXPECT_TRUE(containsPointNear(cloud.snapshot(), {2.0f, 4.0f, -1.0f}, 1e-5f));

    ASSERT_TRUE(cloud.transform(Eigen::Matrix4d::Identity()));
    EXPECT_TRUE(containsPointNear(cloud.snapshot(), {2.0f, 4.0f, -1.0f}, 1e-5f));
}

TEST(PointCloudTest, TransformCompositionMatchesSequentialApplication) {
    const Points input = {{0.25f, -0.5f, 1.5f}, {2.0f, 3.0f, -1.0f}};
    Eigen::Matrix4d first = rotationZMatrix(30.0);
    first(0, 3) = 0.5;
    first(1, 3) = -0.25;
    Eigen::Matrix4d second = rotationZMatrix(-50.0);
    second(1, 3) = 0.75;
    second(2, 3) = 1.25;

    PointCloud sequential(input);
    ASSERT_TRUE(sequential.transform(first));
    ASSERT_TRUE(sequential.transform(second));

    PointCloud combined(input);
    ASSERT_TRUE(combined.transform(second * first));

    EXPECT_TRUE(pointsNear(sequential.snapshot(), combined.snapshot(), 1e-4f));
}

TEST(PointCloudTest, TransformRejectsInvalidMatricesWithoutMutation) {
    const Points original = {{1.0f, 2.0f, 3.0f}, {-4.0f, 5.0f, 6.0f}};
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::vector<Eigen::Matrix4d> invalid;
    Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
    matrix(0, 0) = 2.0;  // scale
    invalid.push_back(matrix);

    matrix = Eigen::Matrix4d::Identity();
    matrix(0, 0) = -1.0;  // reflection
    invalid.push_back(matrix);

    matrix = Eigen::Matrix4d::Identity();
    matrix(1, 0) = 0.25;  // shear
    invalid.push_back(matrix);

    matrix = Eigen::Matrix4d::Identity();
    matrix(3, 2) = 1.0;  // not homogeneous
    invalid.push_back(matrix);

    matrix = Eigen::Matrix4d::Identity();
    matrix(0, 3) = nan;
    invalid.push_back(matrix);

    invalid.push_back(Eigen::Matrix4d::Zero());

    for (const auto& candidate : invalid) {
        PointCloud cloud(original);
        EXPECT_FALSE(cloud.transform(candidate));
        EXPECT_TRUE(pointsNear(cloud.snapshot(), original, 0.0f));

        PointCloud floatCloud(original);
        EXPECT_FALSE(floatCloud.transform(candidate.cast<float>().cast<double>()));
        EXPECT_TRUE(pointsNear(floatCloud.snapshot(), original, 0.0f));
    }
}

TEST(PointCloudTest, TransformEmptyCloudSucceeds) {
    PointCloud cloud;
    EXPECT_TRUE(cloud.transform(Eigen::Matrix4d::Identity()));
    EXPECT_TRUE(cloud.empty());
}

TEST(PointCloudTest, MergeCombinesIndependentClouds) {
    PointCloud target(Points{{1.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}});
    PointCloud other(Points{{3.0f, 0.0f, 0.0f}});

    target.merge(other);
    EXPECT_EQ(target.size(), 3U);
    EXPECT_EQ(other.size(), 1U);
    EXPECT_TRUE(containsPointNear(target.snapshot(), {3.0f, 0.0f, 0.0f}, 0.0f));

    target.merge(target);
    EXPECT_EQ(target.size(), 3U);

    other.filter(100.0f);
    EXPECT_EQ(target.size(), 3U);

    PointCloud copy = target;
    copy.merge(other);
    EXPECT_EQ(target.size(), 3U);
    EXPECT_EQ(other.size(), 1U);

    PointCloud empty;
    empty.merge(target);
    EXPECT_EQ(empty.size(), target.size());
}

TEST(PointCloudTest, SnapshotIsIndependentOfLaterMutations) {
    const Points original = {{0.1f, 0.1f, 0.1f}, {1.0f, 2.0f, 3.0f}};
    PointCloud cloud(original);
    const Points snapshot = cloud.snapshot();

    ASSERT_TRUE(cloud.transform(translationMatrix(5.0f, 0.0f, 0.0f)));
    ASSERT_TRUE(cloud.filter(0.5f));
    PointCloud extra(Points{{9.0f, 9.0f, 9.0f}});
    cloud.merge(extra);
    cloud = PointCloud();

    EXPECT_TRUE(pointsNear(snapshot, original, 0.0f));
}

TEST(PointCloudTest, CopyAndMoveSemanticsKeepObjectsUsable) {
    const Points first = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
    const Points second = {{7.0f, 8.0f, 9.0f}};

    PointCloud source(first);
    PointCloud copy(source);
    EXPECT_TRUE(pointsNear(copy.snapshot(), first, 0.0f));

    PointCloud assigned(second);
    assigned = source;
    EXPECT_TRUE(pointsNear(assigned.snapshot(), first, 0.0f));

    PointCloud* sourcePointer = &source;
    source = *sourcePointer;
    EXPECT_TRUE(pointsNear(source.snapshot(), first, 0.0f));

    PointCloud moved(std::move(source));
    EXPECT_TRUE(pointsNear(moved.snapshot(), first, 0.0f));
    EXPECT_TRUE(source.empty());
    EXPECT_EQ(source.size(), 0U);
    EXPECT_TRUE(source.snapshot().empty());
    EXPECT_TRUE(source.filter(0.5f));
    EXPECT_TRUE(source.transform(Eigen::Matrix4d::Identity()));
    source.merge(moved);
    EXPECT_TRUE(pointsNear(source.snapshot(), first, 0.0f));

    PointCloud emptySource;
    source = std::move(emptySource);
    EXPECT_TRUE(source.empty());
    EXPECT_TRUE(source.snapshot().empty());
    EXPECT_TRUE(source.filter(0.5f));

    PointCloud movedAssigned(second);
    PointCloud moveSource(first);
    movedAssigned = std::move(moveSource);
    EXPECT_TRUE(pointsNear(movedAssigned.snapshot(), first, 0.0f));
    EXPECT_TRUE(moveSource.empty());

    PointCloud movePointerTarget(first);
    PointCloud* movePointer = &movePointerTarget;
    movePointerTarget = std::move(*movePointer);
    EXPECT_TRUE(pointsNear(movePointerTarget.snapshot(), first, 0.0f));

    PointCloud copyOfMovedFrom(moveSource);
    EXPECT_TRUE(copyOfMovedFrom.empty());
    copyOfMovedFrom = movedAssigned;
    EXPECT_TRUE(pointsNear(copyOfMovedFrom.snapshot(), first, 0.0f));
}

TEST(PointCloudTest, MovedFromCloudCanBeReusedAndSaved) {
    test_support::TempDir directory("moved_from");
    PointCloud cloud(Points{{1.0f, 2.0f, 3.0f}});
    PointCloud destination(std::move(cloud));

    EXPECT_TRUE(cloud.empty());
    cloud = destination;
    ASSERT_FALSE(cloud.empty());
    const std::string path = directory.file("reused.pcd");
    EXPECT_TRUE(cloud.saveData(path));

    PointCloud reloaded;
    ASSERT_TRUE(reloaded.loadData(path));
    EXPECT_TRUE(pointsNear(reloaded.snapshot(), destination.snapshot(), 0.0f));
}

}  // namespace
