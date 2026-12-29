#include "slam/point_cloud.hpp"

#include "file_utils.hpp"
#include "pcd_io.hpp"
#include "rigid_transform.hpp"

#include <pcl/common/common.h>
#include <pcl/common/transforms.h>
#include <pcl/exceptions.h>
#include <pcl/filters/voxel_grid.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <mutex>
#include <system_error>
#include <utility>

namespace slam {

namespace {

using PclCloud = pcl::PointCloud<pcl::PointXYZ>;
using PclCloudPtr = PclCloud::Ptr;

constexpr double kRigidTolerance = 1e-6;

bool isFinitePoint(const pcl::PointXYZ& point) {
    return std::isfinite(point.x) && std::isfinite(point.y) &&
           std::isfinite(point.z);
}

PclCloudPtr toPclCloud(const PointCloud::Points& points) {
    auto cloud = std::make_shared<PclCloud>();
    cloud->points.reserve(points.size());
    bool dense = true;
    for (const auto& point : points) {
        if (!point.allFinite()) {
            dense = false;
        }
        cloud->points.emplace_back(point.x(), point.y(), point.z());
    }
    cloud->width = static_cast<std::uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = dense;
    return cloud;
}

PointCloud::Points toPoints(const PclCloud& cloud) {
    PointCloud::Points points;
    points.reserve(cloud.size());
    for (const auto& point : cloud.points) {
        points.emplace_back(point.x, point.y, point.z);
    }
    return points;
}

bool saveCloudAtomically(const std::string& filePath,
                         const PointCloud::Points& points) {
    if (filePath.empty() || points.empty()) {
        return false;
    }
    const std::filesystem::path target(filePath);
    if (target.filename().empty()) {
        return false;
    }

    const std::string temporary = detail::makeTemporarySiblingPath(filePath);
    bool temporaryCreated = false;
    try {
        if (!detail::writeBinaryPcdFile(temporary, points)) {
            std::error_code removeError;
            std::filesystem::remove(temporary, removeError);
            return false;
        }
        temporaryCreated = true;

        std::error_code renameError;
        std::filesystem::rename(temporary, target, renameError);
        if (renameError) {
            std::error_code removeError;
            std::filesystem::remove(temporary, removeError);
            return false;
        }
        return true;
    } catch (const std::exception&) {
        std::error_code existsError;
        const bool exists =
            temporaryCreated || std::filesystem::exists(temporary, existsError);
        if (exists) {
            std::error_code removeError;
            std::filesystem::remove(temporary, removeError);
        }
        return false;
    }
}

bool filterImpl(PclCloud& cloud, float voxelSize) {
    if (!std::isfinite(voxelSize) || voxelSize <= 0.0f) {
        return false;
    }

    auto finiteCloud = std::make_shared<PclCloud>();
    finiteCloud->points.reserve(cloud.size());
    for (const auto& point : cloud.points) {
        if (isFinitePoint(point)) {
            finiteCloud->points.push_back(point);
        }
    }
    finiteCloud->width = static_cast<std::uint32_t>(finiteCloud->points.size());
    finiteCloud->height = 1;
    finiteCloud->is_dense = true;

    if (finiteCloud->empty()) {
        cloud.clear();
        cloud.width = 0;
        cloud.height = 1;
        cloud.is_dense = true;
        return true;
    }

    // VoxelGrid uses 32-bit grid indices internally. Reject a grid that cannot
    // be represented instead of risking overflow or silently skipping filtering.
    Eigen::Vector4f minPoint;
    Eigen::Vector4f maxPoint;
    pcl::getMinMax3D(*finiteCloud, minPoint, maxPoint);
    const double leaf = static_cast<double>(voxelSize);
    const double dx = (static_cast<double>(maxPoint.x()) - minPoint.x()) / leaf + 1.0;
    const double dy = (static_cast<double>(maxPoint.y()) - minPoint.y()) / leaf + 1.0;
    const double dz = (static_cast<double>(maxPoint.z()) - minPoint.z()) / leaf + 1.0;
    constexpr double kMaxGridCells =
        static_cast<double>(std::numeric_limits<std::int32_t>::max());
    if (!(dx >= 1.0) || !(dy >= 1.0) || !(dz >= 1.0) || dx > kMaxGridCells ||
        dy > kMaxGridCells || dz > kMaxGridCells ||
        dx * dy > kMaxGridCells / dz) {
        return false;
    }

    PclCloud filtered;
    pcl::VoxelGrid<pcl::PointXYZ> voxelGrid;
    voxelGrid.setInputCloud(finiteCloud);
    voxelGrid.setLeafSize(voxelSize, voxelSize, voxelSize);
    voxelGrid.filter(filtered);
    filtered.width = static_cast<std::uint32_t>(filtered.points.size());
    filtered.height = 1;
    filtered.is_dense = true;
    cloud = std::move(filtered);
    return true;
}

bool transformImpl(PclCloud& cloud, const Eigen::Matrix4d& transform,
                   double tolerance) {
    if (!detail::isValidRigidTransform(transform, tolerance)) {
        return false;
    }
    const Eigen::Matrix4f transformFloat = transform.cast<float>();
    if (!detail::isFiniteTransform(transformFloat.cast<double>())) {
        return false;
    }
    if (cloud.empty()) {
        return true;
    }

    auto transformed = std::make_shared<PclCloud>();
    try {
        pcl::transformPointCloud(cloud, *transformed, transformFloat);
    } catch (const std::exception&) {
        return false;
    }
    transformed->width = static_cast<std::uint32_t>(transformed->points.size());
    transformed->height = 1;
    transformed->is_dense = cloud.is_dense;
    cloud = std::move(*transformed);
    return true;
}

}  // namespace

struct PointCloud::Impl {
    mutable std::mutex mtx;
    PclCloudPtr cloud = std::make_shared<PclCloud>();
};

PointCloud::PointCloud() : impl_(std::make_unique<Impl>()) {}

PointCloud::PointCloud(const Points& points) {
    auto cloud = toPclCloud(points);
    impl_ = std::make_unique<Impl>();
    impl_->cloud = std::move(cloud);
}

PointCloud::PointCloud(Points&& points) {
    impl_ = std::make_unique<Impl>();
    impl_->cloud = toPclCloud(points);
}

PointCloud::~PointCloud() = default;

PointCloud::PointCloud(const PointCloud& other) {
    if (!other.impl_) {
        return;
    }
    auto copy = std::make_unique<Impl>();
    {
        std::lock_guard<std::mutex> lock(other.impl_->mtx);
        *copy->cloud = *other.impl_->cloud;
    }
    impl_ = std::move(copy);
}

PointCloud::PointCloud(PointCloud&& other) noexcept {
    if (other.impl_) {
        std::lock_guard<std::mutex> lock(other.impl_->mtx);
        impl_ = std::move(other.impl_);
    }
}

PointCloud& PointCloud::operator=(const PointCloud& other) {
    if (this == &other) {
        return *this;
    }

    auto fresh = std::make_unique<Impl>();
    if (other.impl_) {
        std::lock_guard<std::mutex> lock(other.impl_->mtx);
        *fresh->cloud = *other.impl_->cloud;
    }

    if (!impl_) {
        impl_ = std::move(fresh);
        return *this;
    }

    PclCloudPtr replacement = std::move(fresh->cloud);
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->cloud = std::move(replacement);
    return *this;
}

PointCloud& PointCloud::operator=(PointCloud&& other) noexcept {
    if (this == &other) {
        return *this;
    }

    if (!other.impl_) {
        if (!impl_) {
            return *this;
        }
        std::unique_ptr<Impl> old;
        {
            std::lock_guard<std::mutex> lock(impl_->mtx);
            old = std::move(impl_);
        }
        return *this;
    }

    if (!impl_) {
        std::lock_guard<std::mutex> lock(other.impl_->mtx);
        impl_ = std::move(other.impl_);
        return *this;
    }

    std::unique_ptr<Impl> old;
    {
        std::scoped_lock lock(impl_->mtx, other.impl_->mtx);
        old = std::move(impl_);
        impl_ = std::move(other.impl_);
    }
    return *this;
}

PointCloud::Impl& PointCloud::ensureImpl() {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return *impl_;
}

bool PointCloud::loadData(const std::string& filePath) {
    if (filePath.empty()) {
        return false;
    }

    PclCloudPtr loaded;
    try {
        PointCloud::Points points;
        if (!detail::readPcdFile(filePath, points) || points.empty()) {
            return false;
        }
        loaded = toPclCloud(points);
    } catch (const std::exception&) {
        return false;
    }

    Impl& impl = ensureImpl();
    std::lock_guard<std::mutex> lock(impl.mtx);
    impl.cloud = std::move(loaded);
    return true;
}

bool PointCloud::saveData(const std::string& filePath) const {
    if (!impl_ || filePath.empty()) {
        return false;
    }

    // Deep-copy under the lock so the file writer never races with merge() or
    // any operation that replaces the internal cloud.
    PointCloud::Points points;
    try {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        points = toPoints(*impl_->cloud);
    } catch (const std::exception&) {
        return false;
    }
    if (points.empty()) {
        return false;
    }
    return saveCloudAtomically(filePath, points);
}

bool PointCloud::filter(float voxelSize) {
    Impl& impl = ensureImpl();
    std::lock_guard<std::mutex> lock(impl.mtx);
    try {
        return filterImpl(*impl.cloud, voxelSize);
    } catch (const std::exception&) {
        return false;
    }
}

bool PointCloud::transform(const Eigen::Matrix4d& transformationMatrix) {
    Impl& impl = ensureImpl();
    std::lock_guard<std::mutex> lock(impl.mtx);
    try {
        return transformImpl(*impl.cloud, transformationMatrix, kRigidTolerance);
    } catch (const std::exception&) {
        return false;
    }
}

void PointCloud::merge(const PointCloud& other) {
    if (this == &other) {
        return;
    }
    Impl& target = ensureImpl();
    if (!other.impl_) {
        return;
    }
    std::scoped_lock lock(target.mtx, other.impl_->mtx);
    // Build into a fresh cloud so an allocation failure cannot leave target
    // partially merged.
    auto merged = std::make_shared<PclCloud>(*target.cloud);
    *merged += *other.impl_->cloud;
    target.cloud = std::move(merged);
}

std::size_t PointCloud::size() const {
    if (!impl_) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->cloud->size();
}

bool PointCloud::empty() const {
    return size() == 0;
}

PointCloud::Points PointCloud::snapshot() const {
    if (!impl_) {
        return {};
    }
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return toPoints(*impl_->cloud);
}

}  // namespace slam
