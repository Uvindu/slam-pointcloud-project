#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace slam {

/**
 * @brief Thread-safe XYZ point cloud with transactional operations.
 *
 * Point coordinates are expressed in the cloud's frame (sensor frame for
 * incoming scans, world frame for a SLAM map). All public operations are safe
 * for concurrent use on a live object. Moving from an object while another
 * thread is using it still requires caller synchronization.
 *
 * PCL types are deliberately not exposed in this interface. Use snapshot() to
 * obtain an independent copy of the points.
 */
class PointCloud {
public:
    using Point = Eigen::Vector3f;
    using Points = std::vector<Point>;

    PointCloud();
    explicit PointCloud(const Points& points);
    explicit PointCloud(Points&& points);
    ~PointCloud();

    PointCloud(const PointCloud& other);
    PointCloud(PointCloud&& other) noexcept;
    PointCloud& operator=(const PointCloud& other);
    PointCloud& operator=(PointCloud&& other) noexcept;

    /// Load a PCD file. Existing points are preserved if loading fails.
    bool loadData(const std::string& filePath);

    /// Atomically save the cloud as a binary PCD file.
    bool saveData(const std::string& filePath) const;

    /**
     * @brief Voxel-grid filter the cloud in place.
     *
     * Non-finite points are discarded. The cloud is unchanged if voxelSize is
     * not finite and positive, or if filtering fails.
     */
    bool filter(float voxelSize);

    /**
     * @brief Apply a rigid transformation to the cloud in place.
     *
     * Non-finite, non-homogeneous, non-orthonormal, or reflection matrices are
     * rejected and leave the cloud unchanged.
     */
    bool transform(const Eigen::Matrix4d& transformationMatrix);

    /// Append a copy of other's points. Self-merge is a no-op.
    void merge(const PointCloud& other);

    std::size_t size() const;
    bool empty() const;

    /// Return an independent copy of the points.
    Points snapshot() const;

private:
    struct Impl;
    Impl& ensureImpl();
    std::unique_ptr<Impl> impl_;
};

}  // namespace slam
