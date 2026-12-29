#pragma once

#include <Eigen/Dense>

#include <cmath>
#include <limits>

namespace slam::detail {

inline bool isValidRigidTransform(const Eigen::Matrix4d& transform,
                                  double tolerance) {
    if (!transform.allFinite()) {
        return false;
    }

    const Eigen::RowVector4d expected_bottom_row(0.0, 0.0, 0.0, 1.0);
    if ((transform.row(3) - expected_bottom_row).lpNorm<Eigen::Infinity>() >
        tolerance) {
        return false;
    }

    const Eigen::Matrix3d rotation = transform.topLeftCorner<3, 3>();
    const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
    if ((rotation.transpose() * rotation - identity).cwiseAbs().maxCoeff() >
        tolerance) {
        return false;
    }
    if (std::abs(rotation.determinant() - 1.0) > tolerance) {
        return false;
    }
    return true;
}

inline bool isFiniteTransform(const Eigen::Matrix4d& transform) {
    return transform.allFinite();
}

}  // namespace slam::detail
