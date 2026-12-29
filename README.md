# SLAM PointCloud Project

## Overview

This project provides a modular and extensible framework for SLAM (Simultaneous Localization and Mapping) using 3D point clouds. It leverages the Point Cloud Library (PCL) and Eigen for efficient point cloud processing and transformations.

## Features

- **Thread-safe PointCloud class** with mutex protection for concurrent operations.
- **Flexible filtering** using voxel grid with configurable voxel size.
- **Robust file I/O**: load and save point clouds in PCD format.
- **Transformation utilities**: apply arbitrary 4x4 rigid transformations.
- **Point cloud merging**: combine multiple clouds efficiently.
- **Copy and move semantics**: safe copying and moving of point cloud objects.
- **SLAM system**:
  - Map management with point cloud merging and filtering.
  - Simple pose estimation and trajectory tracking.
  - Thread-safe map and trajectory access.
  - Map save/load functionality.

## Usage

### PointCloud API

```cpp
PointCloud pc;
pc.loadData("input.pcd");
pc.filter(0.05f);
Eigen::Matrix4f tf = ...; // define transformation
pc.transform(tf);
pc.saveData("filtered.pcd");

PointCloud pc2;
pc2.loadData("other.pcd");
pc.merge(pc2);
```

### SLAM API

```cpp
SLAM slam;
slam.initialize();
slam.processPointCloud(pc);
slam.updateMap();
slam.saveMap("map.pcd");
slam.loadMap("map.pcd");
auto trajectory = slam.getTrajectory();
```

## Requirements

- [Point Cloud Library (PCL)](https://pointclouds.org/)
- [Eigen](https://eigen.tuxfamily.org/)
- C++17 or newer

## Thread Safety

All public methods of `PointCloud` and `SLAM` are thread-safe and can be used in multi-threaded applications.

## Extending

- Implement advanced SLAM algorithms by extending the `SLAM` class.
- Add more point cloud processing utilities as needed.

## License

MIT License