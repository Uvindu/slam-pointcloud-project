# SLAM PointCloud Project

A small C++17 library and command-line tool for point-cloud ICP odometry and
incremental world-frame mapping.

The project provides:

- `slam::PointCloud`: a thread-safe XYZ point cloud with transactional file I/O,
  voxel filtering, rigid transformations, merging, and independent snapshots.
- `slam::SLAM`: ICP scan registration, pose tracking, world-frame map building,
  atomic accept/reject processing, and map/session persistence.
- `slam_cli`: a command-line pipeline that processes PCD scans and writes a map,
  optional trajectory CSV, and optional resumable session directory.

The library targets **odometry and mapping**, not full SLAM: there is no loop
closure, relocalization, bundle adjustment, or global drift correction.

## Requirements

- CMake 3.16 or newer (CMake 3.21+ for the included presets)
- A C++17 compiler
- Eigen 3.3 or newer
- PCL 1.12 or newer with `common`, `filters`, and `registration` components
- GoogleTest for building the test suite

On Ubuntu 24.04:

```bash
sudo apt-get install -y build-essential cmake libeigen3-dev libpcl-dev libgtest-dev
```

PCL's `io`, VTK, and OpenNI libraries are not required: PCD I/O is implemented
directly by the project.

## Build and Test

Using the provided presets:

```bash
cmake --preset release
cmake --build --preset release -j
ctest --preset release --output-on-failure
```

Or using a plain build directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizer presets are available:

```bash
cmake --preset asan
cmake --build --preset asan -j
ctest --preset asan --output-on-failure

cmake --preset tsan
cmake --build --preset tsan -j
ctest --preset tsan --output-on-failure
```

`asan` enables AddressSanitizer and UndefinedBehaviorSanitizer; `tsan` enables
ThreadSanitizer. Project warnings are treated as errors by default; set
`-DSLAM_WARNINGS_AS_ERRORS=OFF` to relax that. To build only the library and
CLI without GoogleTest, pass `-DBUILD_TESTING=OFF`.

A `Dockerfile` and `.devcontainer/devcontainer.json` are included for a
reproducible Ubuntu 24.04 development environment. The GitHub Actions workflow
in `.github/workflows/ci.yml` runs the release build/tests and both sanitizer
builds.

## CLI

```text
slam_cli --output-map <file> [options] <scan1.pcd> [scan2.pcd ...]
```

Common options:

| Option | Description |
| --- | --- |
| `-o`, `--output-map <file>` | Required output binary PCD map |
| `--trajectory <file>` | Write trajectory CSV |
| `--load-session <dir>` | Load a saved session before processing scans |
| `--save-session <dir>` | Save the final session to a new or empty directory |
| `--voxel-size <m>` | Per-scan voxel filter size (default `0.05`) |
| `--map-voxel-size <m>` | World-map voxel filter size (default `0.05`) |
| `--max-correspondence <m>` | ICP maximum correspondence distance (default `0.5`) |
| `--max-iterations <n>` | ICP iteration limit (default `50`) |
| `--max-fitness <m^2>` | Maximum accepted ICP fitness score (default `0.01`) |
| `--min-points <n>` | Minimum filtered points per scan (default `10`) |
| `--max-translation-step <m>` | Maximum pose translation change per scan (default `0.5`) |
| `--max-rotation-step <deg>` | Maximum pose rotation change per scan (default `20.05`, 0.35 rad) |
| `-h`, `--help` | Show help |

Example:

```bash
./build/release/slam_cli \
  --output-map map.pcd \
  --trajectory trajectory.csv \
  --save-session session_dir \
  scan_000.pcd scan_001.pcd scan_002.pcd
```

Exit codes:

- `0`: success
- `1`: input/load, tracking rejection, or output/persistence failure
- `2`: invalid command-line usage or invalid configuration

If any scan fails to load or is rejected, the CLI exits with status `1` and
does not write the requested map/trajectory/session outputs. Diagnostics go to
stderr; accepted-frame summaries go to stdout.

### Trajectory CSV

The trajectory file starts with:

```text
frame_id,timestamp,x,y,z,qx,qy,qz,qw
```

Each row contains the frame ID, optional timestamp (blank when the CLI did not
receive one), position, and rotation quaternion. Poses follow the
`T_world_sensor` convention.

## PointCloud API

```cpp
#include "slam/point_cloud.hpp"

slam::PointCloud cloud;
if (!cloud.loadData("scan.pcd")) {
    // Handle failure; previous cloud contents are preserved.
}

if (cloud.filter(0.05f)) {
    // Non-finite points were removed and voxels were merged.
}

Eigen::Matrix4d tf = Eigen::Matrix4d::Identity();
tf.topLeftCorner<3, 3>() = /* rotation */;
tf.topRightCorner<3, 1>() = Eigen::Vector3d(1.0, 0.0, 0.0);
if (!cloud.transform(tf)) {
    // Non-rigid, non-finite, or non-homogeneous transforms are rejected.
}

slam::PointCloud other;
other.loadData("scan2.pcd");
cloud.merge(other);

const slam::PointCloud::Points points = cloud.snapshot();
```

Behavior and guarantees:

- `PointCloud` hides PCL types from its public header. Points are
  `Eigen::Vector3f`; `snapshot()` returns an independent copy.
- Copies are deep copies. Moved-from objects are reusable.
- `loadData` supports uncompressed PCD files with `DATA ascii` or `DATA binary`
  containing `x`, `y`, and `z` fields (additional fields are ignored, and field
  order may vary). Empty, malformed, truncated, or `binary_compressed` files are
  rejected without modifying the cloud.
- `saveData` writes a standard binary PCD atomically via a temporary sibling
  file and rename. Empty clouds and write failures return `false` and leave no
  temporary file behind.
- `filter(voxelSize)` removes non-finite points and applies a voxel-grid filter.
  Invalid voxel sizes, oversized grids, and failures leave the cloud unchanged.
- `transform(matrix)` accepts only finite, homogeneous, orthonormal proper
  rigid transforms (determinant `+1`). Invalid transforms leave the cloud
  unchanged.
- `merge(other)` appends a copy of `other`; self-merge is a no-op.
- All public methods are safe for concurrent use on the same live object.
  Moving or destroying an object while another thread is using it requires
  caller synchronization.

## SLAM API

```cpp
#include "slam/slam.hpp"

slam::SlamConfig config;
config.voxelSize = 0.05f;
config.mapVoxelSize = 0.05f;
config.maxFitnessScore = 0.01;

slam::SLAM system(config);

slam::PointCloud scan;
scan.loadData("scan.pcd");

slam::ProcessResult result = system.processPointCloud(scan, /*timestamp*/ 1.25);
if (!result.accepted()) {
    // result.message explains the rejection; state was not modified.
}

system.saveMap("map.pcd");
system.saveSession("session_dir");

auto trajectory = system.getTrajectory();
slam::Pose pose = system.getCurrentPose();
slam::PointCloud map = system.getMap();
```

### Coordinate Frames and Processing

- Input scans are in the **sensor** frame.
- Poses are `Eigen::Isometry3d` transforms `T_world_sensor`.
- The map and trajectory are in the **world** frame.

Processing steps for an accepted scan:

1. Snapshot the input cloud and validate the optional finite timestamp.
2. Filter the scan with `voxelSize` and require at least `minPoints` finite
   points.
3. If the map is empty, initialize it at identity pose using `mapVoxelSize`.
4. Otherwise, run ICP from the filtered scan to the current world-frame map
   seeded with the current pose.
5. Reject if ICP does not converge, fitness is non-finite or above
   `maxFitnessScore`, the transform is invalid, or the pose delta exceeds
   `maxTranslationStep`/`maxRotationStepRadians`.
6. Transform the scan into the world frame, merge it with the map, voxel-filter
   the result with `mapVoxelSize`, and commit pose, map, trajectory entry, and
   frame ID together.

Rejected scans return `ProcessStatus::Rejected` with a message and the unchanged
current pose; they do not consume a frame ID or alter the map or trajectory.
Invalid `SlamConfig` values cause the constructor to throw
`std::invalid_argument`; other failures are reported via return values/results.

`processPointCloud` calls are serialized. `getTrajectory`, `getCurrentPose`,
`getMap`, `saveMap`, and `saveSession` are safe to call concurrently with
processing. `reset`, `loadMap`, `loadSession`, and `processPointCloud` are
serialized with each other.

### Persistence

- `saveMap(file)` writes the world map as a binary PCD; an empty map fails.
- `loadMap(file)` loads a PCD map, rejects empty or non-finite maps, and resets
  pose, trajectory, and frame counter. Failure preserves existing state.
- `saveSession(dir)` writes `map.pcd` and `session.txt` into a directory that
  must either not exist or be empty. Existing non-empty destinations are
  rejected. Writes use a staging directory so failures leave no partial
  session.
- `loadSession(dir)` validates metadata (version, frame IDs, finite rigid poses,
  timestamps, trajectory/pose consistency) and the map before replacing any
  state. Failure preserves the current session.

Session metadata is a small line-oriented text format headed by
`SLAM_SESSION 1`; treat it as an internal format matching the library version.

## Limitations

- ICP odometry accumulates drift; there is no loop closure, relocalization,
  global optimization, or map correction.
- Only the first valid scan defines the world origin; all subsequent poses are
  relative through ICP.
- PCD reading supports ASCII and binary uncompressed files with `x`, `y`, `z`
  fields; writing is binary uncompressed. `binary_compressed` and sensor-specific
  fields are not interpreted.
- The CLI does not read timestamps from scan files; use the library API to pass
  timestamps.
- No IMU, wheel odometry, or other motion priors are used; large inter-scan
  motion may be rejected by the motion gates or fail ICP.
- This repository does not currently install/export CMake package targets.

## License

MIT License. See [LICENSE](LICENSE).
