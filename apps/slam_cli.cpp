#include "slam/point_cloud.hpp"
#include "slam/slam.hpp"

#include <Eigen/Geometry>

#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kExitSuccess = 0;
constexpr int kExitRuntimeError = 1;
constexpr int kExitUsageError = 2;
constexpr double kPi = 3.14159265358979323846;

struct CliOptions {
    slam::SlamConfig config;
    std::optional<std::string> outputMap;
    std::optional<std::string> trajectory;
    std::optional<std::string> loadSession;
    std::optional<std::string> saveSession;
    std::vector<std::string> scans;
    bool help = false;
};

void printUsage(std::ostream& output) {
    output
        << "Usage: slam_cli --output-map <file> [options] <scan1.pcd> "
           "[scan2.pcd ...]\n\n"
        << "Processes PCD scans in sensor coordinates, estimates poses with "
           "ICP, and\n"
        << "builds an incremental world-frame map.\n\n"
        << "Required:\n"
        << "  -o, --output-map <file>          Output binary PCD map\n\n"
        << "Input/output:\n"
        << "      --trajectory <file>          Write trajectory CSV\n"
        << "      --load-session <dir>         Resume a saved session before "
           "new scans\n"
        << "      --save-session <dir>         Save resulting session "
           "directory\n\n"
        << "Tracking configuration (defaults in parentheses):\n"
        << "      --voxel-size <m>             Scan voxel size ("
        << slam::SlamConfig{}.voxelSize << ")\n"
        << "      --map-voxel-size <m>         Map voxel size ("
        << slam::SlamConfig{}.mapVoxelSize << ")\n"
        << "      --max-correspondence <m>     ICP maximum distance ("
        << slam::SlamConfig{}.maxCorrespondenceDistance << ")\n"
        << "      --max-iterations <n>         ICP iteration limit ("
        << slam::SlamConfig{}.maxIterations << ")\n"
        << "      --max-fitness <m^2>          Maximum ICP fitness score ("
        << slam::SlamConfig{}.maxFitnessScore << ")\n"
        << "      --min-points <n>             Minimum filtered points ("
        << slam::SlamConfig{}.minPoints << ")\n"
        << "      --max-translation-step <m>   Maximum pose change per scan ("
        << slam::SlamConfig{}.maxTranslationStep << ")\n"
        << "      --max-rotation-step <deg>    Maximum pose change per scan\n\n"
        << "Other:\n"
        << "  -h, --help                       Show this help\n\n"
        << "Exit codes: 0 success, 1 input/processing/output failure, "
           "2 invalid usage.\n";
}

bool parseDouble(std::string_view text, double& value) {
    if (text.empty()) {
        return false;
    }
    std::istringstream stream{std::string(text)};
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

bool parseSize(std::string_view text, std::size_t& value) {
    if (text.empty()) {
        return false;
    }
    std::size_t parsed = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    value = parsed;
    return true;
}

bool parseOptions(int argc, char** argv, CliOptions& options,
                  std::string& error) {
    bool positionalOnly = false;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];

        if (positionalOnly || argument.empty() || argument[0] != '-') {
            if (argument.empty()) {
                error = "scan path must not be empty";
                return false;
            }
            options.scans.push_back(argument);
            continue;
        }

        if (argument == "--") {
            positionalOnly = true;
            continue;
        }
        if (argument == "-h" || argument == "--help") {
            options.help = true;
            continue;
        }

        auto requireValue = [&](std::string& value) {
            if (index + 1 >= argc) {
                error = "missing value for option " + argument;
                return false;
            }
            value = argv[++index];
            if (value.empty()) {
                error = "empty value for option " + argument;
                return false;
            }
            return true;
        };

        if (argument == "-o" || argument == "--output-map") {
            std::string value;
            if (!requireValue(value)) return false;
            options.outputMap = value;
            continue;
        }
        if (argument == "--trajectory") {
            std::string value;
            if (!requireValue(value)) return false;
            options.trajectory = value;
            continue;
        }
        if (argument == "--load-session") {
            std::string value;
            if (!requireValue(value)) return false;
            options.loadSession = value;
            continue;
        }
        if (argument == "--save-session") {
            std::string value;
            if (!requireValue(value)) return false;
            options.saveSession = value;
            continue;
        }

        const bool knownNumericOption =
            argument == "--voxel-size" || argument == "--map-voxel-size" ||
            argument == "--max-correspondence" ||
            argument == "--max-iterations" || argument == "--max-fitness" ||
            argument == "--min-points" ||
            argument == "--max-translation-step" ||
            argument == "--max-rotation-step";
        if (!knownNumericOption) {
            error = "unknown option: " + argument;
            return false;
        }

        std::string value;
        if (!requireValue(value)) {
            return false;
        }

        auto invalidNumber = [&]() {
            error = "invalid numeric value '" + value + "' for " + argument;
            return false;
        };

        if (argument == "--voxel-size") {
            double parsed = 0.0;
            if (!parseDouble(value, parsed)) return invalidNumber();
            options.config.voxelSize = static_cast<float>(parsed);
        } else if (argument == "--map-voxel-size") {
            double parsed = 0.0;
            if (!parseDouble(value, parsed)) return invalidNumber();
            options.config.mapVoxelSize = static_cast<float>(parsed);
        } else if (argument == "--max-correspondence") {
            if (!parseDouble(value, options.config.maxCorrespondenceDistance))
                return invalidNumber();
        } else if (argument == "--max-iterations") {
            std::size_t parsed = 0;
            if (!parseSize(value, parsed) ||
                parsed > static_cast<std::size_t>(
                             std::numeric_limits<int>::max())) {
                return invalidNumber();
            }
            options.config.maxIterations = static_cast<int>(parsed);
        } else if (argument == "--max-fitness") {
            if (!parseDouble(value, options.config.maxFitnessScore))
                return invalidNumber();
        } else if (argument == "--min-points") {
            if (!parseSize(value, options.config.minPoints))
                return invalidNumber();
        } else if (argument == "--max-translation-step") {
            if (!parseDouble(value, options.config.maxTranslationStep))
                return invalidNumber();
        } else {
            double degrees = 0.0;
            if (!parseDouble(value, degrees)) return invalidNumber();
            options.config.maxRotationStepRadians = degrees * kPi / 180.0;
        }
    }

    if (options.help) {
        return true;
    }
    if (!options.outputMap.has_value()) {
        error = "--output-map is required";
        return false;
    }
    if (options.scans.empty() && !options.loadSession.has_value()) {
        error = "provide at least one scan or --load-session";
        return false;
    }
    return true;
}

bool writeTrajectory(const std::string& path,
                     const std::vector<slam::TrajectoryEntry>& trajectory) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10);
    output << "frame_id,timestamp,x,y,z,qx,qy,qz,qw\n";
    for (const auto& entry : trajectory) {
        Eigen::Quaterniond quaternion(entry.pose.linear());
        quaternion.normalize();
        const Eigen::Vector3d translation = entry.pose.translation();
        output << entry.frameId << ',';
        if (entry.timestampSeconds.has_value()) {
            output << *entry.timestampSeconds;
        }
        output << ',' << translation.x() << ',' << translation.y() << ','
               << translation.z() << ',' << quaternion.x() << ','
               << quaternion.y() << ',' << quaternion.z() << ','
               << quaternion.w() << '\n';
    }
    output.flush();
    if (!output) {
        return false;
    }
    output.close();
    return output.good();
}

int run(int argc, char** argv) {
    CliOptions options;
    std::string error;
    if (!parseOptions(argc, argv, options, error)) {
        std::cerr << "Error: " << error << "\n\n";
        printUsage(std::cerr);
        return kExitUsageError;
    }
    if (options.help) {
        printUsage(std::cout);
        return kExitSuccess;
    }

    std::unique_ptr<slam::SLAM> system;
    try {
        system = std::make_unique<slam::SLAM>(options.config);
    } catch (const std::invalid_argument& exception) {
        std::cerr << "Configuration error: " << exception.what() << "\n\n";
        printUsage(std::cerr);
        return kExitUsageError;
    }

    if (options.loadSession.has_value() &&
        !system->loadSession(*options.loadSession)) {
        std::cerr << "Failed to load session '" << *options.loadSession
                  << "'\n";
        return kExitRuntimeError;
    }

    for (std::size_t index = 0; index < options.scans.size(); ++index) {
        const std::string& scanPath = options.scans[index];
        slam::PointCloud scan;
        if (!scan.loadData(scanPath)) {
            std::cerr << "Failed to load scan '" << scanPath << "'\n";
            return kExitRuntimeError;
        }

        const slam::ProcessResult result = system->processPointCloud(scan);
        if (!result.accepted()) {
            std::cerr << "Scan '" << scanPath
                      << "' rejected: " << result.message << '\n';
            return kExitRuntimeError;
        }

        std::cout << "Frame " << result.frameId << " accepted: "
                  << result.inputPoints << " input points, "
                  << result.filteredPoints << " filtered points, "
                  << result.mapPoints << " map points, pose xyz=("
                  << result.pose.translation().transpose() << ")";
        if (result.fitnessScore.has_value()) {
            std::cout << ", fitness=" << *result.fitnessScore;
        }
        std::cout << '\n';
    }

    if (!system->saveMap(*options.outputMap)) {
        std::cerr << "Failed to save map '" << *options.outputMap << "'\n";
        return kExitRuntimeError;
    }
    std::cout << "Saved map to " << *options.outputMap << '\n';

    if (options.trajectory.has_value()) {
        if (!writeTrajectory(*options.trajectory, system->getTrajectory())) {
            std::cerr << "Failed to write trajectory '" << *options.trajectory
                      << "'\n";
            return kExitRuntimeError;
        }
        std::cout << "Saved trajectory to " << *options.trajectory << '\n';
    }

    if (options.saveSession.has_value() &&
        !system->saveSession(*options.saveSession)) {
        std::cerr << "Failed to save session '" << *options.saveSession
                  << "'\n";
        return kExitRuntimeError;
    }

    return kExitSuccess;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& exception) {
        std::cerr << "Unexpected error: " << exception.what() << '\n';
        return kExitRuntimeError;
    }
}
