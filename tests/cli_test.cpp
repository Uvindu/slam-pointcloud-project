#include "slam/point_cloud.hpp"
#include "slam/slam.hpp"

#include "synthetic_scene.hpp"
#include "test_files.hpp"

#include <gtest/gtest.h>

#include <sys/wait.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using test_support::Points;

struct CommandResult {
    int exitCode = -1;
    std::string output;
    std::string error;
};

std::string shellQuote(const std::string& argument) {
    std::string quoted = "'";
    for (const char character : argument) {
        if (character == '\'') {
            quoted += "'\\''";
        } else {
            quoted += character;
        }
    }
    quoted += "'";
    return quoted;
}

std::string readTextFile(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream content;
    content << input.rdbuf();
    return content.str();
}

CommandResult runCli(const test_support::TempDir& directory,
                     const std::vector<std::string>& arguments,
                     const std::string& label) {
    static std::atomic<unsigned long long> sequence{0};
    const std::string suffix =
        label + "_" + std::to_string(sequence.fetch_add(1));
    const std::filesystem::path stdoutPath =
        directory.path() / (suffix + ".stdout");
    const std::filesystem::path stderrPath =
        directory.path() / (suffix + ".stderr");

    std::string command = shellQuote(SLAM_CLI_EXECUTABLE);
    for (const auto& argument : arguments) {
        command += " " + shellQuote(argument);
    }
    command += " >" + shellQuote(stdoutPath.string()) + " 2>" +
               shellQuote(stderrPath.string());

    CommandResult result;
    const int status = std::system(command.c_str());
    if (WIFEXITED(status)) {
        result.exitCode = WEXITSTATUS(status);
    }
    result.output = readTextFile(stdoutPath);
    result.error = readTextFile(stderrPath);
    return result;
}

std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    if (!line.empty() && line.back() == ',') {
        fields.emplace_back();
    }
    return fields;
}

class CliTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        world = test_support::makeWorldScene();
        groundTruth = test_support::makeTrajectory();
        scans.clear();
        for (std::size_t index = 0; index < 3; ++index) {
            scans.push_back(test_support::makeScan(
                world, groundTruth[index], 0.0,
                static_cast<std::uint32_t>(900 + index)));
        }
    }

    void SetUp() override {
        directory_ = std::make_unique<test_support::TempDir>("cli");
        for (std::size_t index = 0; index < scans.size(); ++index) {
            slam::PointCloud cloud(scans[index]);
            const std::string path = scanPath(index);
            ASSERT_TRUE(cloud.saveData(path)) << path;
        }
    }

    std::string scanPath(std::size_t index) const {
        return directory_->file("scan_" + std::to_string(index) + ".pcd");
    }

    std::string file(const std::string& name) const {
        return directory_->file(name);
    }

    const test_support::TempDir& directory() const { return *directory_; }

    inline static Points world;
    inline static std::vector<slam::Pose> groundTruth;
    inline static std::vector<Points> scans;
    std::unique_ptr<test_support::TempDir> directory_;
};

TEST_F(CliTest, HelpSucceedsWithoutRequiredArguments) {
    const CommandResult result = runCli(directory(), {"--help"}, "help");
    EXPECT_EQ(result.exitCode, 0);
    EXPECT_NE(result.output.find("Usage: slam_cli"), std::string::npos);
    EXPECT_NE(result.output.find("--output-map"), std::string::npos);
    EXPECT_TRUE(result.error.empty());
}

TEST_F(CliTest, InvalidArgumentsReturnUsageError) {
    struct Case {
        std::vector<std::string> arguments;
        std::string expectedError;
    };
    const std::vector<Case> cases = {
        {{}, "--output-map is required"},
        {{scanPath(0)}, "--output-map is required"},
        {{"--output-map", file("map.pcd")},
         "provide at least one scan or --load-session"},
        {{"--output-map", file("map.pcd"), "--bogus", "value", scanPath(0)},
         "unknown option"},
        {{"--output-map", file("map.pcd"), "--bogus"},
         "unknown option"},
        {{"--output-map", file("map.pcd"), "--voxel-size"},
         "missing value"},
        {{"--output-map", file("map.pcd"), "--voxel-size", "abc", scanPath(0)},
         "invalid numeric value"},
        {{"--output-map", file("map.pcd"), "--voxel-size", "nan", scanPath(0)},
         "invalid numeric value"},
        {{"--output-map", file("map.pcd"), "--min-points", "-5", scanPath(0)},
         "invalid numeric value"},
        {{"--output-map", file("map.pcd"), "--voxel-size", "0", scanPath(0)},
         "Configuration error"},
    };

    int index = 0;
    for (const auto& testCase : cases) {
        const CommandResult result =
            runCli(directory(), testCase.arguments,
                   "invalid_usage_" + std::to_string(index++));
        EXPECT_EQ(result.exitCode, 2) << testCase.expectedError;
        EXPECT_NE(result.error.find(testCase.expectedError), std::string::npos)
            << result.error;
        EXPECT_NE(result.error.find("Usage: slam_cli"), std::string::npos)
            << result.error;
    }
}

TEST_F(CliTest, ProcessesSequenceWritesOutputsAndResumesSession) {
    const std::string mapPath = file("map output.pcd");
    const std::string trajectoryPath = file("trajectory.csv");
    const std::string sessionPath = file("saved session");

    const CommandResult result = runCli(
        directory(),
        {"--output-map", mapPath,
         "--trajectory", trajectoryPath,
         "--save-session", sessionPath,
         "--voxel-size", "0.06",
         "--map-voxel-size", "0.06",
         "--max-correspondence", "0.4",
         "--max-iterations", "60",
         "--max-fitness", "0.005",
         "--min-points", "50",
         "--max-translation-step", "0.5",
         "--max-rotation-step", "20",
         scanPath(0), scanPath(1), scanPath(2)},
        "valid_sequence");
    ASSERT_EQ(result.exitCode, 0) << result.error;
    EXPECT_TRUE(result.error.empty()) << result.error;
    EXPECT_NE(result.output.find("Frame 0 accepted"), std::string::npos);
    EXPECT_NE(result.output.find("Frame 1 accepted"), std::string::npos);
    EXPECT_NE(result.output.find("Frame 2 accepted"), std::string::npos);
    EXPECT_NE(result.output.find("Saved map to"), std::string::npos);

    slam::PointCloud map;
    ASSERT_TRUE(map.loadData(mapPath));
    EXPECT_GT(map.size(), 100U);

    std::ifstream trajectoryFile(trajectoryPath);
    ASSERT_TRUE(trajectoryFile.good());
    std::string line;
    ASSERT_TRUE(std::getline(trajectoryFile, line));
    EXPECT_EQ(line, "frame_id,timestamp,x,y,z,qx,qy,qz,qw");
    std::vector<std::vector<std::string>> rows;
    while (std::getline(trajectoryFile, line)) {
        rows.push_back(splitCsv(line));
    }
    ASSERT_EQ(rows.size(), 3U);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        ASSERT_EQ(rows[index].size(), 9U);
        EXPECT_EQ(rows[index][0], std::to_string(index));
        EXPECT_TRUE(rows[index][1].empty());
        const double x = std::stod(rows[index][2]);
        const double y = std::stod(rows[index][3]);
        const double z = std::stod(rows[index][4]);
        EXPECT_LT((Eigen::Vector3d(x, y, z) - groundTruth[index].translation())
                      .norm(),
                  0.02);
    }

    slam::SLAM resumed(test_support::makeConfig());
    ASSERT_TRUE(resumed.loadSession(sessionPath));
    EXPECT_EQ(resumed.getTrajectory().size(), 3U);
    EXPECT_EQ(resumed.getMap().size(), map.size());

    const std::string mapPath2 = file("map_resumed.pcd");
    const std::string trajectoryPath2 = file("trajectory_resumed.csv");
    const CommandResult resumeResult = runCli(
        directory(),
        {"--load-session", sessionPath, "--output-map", mapPath2,
         "--trajectory", trajectoryPath2},
        "resume_session");
    ASSERT_EQ(resumeResult.exitCode, 0) << resumeResult.error;
    slam::PointCloud resumedMap;
    ASSERT_TRUE(resumedMap.loadData(mapPath2));
    EXPECT_EQ(resumedMap.size(), map.size());
    std::ifstream resumedTrajectory(trajectoryPath2);
    std::size_t lineCount = 0;
    while (std::getline(resumedTrajectory, line)) {
        ++lineCount;
    }
    EXPECT_EQ(lineCount, 4U);
}

TEST_F(CliTest, MissingCorruptAndRejectedScansFailWithoutMapOutput) {
    const std::string missingMap = file("missing_input_map.pcd");
    CommandResult result = runCli(
        directory(),
        {"--output-map", missingMap, file("does_not_exist.pcd")},
        "missing_scan");
    EXPECT_EQ(result.exitCode, 1);
    EXPECT_NE(result.error.find("Failed to load scan"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(missingMap));

    const std::string corruptPath = file("corrupt.pcd");
    ASSERT_TRUE(test_support::writeText(corruptPath, "not a pcd\n"));
    const std::string corruptMap = file("corrupt_input_map.pcd");
    result = runCli(directory(),
                    {"--output-map", corruptMap, corruptPath}, "corrupt_scan");
    EXPECT_EQ(result.exitCode, 1);
    EXPECT_NE(result.error.find("Failed to load scan"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(corruptMap));

    slam::PointCloud tiny(Points{{1.0f, 2.0f, 3.0f}, {1.1f, 2.0f, 3.0f}});
    const std::string tinyPath = file("tiny.pcd");
    ASSERT_TRUE(tiny.saveData(tinyPath));
    const std::string tinyMap = file("tiny_map.pcd");
    result = runCli(directory(),
                    {"--output-map", tinyMap, scanPath(0), tinyPath},
                    "rejected_scan");
    EXPECT_EQ(result.exitCode, 1);
    EXPECT_NE(result.error.find("rejected"), std::string::npos) << result.error;
    EXPECT_FALSE(std::filesystem::exists(tinyMap));
}

TEST_F(CliTest, OutputAndSessionErrorsReturnRuntimeFailure) {
    CommandResult result = runCli(
        directory(),
        {"--output-map", file("missing_dir/map.pcd"), scanPath(0)},
        "map_write_failure");
    EXPECT_EQ(result.exitCode, 1);
    EXPECT_NE(result.error.find("Failed to save map"), std::string::npos);

    result = runCli(
        directory(),
        {"--load-session", file("missing_session"), "--output-map",
         file("session_failure_map.pcd"), scanPath(0)},
        "session_load_failure");
    EXPECT_EQ(result.exitCode, 1);
    EXPECT_NE(result.error.find("Failed to load session"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(file("session_failure_map.pcd")));

    const std::string nonEmptySession = file("nonempty_session");
    ASSERT_TRUE(std::filesystem::create_directory(nonEmptySession));
    ASSERT_TRUE(test_support::writeText(
        std::filesystem::path(nonEmptySession) / "keep.txt", "keep"));
    result = runCli(
        directory(),
        {"--output-map", file("session_save_map.pcd"), "--save-session",
         nonEmptySession, scanPath(0)},
        "session_save_failure");
    EXPECT_EQ(result.exitCode, 1);
    EXPECT_NE(result.error.find("Failed to save session"), std::string::npos);
}

}  // namespace
