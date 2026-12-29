#pragma once

#include "slam/point_cloud.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace slam::detail {

inline std::vector<std::string> splitTokens(const std::string& line) {
    std::vector<std::string> tokens;
    std::size_t index = 0;
    while (index < line.size()) {
        while (index < line.size() &&
               std::isspace(static_cast<unsigned char>(line[index])) != 0) {
            ++index;
        }
        if (index >= line.size()) {
            break;
        }
        const std::size_t start = index;
        while (index < line.size() &&
               std::isspace(static_cast<unsigned char>(line[index])) == 0) {
            ++index;
        }
        tokens.push_back(line.substr(start, index - start));
    }
    return tokens;
}

inline bool parseUint64(const std::string& token, std::uint64_t& value) {
    if (token.empty() || token[0] == '-') {
        return false;
    }
    std::uint64_t parsed = 0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    value = parsed;
    return true;
}

inline bool parseCoordinate(const std::string& token, double& value) {
    if (token.empty()) {
        return false;
    }
    double parsed = 0.0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    if (*begin == '+') {
        ++begin;
        if (begin == end) {
            return false;
        }
    }
    const auto result =
        std::from_chars(begin, end, parsed, std::chars_format::general);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    value = parsed;
    return true;
}

inline float decodeLittleEndianFloating(const unsigned char* data,
                                        std::uint64_t size) {
    if (size == 4) {
        std::uint32_t bits = 0;
        for (int index = 0; index < 4; ++index) {
            bits |= static_cast<std::uint32_t>(data[index]) << (8 * index);
        }
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    std::uint64_t bits = 0;
    for (int index = 0; index < 8; ++index) {
        bits |= static_cast<std::uint64_t>(data[index]) << (8 * index);
    }
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<float>(value);
}

inline bool readPcdFile(const std::string& path, PointCloud::Points& output) {
    if (path.empty()) {
        return false;
    }

    std::error_code fileError;
    const std::uintmax_t fileSize = std::filesystem::file_size(path, fileError);
    if (fileError) {
        return false;
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }

    enum class DataMode { None, Ascii, Binary };
    DataMode dataMode = DataMode::None;
    bool hasFields = false;
    bool hasSizes = false;
    bool hasTypes = false;
    bool hasCounts = false;
    bool hasWidth = false;
    bool hasHeight = false;
    bool hasPoints = false;
    bool hasData = false;

    std::vector<std::string> fields;
    std::vector<std::uint64_t> sizes;
    std::vector<char> types;
    std::vector<std::uint64_t> counts;
    std::uint64_t width = 0;
    std::uint64_t height = 1;
    std::uint64_t declaredPoints = 0;

    std::string line;
    std::uint64_t headerLineCount = 0;
    while (std::getline(input, line)) {
        ++headerLineCount;
        if (headerLineCount > 1024) {
            return false;
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::vector<std::string> tokens = splitTokens(line);
        if (tokens.empty() || tokens.front().front() == '#') {
            continue;
        }

        const std::string& key = tokens.front();
        if (key == "FIELDS") {
            fields.assign(tokens.begin() + 1, tokens.end());
            hasFields = !fields.empty();
            if (!hasFields) {
                return false;
            }
        } else if (key == "SIZE") {
            sizes.clear();
            for (std::size_t index = 1; index < tokens.size(); ++index) {
                std::uint64_t value = 0;
                if (!parseUint64(tokens[index], value)) {
                    return false;
                }
                sizes.push_back(value);
            }
            hasSizes = !sizes.empty();
            if (!hasSizes) {
                return false;
            }
        } else if (key == "TYPE") {
            types.clear();
            for (std::size_t index = 1; index < tokens.size(); ++index) {
                if (tokens[index].size() != 1 ||
                    (tokens[index][0] != 'F' && tokens[index][0] != 'I' &&
                     tokens[index][0] != 'U')) {
                    return false;
                }
                types.push_back(tokens[index][0]);
            }
            hasTypes = !types.empty();
            if (!hasTypes) {
                return false;
            }
        } else if (key == "COUNT") {
            counts.clear();
            for (std::size_t index = 1; index < tokens.size(); ++index) {
                std::uint64_t value = 0;
                if (!parseUint64(tokens[index], value) || value == 0) {
                    return false;
                }
                counts.push_back(value);
            }
            hasCounts = !counts.empty();
            if (!hasCounts) {
                return false;
            }
        } else if (key == "WIDTH") {
            if (tokens.size() != 2 || !parseUint64(tokens[1], width)) {
                return false;
            }
            hasWidth = true;
        } else if (key == "HEIGHT") {
            if (tokens.size() != 2 || !parseUint64(tokens[1], height)) {
                return false;
            }
            hasHeight = true;
        } else if (key == "POINTS") {
            if (tokens.size() != 2 ||
                !parseUint64(tokens[1], declaredPoints)) {
                return false;
            }
            hasPoints = true;
        } else if (key == "DATA") {
            if (tokens.size() != 2) {
                return false;
            }
            if (tokens[1] == "ascii") {
                dataMode = DataMode::Ascii;
            } else if (tokens[1] == "binary") {
                dataMode = DataMode::Binary;
            } else {
                // binary_compressed and unknown encodings are unsupported.
                return false;
            }
            hasData = true;
            break;
        } else if (key == "VERSION" || key == "VIEWPOINT") {
            continue;
        } else {
            return false;
        }
    }

    if (!hasData || !hasFields || !hasSizes || !hasTypes) {
        return false;
    }
    if (sizes.size() != fields.size() || types.size() != fields.size()) {
        return false;
    }
    if (!hasCounts) {
        counts.assign(fields.size(), 1U);
    } else if (counts.size() != fields.size()) {
        return false;
    }

    if (!hasHeight) {
        height = 1;
    }
    if (height == 0) {
        return false;
    }
    std::uint64_t pointCount = 0;
    if (hasPoints && hasWidth) {
        if (width > std::numeric_limits<std::uint64_t>::max() / height) {
            return false;
        }
        if (width * height != declaredPoints) {
            return false;
        }
        pointCount = declaredPoints;
    } else if (hasPoints) {
        pointCount = declaredPoints;
        if (pointCount > std::numeric_limits<std::uint64_t>::max() / height) {
            return false;
        }
        width = pointCount / height;
        if (width * height != pointCount) {
            width = pointCount;
            height = 1;
        }
    } else if (hasWidth) {
        if (width > std::numeric_limits<std::uint64_t>::max() / height) {
            return false;
        }
        pointCount = width * height;
    } else {
        return false;
    }
    if (pointCount == 0) {
        return false;
    }

    constexpr std::uint64_t kMaxFieldBytes = 1U << 20U;
    std::vector<std::uint64_t> columnStarts(fields.size(), 0);
    std::vector<std::uint64_t> byteOffsets(fields.size(), 0);
    std::uint64_t totalColumns = 0;
    std::uint64_t strideBytes = 0;
    for (std::size_t index = 0; index < fields.size(); ++index) {
        if (sizes[index] == 0 || sizes[index] > 64 || counts[index] > 4096) {
            return false;
        }
        if (counts[index] >
            std::numeric_limits<std::uint64_t>::max() - totalColumns) {
            return false;
        }
        columnStarts[index] = totalColumns;
        totalColumns += counts[index];
        if (sizes[index] >
            std::numeric_limits<std::uint64_t>::max() / counts[index]) {
            return false;
        }
        const std::uint64_t fieldBytes = sizes[index] * counts[index];
        if (fieldBytes > kMaxFieldBytes ||
            fieldBytes > std::numeric_limits<std::uint64_t>::max() -
                              strideBytes) {
            return false;
        }
        byteOffsets[index] = strideBytes;
        strideBytes += fieldBytes;
    }

    std::size_t xIndex = fields.size();
    std::size_t yIndex = fields.size();
    std::size_t zIndex = fields.size();
    for (std::size_t index = 0; index < fields.size(); ++index) {
        if (fields[index] == "x") {
            if (xIndex != fields.size()) return false;
            xIndex = index;
        } else if (fields[index] == "y") {
            if (yIndex != fields.size()) return false;
            yIndex = index;
        } else if (fields[index] == "z") {
            if (zIndex != fields.size()) return false;
            zIndex = index;
        }
    }
    if (xIndex == fields.size() || yIndex == fields.size() ||
        zIndex == fields.size()) {
        return false;
    }
    for (const std::size_t index : {xIndex, yIndex, zIndex}) {
        if (types[index] != 'F' ||
            (sizes[index] != 4 && sizes[index] != 8) ||
            counts[index] != 1) {
            return false;
        }
    }

    PointCloud::Points loaded;
    if (pointCount > loaded.max_size()) {
        return false;
    }

    if (dataMode == DataMode::Binary) {
        const std::streamoff dataOffset = input.tellg();
        if (dataOffset < 0) {
            return false;
        }
        if (strideBytes == 0 ||
            pointCount >
                std::numeric_limits<std::uint64_t>::max() / strideBytes) {
            return false;
        }
        const std::uint64_t neededBytes = pointCount * strideBytes;
        const std::uint64_t offset = static_cast<std::uint64_t>(dataOffset);
        if (fileSize < offset || fileSize - offset < neededBytes ||
            neededBytes >
                static_cast<std::uint64_t>(
                    std::numeric_limits<std::streamsize>::max())) {
            return false;
        }

        std::vector<unsigned char> buffer(static_cast<std::size_t>(neededBytes));
        input.read(reinterpret_cast<char*>(buffer.data()),
                   static_cast<std::streamsize>(neededBytes));
        if (input.gcount() != static_cast<std::streamsize>(neededBytes)) {
            return false;
        }

        loaded.reserve(static_cast<std::size_t>(pointCount));
        for (std::uint64_t row = 0; row < pointCount; ++row) {
            const unsigned char* base =
                buffer.data() + static_cast<std::size_t>(row * strideBytes);
            const float x = decodeLittleEndianFloating(
                base + byteOffsets[xIndex], sizes[xIndex]);
            const float y = decodeLittleEndianFloating(
                base + byteOffsets[yIndex], sizes[yIndex]);
            const float z = decodeLittleEndianFloating(
                base + byteOffsets[zIndex], sizes[zIndex]);
            loaded.emplace_back(x, y, z);
        }
    } else {
        if (pointCount > fileSize) {
            return false;
        }
        loaded.reserve(static_cast<std::size_t>(pointCount));
        const std::uint64_t xColumn = columnStarts[xIndex];
        const std::uint64_t yColumn = columnStarts[yIndex];
        const std::uint64_t zColumn = columnStarts[zIndex];
        for (std::uint64_t row = 0; row < pointCount; ++row) {
            Eigen::Vector3f point = Eigen::Vector3f::Zero();
            for (std::uint64_t column = 0; column < totalColumns; ++column) {
                std::string token;
                if (!(input >> token)) {
                    return false;
                }
                if (column == xColumn || column == yColumn ||
                    column == zColumn) {
                    double value = 0.0;
                    if (!parseCoordinate(token, value)) {
                        return false;
                    }
                    if (column == xColumn) {
                        point.x() = static_cast<float>(value);
                    } else if (column == yColumn) {
                        point.y() = static_cast<float>(value);
                    } else {
                        point.z() = static_cast<float>(value);
                    }
                }
            }
            loaded.push_back(point);
        }
        std::string extra;
        if (input >> extra) {
            return false;
        }
    }

    output = std::move(loaded);
    return true;
}

inline bool writeBinaryPcdFile(const std::string& path,
                               const PointCloud::Points& points) {
    if (path.empty() || points.empty()) {
        return false;
    }
    if (points.size() >
        std::numeric_limits<std::size_t>::max() / (3U * sizeof(float))) {
        return false;
    }
    const std::size_t dataSize = points.size() * (3U * sizeof(float));
    if (dataSize > static_cast<std::size_t>(
                       std::numeric_limits<std::streamsize>::max())) {
        return false;
    }

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output << "# .PCD v0.7 - Point Cloud Data file format\n"
           << "VERSION 0.7\n"
           << "FIELDS x y z\n"
           << "SIZE 4 4 4\n"
           << "TYPE F F F\n"
           << "COUNT 1 1 1\n"
           << "WIDTH " << points.size() << '\n'
           << "HEIGHT 1\n"
           << "VIEWPOINT 0 0 0 1 0 0 0\n"
           << "POINTS " << points.size() << '\n'
           << "DATA binary\n";
    if (!output) {
        return false;
    }

    std::vector<unsigned char> buffer(dataSize);
    for (std::size_t row = 0; row < points.size(); ++row) {
        const float coordinates[3] = {points[row].x(), points[row].y(),
                                      points[row].z()};
        for (std::size_t component = 0; component < 3; ++component) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &coordinates[component], sizeof(bits));
            unsigned char* destination =
                buffer.data() + (row * 3 + component) * sizeof(bits);
            for (int byte = 0; byte < 4; ++byte) {
                destination[byte] = static_cast<unsigned char>(
                    (bits >> (8 * byte)) & 0xFFU);
            }
        }
    }
    output.write(reinterpret_cast<const char*>(buffer.data()),
                 static_cast<std::streamsize>(buffer.size()));
    output.flush();
    if (!output) {
        return false;
    }
    output.close();
    return output.good();
}

}  // namespace slam::detail
