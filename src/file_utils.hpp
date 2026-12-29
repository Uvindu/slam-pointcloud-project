#pragma once

#include <atomic>
#include <chrono>
#include <fstream>
#include <functional>
#include <string>
#include <thread>

namespace slam::detail {

inline std::string makeTemporarySiblingPath(const std::string& path) {
    static std::atomic<unsigned long long> sequence{0};
    const auto timestamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto threadHash =
        std::hash<std::thread::id>{}(std::this_thread::get_id());
    const auto suffix =
        std::to_string(timestamp) + "-" + std::to_string(threadHash) + "-" +
        std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
    return path + ".tmp-" + suffix;
}

inline bool writeTextFile(const std::string& path, const std::string& content) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(content.data(), static_cast<std::streamsize>(content.size()));
    output.flush();
    if (!output) {
        return false;
    }
    output.close();
    return output.good();
}

}  // namespace slam::detail
