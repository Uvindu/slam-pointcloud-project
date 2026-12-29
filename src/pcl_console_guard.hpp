#pragma once

#include <pcl/console/print.h>

#include <mutex>

namespace slam::detail {

// PCL writes diagnostics (missing files, malformed headers, failed ICP
// correspondence) directly to stdout/stderr through its global console state.
// This library reports failures through return values instead, so keep PCL
// quiet while an internal PCL call is running and restore the caller's
// verbosity afterwards. Calls are serialized because PCL's verbosity setting is
// process-global.
class PclConsoleGuard {
public:
    PclConsoleGuard() : lock_(mutex()) {
        previous_ = pcl::console::getVerbosityLevel();
        if (previous_ != pcl::console::L_ALWAYS) {
            pcl::console::setVerbosityLevel(pcl::console::L_ALWAYS);
        }
    }

    ~PclConsoleGuard() {
        if (previous_ != pcl::console::L_ALWAYS) {
            pcl::console::setVerbosityLevel(previous_);
        }
    }

    PclConsoleGuard(const PclConsoleGuard&) = delete;
    PclConsoleGuard& operator=(const PclConsoleGuard&) = delete;

private:
    static std::mutex& mutex() {
        static std::mutex instance;
        return instance;
    }

    std::unique_lock<std::mutex> lock_;
    pcl::console::VERBOSITY_LEVEL previous_;
};

}  // namespace slam::detail
