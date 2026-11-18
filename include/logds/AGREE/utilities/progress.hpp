// progress.hpp - thin wrapper over https://github.com/p-ranav/indicators (replaces Python's tqdm).
//
// The bar is drawn only on an interactive terminal and when not disabled with Progress::set_enabled(false)
// (the executables expose that as --no-progress). Otherwise nothing is drawn and status() prints a plain line, so
// logs and pipes stay readable. Implementation (and the indicators dependency) lives in src/progress.cpp.
#pragma once
#include <memory>
#include <string>

namespace logds::AGREE {

class Progress {
public:
    Progress(std::string label, std::size_t total);
    ~Progress();
    Progress(const Progress&) = delete;
    Progress& operator=(const Progress&) = delete;

    void tick();                          // one more unit done (tqdm's update(1))
    void status(const std::string& line); // tqdm's set_description(line): bar postfix, or a plain log line without a bar
    void finish();                        // completes the bar (also done by the destructor)

    static void set_enabled(bool on);     // global switch, default: on
    static bool bar_visible();            // enabled AND stdout is a TTY

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace logds::AGREE
