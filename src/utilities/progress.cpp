#include "logds/AGREE/utilities/progress.hpp"

#include <unistd.h>

#include <iostream>

#include <indicators/cursor_control.hpp>
#include <indicators/progress_bar.hpp>

namespace logds::AGREE {

namespace {
bool g_enabled = true;
}

struct Progress::Impl {
    std::unique_ptr<indicators::ProgressBar> bar;
    std::size_t total = 0, done = 0, last_percent = 0;
    bool finished = false;
};

void Progress::set_enabled(bool on) { g_enabled = on; }
bool Progress::bar_visible() { return g_enabled && ::isatty(STDOUT_FILENO); }

Progress::Progress(std::string label, std::size_t total) : impl_(std::make_unique<Impl>()) {
    impl_->total = total;
    if (!bar_visible()) return;
    using namespace indicators;
    indicators::show_console_cursor(false);
    impl_->bar = std::make_unique<ProgressBar>(option::BarWidth{32}, option::Start{"["}, option::Fill{"="}, option::Lead{">"},
                                               option::Remainder{" "}, option::End{"]"}, option::PrefixText{label + " "},
                                               option::ShowElapsedTime{true}, option::ShowRemainingTime{true},
                                               option::ForegroundColor{Color::cyan});
}

Progress::~Progress() {
    finish();
}

void Progress::tick() {
    ++impl_->done;
    if (!impl_->bar || impl_->total == 0) return;
    const std::size_t percent = std::min<std::size_t>(100, impl_->done * 100 / impl_->total);
    if (percent != impl_->last_percent) {  // redraw only when the visible percentage changes
        impl_->last_percent = percent;
        impl_->bar->set_progress(percent);
    }
}

void Progress::status(const std::string& line) {
    if (impl_->bar) impl_->bar->set_option(indicators::option::PostfixText{line});
    else std::cout << line << std::endl;
}

void Progress::finish() {
    if (impl_->finished) return;
    impl_->finished = true;
    if (impl_->bar) {
        impl_->bar->set_progress(100);
        impl_->bar->mark_as_completed();
        indicators::show_console_cursor(true);
    }
}

}  // namespace logds::AGREE
