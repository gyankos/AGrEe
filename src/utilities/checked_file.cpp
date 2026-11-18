#include "logds/AGREE/utilities/checked_file.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>

namespace logds::AGREE::checked_file {

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
std::string hex(std::uint64_t v) { char b[32]; std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v)); return b; }
std::string num(double v) { char b[40]; std::snprintf(b, sizeof b, "%.17g", v); return b; }

bool write_atomic(const std::string& path, const std::string& body, std::string* why) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { if (why) *why = "cannot open " + tmp; return false; }
        f << body << "checksum " << hex(fnv1a(body)) << "\n";
        f.flush();
        if (!f) { if (why) *why = "write failed: " + tmp; return false; }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { if (why) *why = "rename failed: " + tmp; return false; }
    return true;
}
// Reads a file, verifies the trailing checksum and returns the body (all lines before it).
bool read_checked(const std::string& path, std::string& body, std::string* why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    const auto p = all.rfind("checksum ");
    if (p == std::string::npos || (p != 0 && all[p - 1] != '\n')) { if (why) *why = "no checksum"; return false; }
    body = all.substr(0, p);
    std::string tail = all.substr(p + 9);
    while (!tail.empty() && (tail.back() == '\n' || tail.back() == '\r')) tail.pop_back();
    if (tail != hex(fnv1a(body))) { if (why) *why = "checksum mismatch (corrupt or edited file)"; return false; }
    return true;
}

}  // namespace logds::AGREE::checked_file
