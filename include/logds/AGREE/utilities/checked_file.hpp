// checked_file.hpp - small text files that are written atomically (temporary file + rename) and carry a trailing FNV-1a checksum: the format of the machine profile and of the plan hints.
#pragma once
#include <cstdint>
#include <string>

namespace logds::AGREE::checked_file {

std::uint64_t fnv1a(const std::string& s);
std::string hex(std::uint64_t v);   // 16 lower-case hex digits
std::string num(double v);          // %.17g: round-trips a double
// Writes `body` + "checksum <hex>\n" to path.tmp and renames it onto `path`; false (and `why` set) on any failure.
bool write_atomic(const std::string& path, const std::string& body, std::string* why);
// Reads a file, verifies the trailing checksum and returns the body (all lines before it).
bool read_checked(const std::string& path, std::string& body, std::string* why);

}  // namespace logds::AGREE::checked_file
