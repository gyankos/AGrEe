// model_common.hpp - what the learned models of the decision share: the numeric keys (an expert = family id and direction, a student route = route id and threads) and the load-error enum.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <memory>
namespace logds::AGREE::coo::routes::experts {

// Keys are numbers, never strings, wherever a decision reads them: an algorithm is its 52-bit id (FNV-1a of its name, = routes::alg_id), a direction one bit, a thread count the bits above the id.
//   expert key  = (id of the expert's algorithm family << 1) | bwd                       (53 bits)
//   student key = id of the route | (threads << 52)                                       (62 bits)
// The tables are flat vectors filled in bulk, sorted once at load and only read afterwards (binary search).
constexpr std::uint64_t id52(std::string_view name) noexcept { std::uint64_t h = 14695981039346656037ULL; for (unsigned char c : name) { h ^= c; h *= 1099511628211ULL; } return h & ((1ULL << 52) - 1); }
using Key = std::uint64_t;
// why a file could not be loaded: an enum, never a message (to_string gives the text for logs)
enum class LoadError : std::uint8_t { Ok = 0, CannotOpen, NotExperts, NotStudent, BadFeatures, BadExpert, BadExpertKey, BadTimeModel, BadOkModel, BadTree, TruncatedTree, BadStudent, BadLayer, LayerMismatch, OutputWidth, ReadError, NotGateway, BadGateway, BadGatewayClass, BadBinary, BinaryVersion };
const char* to_string(LoadError e);
constexpr Key expert_id(std::uint64_t family_id, int bwd) noexcept { return (family_id << 1) | static_cast<Key>(bwd & 1); }
constexpr Key student_id(std::uint64_t route_id, int threads) noexcept { return route_id | (static_cast<Key>(threads < 1 ? 1 : threads > 1023 ? 1023 : threads) << 52); }

}  // namespace logds::AGREE::coo::routes::experts
