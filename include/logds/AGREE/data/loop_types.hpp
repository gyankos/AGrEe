// loop_types.hpp - the closed sets of the cycle support (graph_state.hpp), at namespace scope so that magic_enum can reflect them (parsed once at the edge: YAML).
#pragma once
namespace logds::AGREE {
enum class LoopMode { FixedPoint, Recurrence };   // iterate to convergence | run a fixed number of time steps
enum class InputKind { Static, Sequence };        // the same tensor at every step | a leading time axis, step t reads slice t
}  // namespace logds::AGREE
