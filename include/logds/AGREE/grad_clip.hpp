// grad_clip.hpp - the gradient stabilisers of the tape as ONE configurable policy (they used to be literals).
//
// KEPT from Python, now configurable: every gradient contribution that reaches a tensor is clipped to +-contribution
// (accumulate_grad), and the total gradient of every node to +-node (run_backward). The defaults (2, 5) reproduce the
// previous behaviour bit for bit. GradClip::off() disables both (+-infinity: clip becomes the identity).
//
// Why it matters for the JIT: clipping is a non-linear operation placed BETWEEN the operators of a chain. A rewrite that
// removes an inner node (FusedMergedOp for products / einsum) removes its clip too, so it is equivalent to the nested graph
// only when the clip cannot fire - i.e. when clipping is disabled. JitCompiler therefore performs those merges only for
// GradClip::off(); Sum / Min / Max / Not merges are exact for every policy with node >= contribution (clip_c(clip_n(clip_c(g)))
// == clip_c(g)). The chain / affine / pointwise kernels reproduce the policy stage by stage, so they are exact for any value.
#pragma once
#include <cmath>
#include <limits>

namespace logds::AGREE {

struct GradClip {
    double contribution = 2.0;  // |each contribution accumulated on a tensor|   (accumulate_grad)
    double node = 5.0;          // |total gradient of a node|                     (run_backward)

    static GradClip off() { return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()}; }
    bool active() const { return std::isfinite(contribution) || std::isfinite(node); }
    // clip_contribution(clip_node(clip_contribution(g))) == clip_contribution(g): needed by the merges that drop inner nodes
    bool nested_idempotent() const { return node >= contribution; }
    bool operator==(const GradClip&) const = default;
};

}  // namespace logds::AGREE
