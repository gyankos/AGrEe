// stream_source.hpp - the Stream layout: a value delivered as a pull-driven cursor of (key, value) batches instead of a materialised tensor (sparse_dispatch.hpp: Cursor / Batch).
// A StreamSource is a RECIPE that can be opened as many times as needed (each open() starts a fresh cursor), so a consumer that reads the value twice, or a backward pass, is not broken
// by a one-shot cursor; the price of a re-open is re-running the producer, which is why the tape emits a Stream only where a single consumer reads it (forward / inference).
// Keys are row-major over the ORIGINAL axes (dims), cells unique; batches need not be sorted (Cursor::sorted says).
#pragma once
#include <functional>
#include <memory>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/row_sparse.hpp"

namespace logds::AGREE {

struct StreamSource {
    coo::Dims dims;
    bool sorted = true;
    std::function<std::unique_ptr<coo::Cursor>()> open;
};

// the stream of a Coo / RowSparse (batches of at most `batch` cells; keys in the original row-major numbering)
std::shared_ptr<StreamSource> stream_of(std::shared_ptr<const coo::Coo> c, std::size_t batch = 65536);
std::shared_ptr<StreamSource> stream_of(std::shared_ptr<const coo::RowSparse> r, std::size_t batch = 65536);
// a stream whose values are mapped batch by batch: fn(keys, in, out, n); the pattern is the producer's (zero-preserving maps only)
using BatchMap = std::function<void(const std::uint64_t* keys, const float* in, float* out, std::size_t n)>;
std::shared_ptr<StreamSource> stream_map(std::shared_ptr<const StreamSource> src, BatchMap fn);
// the whole stream as a Coo (sorted, unique)
coo::Coo stream_to_coo(const StreamSource& s);

}  // namespace logds::AGREE
