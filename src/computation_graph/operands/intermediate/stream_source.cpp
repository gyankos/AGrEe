#include "logds/AGREE/computation_graph/operands/intermediate/stream_source.hpp"
#include <algorithm>

namespace logds::AGREE {
namespace {

// sorted keys of a Coo in the ORIGINAL numbering (the stored order is the original one unless the Coo was reordered)
class CooCursor final : public coo::Cursor {
public:
    CooCursor(std::shared_ptr<const coo::Coo> c, std::size_t batch) : c_(std::move(c)), batch_(std::max<std::size_t>(batch, 1)) {
        dims = c_->dims;
        const auto o = c_->order(); identity_ = true;
        for (std::size_t l = 0; l < o.size(); ++l) if (o[l] != static_cast<int>(l)) identity_ = false;
        sorted = identity_;
        if (!identity_) kbuf_.resize(batch_);
    }
    bool next(coo::Batch& b) override {
        const std::size_t n = c_->nnz();
        if (pos_ >= n) return false;
        const std::size_t m = std::min(batch_, n - pos_);
        if (identity_) b.keys = c_->key.data() + pos_;
        else { for (std::size_t i = 0; i < m; ++i) kbuf_[i] = c_->original_key(pos_ + i); b.keys = kbuf_.data(); }
        b.vals = c_->val.data() + pos_; b.n = m; pos_ += m; cells += m; peak_batch_cells = std::max(peak_batch_cells, m);
        return true;
    }
private:
    std::shared_ptr<const coo::Coo> c_; std::size_t batch_, pos_ = 0; bool identity_ = true; std::vector<std::uint64_t> kbuf_;
};

// the cells of the stored rows of a RowSparse (row keys are over the prefix axes: cell = row * tail + j)
class RowsCursor final : public coo::Cursor {
public:
    RowsCursor(std::shared_ptr<const coo::RowSparse> r, std::size_t batch) : r_(std::move(r)) {
        dims.assign(r_->dims.begin(), r_->dims.end());
        const std::size_t tail = static_cast<std::size_t>(r_->tail);
        rows_per_batch_ = std::max<std::size_t>(1, batch / std::max<std::size_t>(tail, 1));
        k_.resize(rows_per_batch_ * tail);
    }
    bool next(coo::Batch& b) override {
        const std::size_t nr = r_->rows(), tail = static_cast<std::size_t>(r_->tail);
        if (pos_ >= nr || tail == 0) return false;
        const std::size_t m = std::min(rows_per_batch_, nr - pos_);
        for (std::size_t i = 0; i < m; ++i) for (std::size_t j = 0; j < tail; ++j) k_[i * tail + j] = r_->row[pos_ + i] * tail + j;
        b.keys = k_.data(); b.vals = r_->data.data() + pos_ * tail; b.n = m * tail;
        pos_ += m; cells += b.n; peak_batch_cells = std::max(peak_batch_cells, b.n);
        return true;
    }
private:
    std::shared_ptr<const coo::RowSparse> r_; std::size_t rows_per_batch_ = 1, pos_ = 0; std::vector<std::uint64_t> k_;
};

class MapCursor final : public coo::Cursor {
public:
    MapCursor(std::unique_ptr<coo::Cursor> in, BatchMap fn) : in_(std::move(in)), fn_(std::move(fn)) { dims = in_->dims; sorted = in_->sorted; unique = in_->unique; }
    bool next(coo::Batch& b) override {
        coo::Batch ib;
        if (!in_->next(ib)) return false;
        if (buf_.size() < ib.n) buf_.resize(ib.n);
        fn_(ib.keys, ib.vals, buf_.data(), ib.n);
        b.keys = ib.keys; b.vals = buf_.data(); b.n = ib.n; cells += ib.n; peak_batch_cells = std::max(peak_batch_cells, ib.n);
        return true;
    }
private:
    std::unique_ptr<coo::Cursor> in_; BatchMap fn_; std::vector<float> buf_;
};

}  // namespace

std::shared_ptr<StreamSource> stream_of(std::shared_ptr<const coo::Coo> c, std::size_t batch) {
    auto s = std::make_shared<StreamSource>();
    s->dims = c->dims;
    { const auto o = c->order(); bool id = true; for (std::size_t l = 0; l < o.size(); ++l) if (o[l] != static_cast<int>(l)) id = false; s->sorted = id; }
    s->open = [c, batch] { return std::unique_ptr<coo::Cursor>(new CooCursor(c, batch)); };
    return s;
}
std::shared_ptr<StreamSource> stream_of(std::shared_ptr<const coo::RowSparse> r, std::size_t batch) {
    auto s = std::make_shared<StreamSource>();
    s->dims.assign(r->dims.begin(), r->dims.end()); s->sorted = true;
    s->open = [r, batch] { return std::unique_ptr<coo::Cursor>(new RowsCursor(r, batch)); };
    return s;
}
std::shared_ptr<StreamSource> stream_map(std::shared_ptr<const StreamSource> src, BatchMap fn) {
    auto s = std::make_shared<StreamSource>();
    s->dims = src->dims; s->sorted = src->sorted;
    s->open = [src, fn] { return std::unique_ptr<coo::Cursor>(new MapCursor(src->open(), fn)); };
    return s;
}
coo::Coo stream_to_coo(const StreamSource& s) { auto c = s.open(); return coo::drain(*c); }

}  // namespace logds::AGREE
