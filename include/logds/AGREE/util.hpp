// util.hpp - tiny generic helpers: insertion-ordered map (Python dict semantics) and TypeList.
#pragma once
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace logds::AGREE {

template <class V>
class OrderedMap {
public:
    bool contains(const std::string& k) const { return index_.contains(k); }
    std::size_t size() const { return items_.size(); }
    V& at(const std::string& k) { return items_.at(index_.at(k)).second; }
    const V& at(const std::string& k) const { return items_.at(index_.at(k)).second; }
    void set(const std::string& k, V v) {
        auto [it, inserted] = index_.try_emplace(k, items_.size());
        if (inserted) items_.emplace_back(k, std::move(v));
        else items_[it->second].second = std::move(v);
    }
    auto begin() { return items_.begin(); }
    auto end() { return items_.end(); }
    auto begin() const { return items_.begin(); }
    auto end() const { return items_.end(); }

private:
    std::vector<std::pair<std::string, V>> items_;
    std::unordered_map<std::string, std::size_t> index_;
};

template <class... Ts>
struct TypeList {};

}  // namespace logds::AGREE
