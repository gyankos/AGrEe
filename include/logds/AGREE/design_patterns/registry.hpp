// registry.hpp - self-registering factories (no hard-coded string->class maps, no macros).
//
// Pattern: every concrete class publishes its own name (static constexpr kName). A
// single inline `AutoRegister*` object per class (no macro, a plain C++ variable)
// runs during static initialisation and inserts a creator for *every compiled-in
// tensor type A* into the per-A Factory singleton. The Factory is a Meyers singleton, so
// there is no static-initialisation-order problem. Adding a new operator therefore
// means: write the class (CRTP base gives it type_name()/shape inference plumbing),
// publish kName, add one `inline const AutoRegisterOp<MyOp> ...;` line. The central
// switch/dictionary of the Python code (op_class_map / opt_mapping) no longer exists.
#pragma once
#include "logds/AGREE/computation_graph/operands/backends.hpp"

namespace logds::AGREE {

template <class Product, class Key, class... CtorArgs>
class Factory {
public:
    using Creator = std::function<std::unique_ptr<Product>(CtorArgs...)>;

    static Factory& instance() {
        static Factory f;
        return f;
    }
    bool add(Key key, Creator c) { return creators_.emplace(std::move(key), std::move(c)).second; }
    bool contains(const Key& key) const { return creators_.contains(key); }
    std::unique_ptr<Product> create(const Key& key, CtorArgs... args) const {
        auto it = creators_.find(key);
        if (it == creators_.end()) return nullptr;
        return it->second(std::forward<CtorArgs>(args)...);
    }
    std::vector<Key> keys() const {
        std::vector<Key> k;
        for (auto& [name, _] : creators_) k.push_back(name);
        return k;
    }

private:
    Factory() = default;
    std::map<Key, Creator> creators_;
};

}  // namespace logds::AGREE
