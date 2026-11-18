// ioc.hpp - a small Inversion-of-Control container with constructor auto-wiring.
//
//   struct Foo { using Dependencies = ioc::Deps<Bar, Baz>;
//                Foo(std::shared_ptr<Bar>, std::shared_ptr<Baz>); };
//   ioc::Container c;
//   c.singleton<Bar>();                       // auto-wired through Bar::Dependencies
//   c.instance<Baz>(my_baz);                  // pre-built object
//   c.singleton<Iface>([](ioc::Container&){ return std::make_shared<Impl>(); });
//   auto foo = c.singleton<Foo>().resolve<Foo>();
//
// The dependency *graph* is declared by types (Dependencies aliases) and checked by the
// compiler; the container only owns lifetimes. No macros, no strings.
#pragma once
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeindex>
#include <unordered_map>

namespace logds::AGREE::ioc {

template <class... Ds>
struct Deps {};

class Container {
public:
    template <class T>
    Container& instance(std::shared_ptr<T> obj) {
        providers_[typeid(T)] = Provider{[obj](Container&) { return std::static_pointer_cast<void>(obj); }, obj, true, false};
        return *this;
    }
    // singleton built by a user supplied factory
    template <class I>
    Container& singleton(std::function<std::shared_ptr<I>(Container&)> make) {
        providers_[typeid(I)] = Provider{[make](Container& c) { return std::static_pointer_cast<void>(make(c)); }, nullptr, true, false};
        return *this;
    }
    // singleton auto-wired through Impl::Dependencies
    template <class I, class Impl = I>
    Container& singleton() {
        providers_[typeid(I)] = Provider{[](Container& c) { return std::static_pointer_cast<void>(std::shared_ptr<I>(autowire<Impl>(c))); }, nullptr, true, false};
        return *this;
    }
    template <class I, class Impl = I>
    Container& transient() {
        providers_[typeid(I)] = Provider{[](Container& c) { return std::static_pointer_cast<void>(std::shared_ptr<I>(autowire<Impl>(c))); }, nullptr, false, false};
        return *this;
    }

    template <class T>
    std::shared_ptr<T> resolve() {
        auto it = providers_.find(typeid(T));
        if (it == providers_.end()) throw std::logic_error(std::string("IoC: nessuna registrazione per ") + typeid(T).name());
        Provider& p = it->second;
        if (p.cached) return std::static_pointer_cast<T>(p.cached);
        if (p.resolving) throw std::logic_error(std::string("IoC: dipendenza circolare su ") + typeid(T).name());
        p.resolving = true;
        std::shared_ptr<void> made;
        try { made = p.make(*this); } catch (...) { providers_.at(typeid(T)).resolving = false; throw; }
        Provider& q = providers_.at(typeid(T));  // map may have rehashed while resolving dependencies
        q.resolving = false;
        if (q.singleton) q.cached = made;
        return std::static_pointer_cast<T>(made);
    }

private:
    struct Provider {
        std::function<std::shared_ptr<void>(Container&)> make;
        std::shared_ptr<void> cached;
        bool singleton = true;
        bool resolving = false;
    };

    template <class Impl, class... Ds>
    static std::shared_ptr<Impl> construct(Container& c, Deps<Ds...>) {
        return std::make_shared<Impl>(c.resolve<Ds>()...);
    }
    template <class Impl>
    static std::shared_ptr<Impl> autowire(Container& c) {
        if constexpr (requires { typename Impl::Dependencies; }) return construct<Impl>(c, typename Impl::Dependencies{});
        else return std::make_shared<Impl>();
    }

    std::unordered_map<std::type_index, Provider> providers_;
};

}  // namespace logds::AGREE::ioc
