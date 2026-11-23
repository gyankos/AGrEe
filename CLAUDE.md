# Standing design decisions (read before changing the dispatcher / decision code)

These were set by the project owner and apply to all future development.

## Identity is a number, never a string (decision path)
* A route is a `RouteKey` (routes.hpp): bits 0-51 the algorithm id (`alg_id(base name)`, FNV-1a, constexpr), bits 52-61 the thread count, bit 62 the permuted-view variant. 0 = none. An expert is `(family id << 1) | bwd` (53 bits); the student's routes are `id | threads << 52`.
* The name -> id conversion happens ONCE, at the edge (configuration, `Request::force`, loading a file or a CSV table): `parse_route()`. The id -> text conversion (`route_name()`) happens ONLY when something is dumped: CSV, report, log, test message.
* Nowhere else may a string be built, compared, hashed or looked up: no `route.rfind("legacy.")` (use `Route::legacy` / `route_is_legacy`), no `base_route()`/`route_key()` round trips, no string maps keyed by route (use `std::map<RouteKey,..>` or sorted vectors), no `std::string` basis/status (use enums, e.g. `Basis`), no `std::string* why` error out-parameters (use enums, e.g. `experts::LoadError`).
* Per-route properties that the decision needs (legacy flag, expert family id, native format, ...) are computed once at registration and stored in `Route`.

## Enums, never string comparisons (everywhere, tests included)
* A closed set of alternatives (operator kind, merge kind, layout, mode, status, test case kind) is an `enum class`; code branches on the enumerator (`switch`, `==`), never on `std::string` / `const char*` equality (no `name == "HadamardProduct"`, no `mode == "ADD"` in a hot or decision path). Strings are parsed ONCE at the edge (YAML, registry, CSV) into the enum.
* When the text of an enumerator is needed (dump, log, test message, file format) use `magic_enum::enum_name(value)` (constexpr, already a project dependency, see CMakeLists.txt) and `magic_enum::enum_cast<E>(text)` at the edge; do not hand-write name tables.

## Model objects
* The experts and the student live in ONE singleton, `experts::DecisionModel`, which owns them (`unique_ptr`). They are set up once at initialisation (`init`, or LOGDS_EXPERTS / LOGDS_STUDENT at registry start), strictly before any query: loading is never part of a decision and never part of a timing. Auto nodes only read (plain pointer loads, no locks, no reference counts). A model may be replaced between experiments only (nobody runs); the old one is simply destroyed.
* Tables that are read many times and written once are flat vectors filled in bulk, sorted once, searched by binary search (or direct index), never node-based maps keyed by strings.

## Decision cost
* No lock, no string and no reference count on the decision's read path: routes are a lock-free snapshot (registration order and by id), the gate mask is keyed by a 128-bit numeric hash of the query structure, feedback is per thread (the auto nodes run sequentially), probe sharing is by numeric id. Small queries (below the size tier) are decided by the piecewise-linear gateway (`experts::Gateway`, Highway, ~150 ns) instead of falling back to the default planner.
* The decision must stay in the microseconds: no per-candidate allocation, no `getenv`, no mutex+string `param()` in loops (cache per decision or per param version), no per-feature map lookup (merge joins over sorted names).
* Keep the complete (slow) path as the fallback behind every fast path, selectable by a parameter, and verify that both give the same picks.

## Dependencies
* A new dependency is not an overhead. Never reject or discount a kernel, model or library because it would add a dependency (vendored under third_party/, linked through logds_deps); judge it on measured time, correctness and maintainability. Highway is already used by six kernels.

## Dependencies
* A new dependency is not an overhead when it is a single-header library (or close to it) with minimal external dependencies of its own and it can give better performance (e.g. ReHLine on Eigen, Highway, already vendored in third_party/). Do not rule such a library out as "a new dependency"; judge it on the measured gain.

## Methodology (from the project's start)
* The result equals the dense reference; report honestly (failures separate from picks that ran); discuss big changes before making them; never exceed ~7 GB RAM; time on the core chosen by `bench_cores.py` (the mechanism of experiments 1a, 1b/c and 3: fastest physical core by measured spin, cpu 0 avoided when other cores exist, isolated preferred, SMT siblings idle, optional shield; `kernel_descriptors/timing_core.py` wraps it, selection exported in `LOGDS_TIMING_CPU`), build/test on another core, never build while timing; one process per timed case; learning uses measured times as labels and structural features as inputs; the owner's suggestions are the last priority when they conflict with measured evidence, but state the evidence.

## Python environment
* ONE Python environment for everything (extraction, probe generation, calibration, learning): `/tmp/pt_env` (torch, numpy, scipy, tree-sitter, tree-sitter-cpp). Install any new package there; never create a second venv, and run the scripts with `/tmp/pt_env/bin/python -I`.

## Machine profile and fingerprint (the profile is trusted only on the machine it was measured on)
* `config/machine.conf` and everything calibrated from it describe ONE machine in ONE state (a VM can land on another host after a restart, and alternates between core-speed states within seconds). `config/machine.fingerprint` (hardware identity: CPU model/flags, cache sizes, page and line size, CPUs, THP; plus the core / DRAM speed ranges seen while profiling) is written with every profile and checked before it is used: `probe_kernel_cost fingerprint` (exit 0 match, 2 none, 3 other hardware, 4 conditions drifted, 5 stages pending), `kernel_descriptors/reprofile.py` measures again (old profile kept as `.bak`).
* The timing harnesses (`validate_costs.py`, `probegen/batch1.py run`) call `reprofile.ensure_profile` first and tag every timing row with the `machine` id; never score timings from one machine against the profile of another, and never assume an old profile or old timings still hold after a restart.
* Every timed case is bracketed by `probe_kernel_cost clock_ref` (ns per vector FMA); cache-resident timings are rescaled to the profile's clock state (`clockref.py`). Require two agreeing sessions before calling a model change an improvement.
* OS page size and cache-line size come from the machine (`sysconf` / the fingerprint), never from the literals 4096 / 64; the chain count is swept, never fixed.
