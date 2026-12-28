# What the AGrEe editor needs

Linux on x86-64. The editor uses `/proc`, `/sys`, `taskset` and `prctl`; the kernel pairing and the adaptation loop read x86-64 traces. Other systems and ARM have not been tried.

## 1. Always: build and open the editor

**With [mise](https://mise.jdx.dev/)** (see `mise.toml`): `mise install`, `mise bootstrap packages apply`, then `mise run gui` for the editor or `mise run hw` for the hardware fitting experiments. The rest of this page says what those tasks install and why.

### System packages

| What | For | Debian / Ubuntu |
|---|---|---|
| C++23 compiler | everything. Intel `icx`/`icpx`, GCC (13 or newer) or Clang; GCC 13.3 and Clang 18.1 were checked here | `g++`, `clang` or oneAPI |
| CMake ≥ 3.25 | build | `cmake` |
| git | the submodules | `git` |
| Intel oneMKL | **optional**: without it the MKL sparse routes are compiled out | `mise run setup:mkl` or `mise run setup:mkl-pip` |
| util-linux | `taskset`, `lscpu`: every timed job is pinned | `util-linux` (normally present) |
| Python 3.12 – 3.14 | the server. **No Python package is needed** to edit, run a model, run the hardware probes or *Measure the fit* | `python3` |
| A web browser | the page | |

Without root, MKL can come from the pip wheels: `scripts/bootstrap_deps.sh --with-mkl`, then configure with `-DCMAKE_PREFIX_PATH=third_party/mkl_env` and run with `LD_LIBRARY_PATH=third_party/mkl_env/lib MKL_THREADING_LAYER=GNU`.

### C++ libraries (git submodules, built as part of the project)

    git submodule update --init submodules/antlr4 submodules/highway submodules/lemon submodules/yaml submodules/numcpp \
                                submodules/indicators submodules/magic_enum submodules/json

| Submodule | Used for |
|---|---|
| `antlr4` (C++ runtime 4.13) | the AGrEe language; **without it `agree_service` is not built** and there is no editor |
| `highway` | SIMD kernels and the machine probes, dispatched at run time |
| `lemon` | computation graph |
| `yaml` (yaml-cpp) | model and program files |
| `numcpp` | NumCpp backend (header only) |
| `indicators` | progress bars (header only) |
| `magic_enum` | enum names (header only) |
| `json` (nlohmann) | the service protocol (header only) |

`submodules/dynamorio` is only needed to trace kernels for the hardware experiments (`mise run build:dynamorio`; CMake and a C++ compiler, several minutes, once). Without it, *Adapt until converged* traces with `valgrind`, which runs AVX2 at most. The generated parsers (C++ and TypeScript) are committed, so neither Java nor Node is needed to build.

### Build and start

    cmake -S . -B BUILD -DCMAKE_BUILD_TYPE=Release -DLOGDS_BUILD_TESTS=OFF
    cmake --build BUILD --target agree_service probe_machine tune_routes fit_gate probe_kernel_cost
    scripts/run_gui.sh BUILD [model.agree|model.yaml]          # http://127.0.0.1:8765

The compiler comes from `CC` / `CXX`, or from oneAPI when it is found (`scripts/toolchain.py`). The same is done by `mise run build`; GCC 13 and Clang 18 were checked.

| Target | Needed for |
|---|---|
| `agree_service` | the editor itself |
| `probe_machine` | *Run the probes*, *Measure the fit*, the calibration inside *Adapt until converged* |
| `tune_routes`, `fit_gate` | training the decision model (`fit_gate` only for *also the gate*) |
| `probe_kernel_cost` | *Time the kernels*, *Adapt until converged* |

## 2. Per feature

| In the editor | Python packages | Other programs | CMake targets |
|---|---|---|---|
| Edit, check, compile, run, train a model; Tensors; Dashboard | none | | `agree_service` |
| Hardware: probes, replay, *Measure the fit*, constants, route values | none | | + `probe_machine` |
| Hardware: *Time the kernels*, *Predict again* | `tree_sitter`, `tree_sitter_cpp` | | + `probe_kernel_cost` |
| Hardware: *Adapt until converged* | `tree_sitter`, `tree_sitter_cpp` | none needed; with DynamoRIO (`mise run build:dynamorio`) or `valgrind`, plus `objdump`, `nm` (`binutils`), it traces the kernels too | + `probe_kernel_cost`, `probe_machine` |
| Decision model tab: training | `numpy`, `pandas`, `scikit-learn`, `torch`, `PyYAML` (`scipy` comes with scikit-learn) | | + `tune_routes`, `fit_gate` |

The server passes `--python` (the script uses `$PYTHON`) to everything that needs packages, so one environment serves all rows:

    python3 -m venv ~/agree-env
    ~/agree-env/bin/pip install tree_sitter tree_sitter_cpp numpy pandas scikit-learn PyYAML
    ~/agree-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu      # CPU is enough
    PYTHON=~/agree-env/bin/python scripts/run_gui.sh BUILD

### Optional: execution ports of the simulated core

`llvm-mca` (package `llvm`; checked with LLVM 18) lets the hardware probes record which ports each operation class shares. Without it every class keeps its own units, and calibration and adaptation print a warning saying why. A versioned name (`llvm-mca-18`) or `LLVM_MCA=/path` is found too.

With `valgrind` and `nm`/`objdump`, the pairing stage also counts the instructions each compiled kernel executes (Callgrind, one call per case, AVX2 only). `instructions / (issue width x clock)` is the floor under every prediction; without the count there is no floor and the report lists the cause as untested. No root and no Python package is needed for the OS part of the layout (it reads `/sys`).

### Optional: quieter timings

| Setting | Needs |
|---|---|
| `SHIELD=1` | `sudo`, and systemd with cgroup v2 or `cset` (package `cpuset`) |
| `GOVERNOR=1` | `sudo`, and a kernel that exposes the cpufreq governor |

## 3. Models from Python and from C++ (`ide_on_browser`)

C++ programs link `logds_lang` and need nothing beyond section 1. For the Python module (`logds.AGREE.pipeline`), add `submodules/nanobind` (with `git submodule update --init --recursive submodules/nanobind`) and Python's development headers (`python3-dev`), then either

    pip install .                                            # builds the module with scikit-build-core and nanobind, installs numpy scipy pandas PyYAML scikit-learn tqdm
    cmake -S . -B BUILD -DLOGDS_BUILD_PYTHON=ON ... && cmake --build BUILD --target logds_core      # PYTHONPATH=BUILD/python

## 4. Only for developing the editor

| Task | Needs |
|---|---|
| Rebuild the page after editing `web/*.mjs` (`web/build.sh`) | Node with npm; the script installs CodeMirror 6, viz-js and esbuild |
| Browser tests (`web/test_app.py BUILD/agree_service`) | `playwright` and its Chromium (`pip install playwright && playwright install --with-deps chromium`) |
| Regenerate the parsers after a grammar change (`scripts/gen_language.sh`, `gui/language/build_ts.sh`) | Node with npm (`antlr-ng`) |
| C++ unit tests (`-DLOGDS_BUILD_TESTS=ON`) | `submodules/catch2` |
