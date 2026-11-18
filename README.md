# logds / AGREE — C++23 port

Port of the Python package `logds.AGREE` (tape autodiff over a DAG with fuzzy/boolean operators, optimisers, losses).
All library classes live in **`namespace logds::AGREE`** (headers under `include/logds/AGREE/`); every Python script of the
package root is a separate executable.

## Layout
(one class → one file)

```
include/logds/AGREE/                       (src/ mirrors this tree: the .cpp of a header sits at the same relative path)
  AGREE.hpp                                umbrella header (the foundation layer)
  hw/                                      memory_budget, scratch, machine, calibrate, machine_profile (save/load_profile)
  utilities/                               npy, numpy_random, aligned, OrderedMap, yaml_util, progress, simd_pragma, params, checked_file
  design_patterns/                         ioc, registry
  data/                                    model_config
  computation_graph/
    operands/                              tensor, operand_cache, backends.hpp
      structures/ data/                    shape; npy_io
      backends/{numcpp,std,torch}/         Backend<A> (backend.hpp); NumCppBackend (2-D), StdBackend + NdVec (nd_vec_tensor.hpp, rank-agnostic), TorchBackend (optional)
      intermediate/                        the REPRESENTATIONS: sparse_coo (Coo + lazy CSF views), csf (tree, view, tuning), row_sparse, float_buf
    components/
      losses/  optimizers/                 8 losses; AdamW, SGDMomentum, AdaGrad, GradMax, RMSprop, Lion, NSLion
      nodes/                               43 operators (<Name>Op.hpp, self-registering) + Jit*Op fused operators + JitCompiler
        maths/                             activations, simd_kernels, tape_simd, dense_kernels (GEMM / element-wise loops)
        ForeSum/                           the automatic einsum route decision (EinsteinSumOp's `auto`)
          einsum_engine, case_features, plan_hints, sparse_dispatch
          ai/                              DecisionModel (singleton owner), students, gateway, gate_meta, learned_prior, tune, experts/{experts,cart,route_tree,gbm}
          equation/ compiled/              equation, canon, einsum_equation, einsum_path (planner); compiled/tape.hpp (the einsum tape)
          routes/                          algorithm, algorithms, routes, run_params, algorithms/*.hpp (traits + kernels of each route; registered in src/.../routes/algorithms/*.cpp -> object library logds_routes)
          kernels/<family>/                batched, chainsp, dense, mkl, outer, sddmm, spgemm, star, tspmm (+ _simd); csf_kernels, sparse_coo_kernels (the operations on the representations)
    graph/                                 graph_state (Lemon SmartDigraph), graph_loader
  grad_engine/                             gradient_tape, tape_builder, grad_clip, checkpoint, config, trainer
src/                      non-template code only (.cpp), built into liblogds_agree.a
src/examples/             the drivers (one executable each, ports of the Python root scripts): main, gradcheck, test_jit, ...
tests/                    Catch2 unit tests (logds_tests): test_proposals (P1-P9), test_merge (merge pass + einsum planner), test_grad_clip
src/python/bindings.cpp   nanobind module (logds.AGREE.pipeline._core)
python/logds/AGREE/       the Python package (pyproject.toml): pipeline (bindings), models, train_models, data_gen, experiments, oracles, tests, parities - see python/logds/AGREE/README.md
```
Operators, losses and optimisers are templates on the tensor type, hence header-only; everything else has a `.cpp`.

## Drivers (↔ Python scripts)

| executable | Python | notes |
|---|---|---|
| `main` | `main.py` | 3 trainings × 10100 steps + AdamW/GradMax dormant-ReLU experiment; `--config`, `--resume`, `--resume-demo`, `--checkpoint`, `--dot`, `--backend`, `--no-progress` |
| `multiclause` | `multiclause.py` | NSLion multi-clause graph, progress bar with live postfix |
| `benchmark_nesy` | `benchmark_nesy.py` | classic vs NeSy, then saves the learned model and verifies it cold (`--model-out`) |
| `integration_test` | `integration_test.py` | Stack → ScalarAlgebra → Aggregate (std backend: rank 3) |
| `err_arch` | `err_arch.py` (old zip) | geometric error caught at build time |
| `gradcheck` | – | finite-difference test of 30 operator cases |

Progress bars use [indicators](https://github.com/p-ranav/indicators) instead of tqdm: drawn only on a TTY, otherwise sparse plain lines.

## Build

Dependencies (lemon, NumCpp, yaml-cpp, indicators, nanobind, Catch2) are git submodules (`.gitmodules`, same layout as the MetaTensor project):
```
git submodule update --init --recursive        # -> submodules/…   (or scripts/bootstrap_deps.sh -> third_party/, used as fallback)
cmake -S . -B build && cmake --build build -j2
ctest --test-dir build --output-on-failure     # every Catch2 TEST_CASE + gradcheck, test_jit, integration_test
./build/logds_tests "[P6]"                      # Catch2 filters by tag: [proposals] [P1]..[P9] [merge] [jit] [clip]
./build/main --no-progress
```
CMake options: `LOGDS_USE_SUBMODULES` (ON), `LOGDS_WITH_TORCH` (OFF; `-DTorch_DIR=…/libtorch/share/cmake/Torch`, optional
`-DLOGDS_CUDA_ROOT=…`; tested on libtorch 2.12.0 **CPU** only, CUDA not tested - see "Torch backend" below), `LOGDS_BLAS` (AUTO: MKL if installed, else OpenBLAS, else the built-in kernel), `LOGDS_OPENMP` (OFF), `LOGDS_MARCH_NATIVE` (OFF), `LOGDS_BUILD_PYTHON` (OFF), `LOGDS_BUILD_EXAMPLES` (ON), `LOGDS_BUILD_TESTS` (ON, Catch2 v3 from submodules/Catch2, third_party/Catch2 or find_package). Compilers are not hard-coded: pass
`-DCMAKE_CXX_COMPILER=g++-13` etc. (GCC ≥ 13 / Clang ≥ 17 for C++23). Use `-j2`: the header-only operators are heavy to compile.
Torch backend (`-DLOGDS_WITH_TORCH=ON`): verified with libtorch 2.12.0+cpu (GCC, cxx11 ABI): `tests/test_torch_backend.cpp` compares every primitive with the std
backend (broadcasting, reductions, structure ops, gather/scatter, einsum with 1-3 operands) and runs a graph with Linear / activations / sums / products / min on both
backends and with the JIT on torch tensors; `gradcheck` runs its 30 finite-difference cases on std AND torch. Not verified: CUDA devices (tensors are created on the
default CPU device; a GPU run needs a libtorch CUDA build and device placement in `TorchBackend::from_vector`, which is not implemented), pointwise single-loop fusion
(std backend only, by design).
The NumCpp backend is 2-D only (rank ≥ 3 is rejected); use `--backend std` for higher ranks.

## Python (nanobind)
```
python -m venv .venv && source .venv/bin/activate
pip install -e .                       # scikit-build-core builds the nanobind module through CMakeLists.txt (needs a C++23 compiler); add ".[torch]" / ".[gbm]" for the extras
pip install -e . -C wheel.cmake=false  # training / experiments / models only: no C++ build, no compiler
python -m pytest                       # python/logds/AGREE/tests; the end-to-end test of the C++ module runs as `python -m logds.AGREE.tests.test_agree`
```
Without pip, by hand: `cmake -S . -B build -DLOGDS_BUILD_PYTHON=ON && cmake --build build --target logds_core -j2`, then `PYTHONPATH=build/python python -m logds.AGREE.tests.test_agree`.
`from logds import AGREE as agree` exposes `TapeBuilder(backend)`, `make_loss(backend, name, **p)`, `randn(backend, shape, seed)`; the
tape offers `forward/transform/add_loss/backward*/create_optimizer/tensor_data/tensor_grad/jit_report/to_dot` and
`TapeBuilder.build(optimize=True)` runs the JIT. Only the C++ backends are available (`std`, `numcpp`, `torch` if compiled in);
Python-implemented backends (numpy/pytorch objects subclassing Backend) were NOT done: they would need a `Backend<nb::object>` that
calls back into Python for each of the ~45 primitives (feasible because the engine is templated on the tensor type, but slow and the
single-loop JIT kernel only exists for the C++ `std` backend). Tensors cross the boundary as float32 NumPy arrays (copies).

## JIT (`build(optimize=true)`)
Fusions (all verified equal to the un-fused graph by `test_jit`): chains (Linear→act, Sigmoid→Slice→And/Or→Logit), algebraic folding of
`[CellWiseSum]→ScalarAlgebra…`, and single-loop pointwise kernels `[Linear|EinsteinSum|Conv1D]→unary stages` (std backend).
Gradient clipping is a policy (`GradClip{contribution=2, node=5}`, default = Python; `builder.set_grad_clip(GradClip::off())` / Python
`b.set_grad_clip(None, None)`, set it BEFORE `build`). Merge pass (`FusedMergedOp`, `test_merge`): trees of one associative n-ary family collapse into
ONE explicit operator: CellWiseSum, Goedel And/Or (ties keep going to the leftmost operand), `not(not(x))→x` (exact with the default clipping), and, **only
with clipping OFF**, Hadamard/ProductAnd, ProductOr and EinsteinSum trees (a clip on a removed inner node would change the gradient; the einsum equation is REWRITTEN),
evaluated through a cost-based query plan (`computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp`: join order by dynamic programming over the label sizes + projection push-down).
The gain is memory (the intermediate tensors and their gradients disappear; the backward recomputes partial contractions) and, for einsum, the
freedom to re-associate. Reductions/normalisations and unary-stage+binary mixes such as Hadamard(Sigmoid(z), y) are NOT fused. See DISCREPANCIES.md.

## Performance layer (GEMM, OpenMP, in-place buffers)
CMake: `-DLOGDS_BLAS=AUTO|OFF|OPENBLAS|MKL` (default AUTO; GEMM of the std / NumCpp backends; `OFF` = built-in cache-blocked kernel; `LOGDS_BLAS_LIBRARY`,
`LOGDS_BLAS_INCLUDE_DIR`, `LOGDS_BLAS_SYMBOL_PREFIX=scipy_` select e.g. the pip wheels `scipy-openblas32` / `mkl-devel`), `-DLOGDS_OPENMP=ON`
(parallel element-wise loops; with MKL set `MKL_THREADING_LAYER=GNU` so that MKL and the compiler share libgomp), `-DLOGDS_MARCH_NATIVE=ON` (benchmarks only).
`Release` builds use `-O3` (nanobind's `-Os` is disabled for the module). Threads: `logds.AGREE._core.set_threads(n)` (OpenMP + BLAS) and `set_torch_threads(n)`.
In-place mode is a **JIT pass** (`build(true)` switches it on for the builder's backend; `LOGDS_NO_INPLACE=1` disables it) and works on all three backends:
temporaries are overwritten by move (`b.exp(b.neg(x))` allocates once), node outputs and gradients keep their buffers across steps (gradients are zero-filled, not
re-created), gradient accumulation is one fused pass (`add_clipped_`), and `Linear` accumulates `dW += Xt.dY`, `dX += dY.Wt` inside the GEMM (beta = 1) when the
contribution clip is off. The torch backend is copy-on-write (a tensor shared with a view or another handle is cloned before it is mutated). Tests: `tests/test_inplace.cpp`.

Further JIT-time optimisations (all exact up to float rounding, all covered by tests):
* **Fused activations** (`act_sigmoid/tanh/gelu` + their gradients) with a vectorised `fast_exp` (Cephes, relative error <= 3e-7); GELU keeps the +-20 exponent clip.
* **Topological order from the Lemon `SmartDigraph`**: execution order = node-id order (valid by construction, checked once in O(E), cached); no cycle detection on the
  execution path (`acyclic()` only after JIT contraction). The order differs from networkx' generations, which only changes the float summation order of gradients with >= 3 consumers.
* **Layer schedule** (`GraphState::layers()`, opt-in `LOGDS_LAYERS=1` or `tape->set_layer_parallel(true)`): nodes of one DAG layer run concurrently (OpenMP; BLAS is made single-threaded
  inside the region). Backward parallelises only layers whose nodes share no input tensor. On the 2-core test machine it gains almost nothing (layers are 2 nodes wide); it is meant for wide graphs / many cores.
* **In-place optimisers** (all seven), **Conv1D** (GEMM into the persistent output, GEMM-accumulate in backward) and loss gradients (temporaries reused through the rvalue layer) in JIT mode.
* **Run-time SIMD dispatch** (`backends/simd_kernels.{hpp,cpp}`, GCC `target_clones`): the activation, exp, log and column-sum kernels pick AVX-512 / AVX2 / baseline at load time, so a binary built without `-march=native` is not 6-8x slower on these loops. `fast_log` (Cephes, <= 4e-7) joins `fast_exp`.
* **Column sums** (bias gradients) are one vectorised pass with the textbook summation order (26x faster than the NumCpp reduction).
* **Installing MKL.** CMake locates oneMKL through its official `MKLConfig.cmake` (`find_package(MKL CONFIG)`), so one flag is enough (`-DLOGDS_MKL=AUTO|ON|OFF`, default AUTO; the explicit `LOGDS_MKL_ROOT` / `LOGDS_BLAS_*` variables still win). With root: add Intel's oneAPI apt repository ([guide](https://www.intel.com/content/www/us/en/docs/oneapi-toolkit/installation-guide-linux/latest/install-oneapi-toolkit-with-apt.html)), `sudo apt install intel-oneapi-mkl-devel` (several GB), then `source /opt/intel/oneapi/setvars.sh` or `-DCMAKE_PREFIX_PATH=/opt/intel/oneapi/mkl/latest`. Without root: `scripts/bootstrap_deps.sh --with-mkl` (pip wheels `mkl` + `mkl-devel`, which ship the same `MKLConfig.cmake`) and `-DCMAKE_PREFIX_PATH=third_party/mkl_env`. Run with `MKL_THREADING_LAYER=GNU` (and `LD_LIBRARY_PATH` set to the MKL `lib` directory for the pip install). Without MKL the sparse routes `plan.*.mkl_spmm` and `batched.mkl.*` are compiled out and results/timings differ. [CMake config reference](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-macos/2023-0/cmake-config-for-onemkl.html).
* **MKL** works as GEMM provider (`-DLOGDS_BLAS=MKL -DLOGDS_BLAS_LIBRARY=.../libmkl_rt.so.3 -DLOGDS_BLAS_INCLUDE_DIR=...`, run with `MKL_THREADING_LAYER=GNU`); measured 8-10 % faster end to end than OpenBLAS (numcpp/jit, L4 H128 B2048, 1 thread) and now the AUTO default whenever it is installed.
* **Single-pass element-wise kernels** (`ops/ew_fused.hpp`, `simd_kernels`): n-ary CellWiseSum / HadamardProduct / ProductAnd and the merged JIT operators read each operand once, block by block (1024 floats stay in L1) and write the persistent output; the product gradient of all inputs is computed in one sweep. Sigmoid / Tanh / GELU write into persistent buffers and accumulate their gradient in one pass (`act_*_into`, `act_*_grad_acc_`). Bit-identical to the generic path (`[ew]`, `[inplace]` tests); std / NumCpp only (raw contiguous storage, `Backend::raw`).
* **Lazy gradient reset** (`Tensor::grad_stale`): in JIT mode a step does not clear the gradient buffers any more; they are marked stale and the first contribution overwrites them (GEMM with beta = 0, copy instead of add; on the torch backend the gradient simply becomes the contribution, copy-on-write keeps it safe). Tensors that receive nothing are zeroed at the end of backward (`GradientTape::materialize_grads`), so every gradient holds real values after a backward pass. The old reset also visited a tensor once per consumer; it cost ~12 ms of a 72 ms step (144 `zero_` calls) and was the largest part of the gap to LibTorch eager.
* **Probing**: `bench_scalability --probe BASE` writes `BASE_alloc.csv` (per step: operator-new count / MB, ATen allocator count / MB, minor page faults, max RSS) and `BASE_ops.csv` (per top-level ATen / autograd operator: calls and ms per step) for every engine, with the counting allocator installed only in this mode. `LOGDS_PROFILE=1` prints the per-operator-type time of our own tape.
* **Profiling**: `tape->profile(true); ...; tape->profile_report()` prints wall time per operator type; `bench_scalability` with `LOGDS_ALLOC_STATS=1` prints allocations / MB / page faults per step and that profile.
* **Epilogue fusion** (`Backend::act_bias_into`, `FusedChainOp`): in a `Linear -> Sigmoid | Tanh | GELU` chain the GEMM result is combined with the bias and the activation in ONE sweep (`act(pre + bias)`), instead of a bias pass followed by an activation pass. Bit-identical to the two passes (`[epilogue]` tests). For Sigmoid / Tanh the pre-activation is never read again (their backward uses the output), so it lives in a per-thread **scratch buffer shared by every chain of the same shape** (one hot tensor instead of one per layer). `LOGDS_NO_EPILOGUE=1` switches it off. Measured: batch 2048 fwd+bwd best-of-run ~57-59 ms vs ~61-63 ms (about 5 %); at batch 8192 the difference is inside the noise.
* **Single-pass unary kernels** (`Backend::unary_into`, `unary_grad_acc_`): ReLU, LeakyReLU, Square, Exp (clip +-15) and SiLU write into a persistent output and accumulate their clipped gradient in one pass (std / NumCpp; tests `[unary]`). The previous composite forms allocated 3-6 temporaries per call.
* Latest grid (`scalability_results.csv`, Python harness, MKL build, vs the best TorchScript variant, fwd+bwd): faster in 17 of 18 configurations at 1 thread and 18 of 18 at 2 threads. The one loss (batch 2048, L4 H128, 1 thread: 64.3 ms vs 64.0 ms, eager PyTorch 56.3 ms) is a tie with TorchScript and ~14 % behind eager through the Python harness (the C++ driver measures ~53-56 ms there). Large-batch wins are 0.78-0.97 of the TorchScript time, i.e. small.
* The tape resets gradients **after** the forward sweep (was: before), so gradient buffers are sized from the current step; a tape fed with a different batch size now works (it raised a broadcast error before).
* The single-loop **pointwise fusion** (std only) is OFF by default (`LOGDS_POINTWISE=1` or `jit_options().pointwise = true`): measured slower than the un-fused graph (L4 H128 B2048: 115 ms vs 50 ms).
* Threads: libgomp and a pthread BLAS both spin-wait, so with 2+ threads set `OMP_WAIT_POLICY=passive` (the benchmark driver does). Not applicable above the machine's core count.

## Einstein sums: dense GEMM plans, CSF multiway join, factorised plans (`backends/einsum_exec.cpp`, `backends/csf.cpp`)

`NdVec::einsum(eq, ops, mask)` (std and NumCpp backends) chooses between three evaluation strategies by a cost model fed with the
**measured** density of the operands that the JIT flagged as possibly sparse:

| strategy | what it is | when |
|---|---|---|
| `dense` | pairwise contractions along the planner's tree (`computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp`, projection push-down), each pair a batched GEMM after a transposition; unary reductions are contiguous sums; tiny per-batch problems skip the library call | default; also whenever conversion would cost more than it saves |
| `multiway` | Compressed Sparse Fibers (Smith et al. 2017) + one **leapfrog / sort-merge multiway join** over all operands: fibres are intersected with galloping seeks driven by the smallest one, dense operands are random-accessed, dense-only output labels become an inner `out_row += x * dense_row` loop, operands sharing no label form components joined independently and combined by a Cartesian product (ascending size) | cyclic / star-like queries (triangle, mttkrp) at low density |
| `factorised` | variable elimination: the planner's pairwise tree is evaluated bottom-up, every step re-enters the dispatcher, so each step is a GEMM or a CSF join according to the density measured on *its* inputs | acyclic chains where the multiway join would multiply work (`nnz * a * c` instead of `nnz * a + b * a * c`) |

JIT: `JitCompiler::annotate_sparsity` marks which einsum operands can be sparse at all (zero-preserving producers only); the mask travels with
the kernel (`einsum_hinted`). Operands the JIT knows to be dense are never scanned. At run time a ~1k-element strided sample rejects clearly dense
operands, then one fused pass gives nnz and finite-ness. **Non-finite data always takes the dense path** (a skipped `0 * Inf` would hide a NaN).
Modes: `LOGDS_EINSUM=auto|dense|sparse|reference`; `NdVec::last_einsum_report()` returns path, strategy and the three cost estimates.

Correctness contract (tests `[einsum]`, `tests/test_einsum.cpp`): every strategy equals `NdVec::einsum_reference`
(bit-identical for a single-component multiway join - same summation order; to rounding for GEMM / re-associated / factorised plans) and, with
`-DLOGDS_WITH_TORCH=ON`, `torch::einsum` and torch autograd (values and parameter gradients, plain tape == JIT tape).

Statistics (database-style): operands are described by nnz **and** a per-axis marginal occupancy sketch (fraction of non-empty slices, from a
stratified row sample of <= 64k elements, Chao2 incidence estimator for the inner axis). The expected join size uses an Erdos-Renyi model inside
the occupied support box, `P[bound labels have a non-zero below] = prod(occ) * (1 - exp(-cells_below * rho_box))`, so clustered patterns are
costed differently from uniform ones (ablation: `LOGDS_EINSUM_NO_OCC=1`). Intermediate densities of the factorised plan use
`1 - (1 - rho_a rho_b)^K` for K summed cells. A scan-floor rule skips all analysis when the conversion scan alone would exceed the dense estimate.

Measured (1 thread, float32, `bench_einsum` vs `python/logds/AGREE/experiments/benchmarks/bench_einsum.py`, JIT tapes, 35 forward cases, uniform-random sparsity;
raw: `einsum_benchmark.csv`): 0 correctness violations in 717 rows (`check_err` <= 5e-5). `auto` is within 1% of the engine's own dense mode at the
median (worst 1.8x, `triangle` at 3-10 %, where the model still picks sparse too eagerly). Against the best PyTorch variant (eager, TorchScript,
pre-converted `torch.sparse` COO) the forward pass is faster or equal in 13/35 cases: `mttkrp` about 2x, `triangle` at <= 1 % 0.47-0.67x; it loses
2-3x at 0.3-1 % density in `matmul`/`ttm`/`chain3`, and fwd+bwd is slower in most cases (1.2-6x; no sparse backward kernel). Why: with the tensor
already in CSF, the join alone takes 0.23 / 0.62 / 1.75 ms for matmul 2048x512x256 at 0.3 / 1 / 3 % (PyTorch `sparse.mm`: 0.63 / 1.05 / 2.5 ms), but
dense-stored data is converted on every call (1.0-2.7 ms per 1M elements, about the cost of the dense GEMM it replaces) while PyTorch's COO timing
excludes conversion. Persisting sparse tensors between graph nodes (sparse outputs, data loaded directly as CSF) is the open lever; today a
sparse intermediate lives only inside one factorised einsum, between nodes tensors are dense. This machine is memory-bound and noisy (+-30 % between
processes); the sweep reports medians.

## Sparse einsum on COO inputs (`computation_graph/operands/intermediate/sparse_coo.*`, `computation_graph/operands/intermediate/csf.*`)

Sparse tensors arrive as COO and are never densified. `coo::Coo` is **one allocation**, `[keys u64 | vals f32 | slack]`, holding the entries
sorted by a packed row-major key in the order of the loop nest the query plan chose (`order()`). The CSF index (idx/ptr per level) is a function of
the pattern and that order only; it is built in one pass into the slack of the same block and cached (values are read in place, nothing is copied,
so a parameter whose values change keeps its index). The plan sorts a tensor **once, in place**, only if the loop order disagrees with the stored
order (`reorder()`, in-place American-flag radix by default; stable LSD radix and `std::stable_sort` are variants; the LSD scratch is transient).
The loop order follows the stored orders of the sparse operands (largest first) inside the join's three classes (sparse-owned output labels,
contracted labels, dense-owned output labels), so most plans re-store nothing. A NumCpp-only variant (`NcCoo`, `nc::NdArray` storage, built with
argsort / take / diff / flatnonzero / searchsorted) feeds the same join.

* `coo::einsum(eq, args)` returns a sorted unique COO whose pattern is the set of non-empty join cells (one multiway join when <= 2 operands, all
  operands sparse, or every dense operand only carries labels a sparse operand owns / output labels; otherwise pairwise steps whose intermediates stay COO).
  The sparse-output path accumulates in double (a float sum of 3e6 terms was off by 4e-4; now 5e-6 against the dense float result).
* `coo::einsum_backward` : gradient of a sparse operand = the **dense gradient restricted to its pattern** (one einsum over dY, the other operands and
  the indicator of the pattern; cells whose join is empty get exactly 0), aligned with the stored order; dense operands get the full dense gradient.
  It reads the forward tensors through *derived views* (permutation + index built lazily, cached per order, values read live), so a backward never
  re-stores a forward tensor and forward-only use pays nothing. Pattern growth (RigL-style dense gradient) is not provided.
* Verified (`tests/test_coo.cpp`, `tests/test_coo_torch.cpp`; 76589 assertions in the torch configuration, 1 skipped test as before): unsorted / duplicate / empty /
  explicit-zero input, every axis order and sort variant, forward vs `NdVec::einsum_reference` (output pattern exact: nothing outside it is non-zero),
  backward vs an independent double-precision brute force (operands stored in other orders, sparse dY) and vs LibTorch autograd, `torch.sparse.mm`'s
  gradient (same pattern, same values). `torch::einsum` with a sparse COO or CSR operand throws (so the benchmark reports `unsupported`).
* Benchmark (`bench_coo`, `python/logds/AGREE/experiments/benchmarks/bench_coo.py`; `coo_benchmark.csv` = 1062 rows, `coo_benchmark_summary.csv`; 1 thread, float32, median;
  uniform-random sparsity; the baseline is **dense `torch.einsum`**, the only einsum PyTorch has). COO einsum / torch dense einsum:

| workload | 30 % | 10 % | 3 % | 1 % | 0.3 % |
|---|---|---|---|---|---|
| matmul `bi,ij->bj` | 5.0x | 1.9x | 1.3x | 0.97x | 0.86x |
| mttkrp | 2.0x | 0.77x | 0.18x | 0.09x | 0.03x |
| triangle | 69x | 6.6x | 0.61x | 0.10x | 0.01x |
| star | 698x | 41x | 2.4x | 0.32x | 0.04x |
| outer2 | 2.9x | 0.37x | 0.03x | 0.01x | 0.00x |
| batched | 11x | 6.5x | 4.9x | 2.1x | 0.59x |
| ttm | 14x | 9.5x | 5.6x | 3.6x | 0.71x |
| chain3 | 9.2x | 5.7x | 4.8x | 7x (noisy) | 5.7x (noisy) |

  The COO join wins below ~1-3 % density for matmul / mttkrp / triangle / star / outer2, below ~0.3 % for batched and ttm, and did not win for chain3 in
  the tested range. Above ~10 % dense GEMM wins by a large factor (that regime belongs to the dense path of the dispatcher). Cold conversion (index
  dropped before every call) costs <= ~20-60 % more than warm on the larger rows and several times more on the tiniest joins (star 0.3 %: 0.009 ms warm vs 0.040 ms cold).
  Ingest (unsorted triplets -> block), 4M entries, 3 levels: in-place radix 258 ms, LSD 355 ms, `std::stable_sort` index 1238 ms; peak RSS 92 / 137 / 153 MB;
  one re-store costs about as much (`bench_coo_sort`). The NumCpp-only storage is 1-3x slower than the std storage (argsort instead of radix, index rebuilt per call).

### Dispatcher: `coo::einsum_auto` (`computation_graph/components/nodes/ForeSum/sparse_dispatch.*`)

One entry point picks the engine from a fitted cost model and the memory budget: (0) private-label pre-reduction (exact factorisation; fixes the star
workload), (1) CSF join, (2) dense GEMM plan after densifying, (3) tiled dense over slabs of an output label when the dense plan exceeds
`memory::budget_bytes()` (slower, never OOM; forced dense throws `OutOfBudget`). Dense strategies run on a page-prefiltered label domain (1 bit per
16 coordinates per label and sparse operand; lossy superset, exact refine by the dense engine; a strided sample skips the pass when nothing can be
pruned). Costs: `sparse = est.sparse_ns + out_cell*cells`, `dense = est.dense_ns + zero*numel + scatter*nnz + extraction`; constants in
`dispatch_constants()` and `NdVec::set_einsum_cost_constants` (fitted by `python/logds/AGREE/train_models/cost_model/fit_cost.py`). Dense strategies keep non-zero cells, the join keeps
the structural pattern: compare as dense tensors. Cold-start measurement (plan cache cleared before every call, 1 thread, uniform-random sparsity, 8 workloads x 6 densities, `python/logds/AGREE/experiments/benchmarks/cold_start_report.py`): the model picks the
faster route in 40/48 points; `auto` is within 1.04x (geo-mean) of the better route, worst 1.60x, one point above 1.5x. Warm-up and persisted history only refine this.

* **Free loop order** (`csf::join*` with `n_outer < 0`, chosen in `coo::einsum`): the class order (output labels, contracted, inner) enumerates the whole second operand per row of the first
  on sparse x sparse joins with a late contracted label (rank-6 x rank-3: 290M visits for 7.9M cells, 6.8 s). The order is picked greedily from the independence tuple count
  `T(L) = prod ext * prod_k min(1, nnz_k / cells_k(L))` (work = sum of T over depths) and taken only when 1.5x cheaper including the sort+sum of its leaves: 14M visits, 0.38 s.
* **Output-cell estimate** `1 - exp(-lambda)` with `lambda = prod(contracted extents) * prod(densities)` (was 34x too high on that case); `einsum_auto` refuses a sparse result larger than the free
  memory with `OutOfBudget` before running (the benchmark was SIGKILLed once without it).
* **Precision modes** of the join accumulation (`csf::Tuning::precision`, env `LOGDS_PRECISION=fast|balanced|exact`, `LOGDS_FLUSH`): fast = float rows in the reference's order (default);
  balanced = float blocks of `flush`=16 terms flushed to a double row; exact = double rows and scalars. Measured (1 thread, density 0.1): mttkrp 3.3/3.5/10.6 ms with err 3.4/0.38/0.11 u;
  matmul 5.4/6.6/23.6 ms with 4.2/2.0/0.76 u; ttm error is not limited by the row accumulation (3.9/3.9/1.6 u). Only the one-inner-label row kernels honour it; scalar outputs
  accumulate in double in balanced/exact.
* **Fixed overhead**: the memory probe (`/proc/meminfo` + cgroup, ~50k instructions) is cached for 20 ms; `auto` on a plan-cache hit went 35 -> 5 us, cold plan 47 -> 8 us (join alone: 3 us).
  The prefilter's sampling gate uses splitmix64 positions (a fixed or multiplicative stride aliased with power-of-two extents and ran the exact pass for nothing: up to 33 ms).
* **Persistence** (`hw/machine_profile.hpp`, plan hints in `computation_graph/components/nodes/ForeSum/plan_hints.hpp`): `save_profile/load_profile` (cost constants, dispatcher constants, join tuning; version + machine fingerprint + checksum, atomic write) and
  `save_plan_hints/load_plan_hints` (measured warm times per plan key; a hint can only swap the model's choice when the alternative was >10% faster).
* **High-dimensional / structured benchmarks**: `bench_highdim` (rank 5-9, extent up to 100, 1e18 cells; uniform, block, power-law, 2:4 sparsity; sparse x sparse), `bench_overhead`
  (per-stage fixed costs and per-nnz slopes), `python/logds/AGREE/experiments/benchmarks/torch_highdim.py` (PyTorch on the dense-representable case).


**Streaming results (`einsum_auto_stream`, pull-driven).** The same query delivered as a cursor of bounded batches (`Cursor::next(Batch&)`, default 65 536 cells): peak memory is the operands,
the intermediates and ONE batch, whatever the size of the result. The join is a stack of snapshots (states after binding a prefix of the outer output labels); a pull runs snapshots until
the batch is full and splits deeper when the planner's cell estimate (or a measured overflow) says one piece alone would exceed the batch. Pairwise plans materialise every step but the last
(the choke points: their sparse intermediates are build sides) and stream the last one; `DenseTiled` streams slab by slab, `DenseFull` yields its extraction in chunks. Cells are unique and
ascending when `Cursor::sorted`. `StreamOptions::allow_partial_sums` lets the join use the free loop order (one pair per term; `Cursor::unique == false`; `drain()` adds repeated keys up).
`drain()` and `einsum_auto` throw `OutOfBudget` from the MEASURED size / a failed allocation, never from the estimate alone (the estimate-based guard only refuses what is hopeless: 48 B per cell).
Measured (`bench_highdim`, 1 thread): rank 5/7/9 results stream 2-4x faster than they materialise (rank 5, 4.8M cells: 17 ms vs 72 ms); a 275M-cell result (materialising it is refused) streams in
20 s with a 148K-cell peak batch and ~6 MB of peak growth in a fresh process, sampled exact check 0.91 u; the sorted-unique stream of the rank-6 sparse x sparse join takes 6.4 s (class order) against
125 ms with partial sums (materialised: 0.39 s). Spilling to disk is not used for results (checkpoints only). Not done: parallel morsels for the stream, using a stream as the probe side of the next stage
inside the tape.

Not covered: splitting a contracted label when no output label slab fits (falls back to the join), thread safety of the CSF/bitmap caches, the free order runs the sparse path
with OpenMP over depth-0 matches but the dense-target scatter serially, competitor routes (torch dense einsum / `torch.sparse.mm`) inside `auto`.

## Checkpoints and learned models

* `save_checkpoint(path, tape, optimizer*, step, metrics)` / `load_checkpoint(path, builder, backend)` – whole model + optimiser, rebuilt from the file.
* `restore_checkpoint(path, tape, optimizer*)` – Python's `tape.load_checkpoint`: parameters and optimiser state into an existing tape.
* `save_learned_model` / `load_learned_model` – architecture + parameters + metrics, no optimiser.
* YAML on disk, floats written with full precision: resuming is bit-identical (`main --resume-demo`).

## YAML configuration

`config/model.yaml` describes inputs, parameters (init randn/zeros), operations (`params:` is a generic bag), optimiser, losses (`params`, optional `target`), training (`progress`), data. It is wired through the IoC container.

## Differences from Python

See **DISCREPANCIES.md**: corrected defects (D…), proposals left untouched (P…), stabilisers/surrogate gradients preserved (KEPT). Runtime messages copied from Python stay in Italian; comments are in English.

## Measurement protocol: bindings, backward cases, streaming and the run parameters

**Defaults are every combination**: `--bind native,all:pinned,all:fresh --backward 1 --stream 1 --wants dense,coo`; opt out with `--bind native`, `--backward 0`, `--stream 0`, `--wants none`. Results are merged into the table after every case under a file lock (`<table>.lock`, atomic rewrite): several processes may share one table, a killed run keeps the cases already done, a case already present is skipped by `measure` (`--redo 1` measures it again) and `add-eq` replaces the rows of the same name.

**Column `err`:** the maximum relative difference from the reference result (the first route that ran; it shows 0). Native rows, delivery rows (`want = dense|coo`, so the conversion is checked too) and thread rows are all compared. `-1` = not checked: `stream.auto` (nothing is materialised) or an output larger than the verification limit.

**What `tune_routes measure` / `add-eq` can time** (one process per case; everything is recorded as extra columns of the table, so one fit can use it all):

| option | meaning | table features |
|---|---|---|
| (default) | every registered route whose probe accepts the case, **including the legacy planner (`legacy.*`) and its kernels (`plan.*`)**, median of `--reps` | `nsp`, `nde` (sparse / dense operands), `bwd`, `opat` (pattern-restricted output), `pin`, `strm`, `bind_ms` |
| `--wants dense,coo` | also run + convert into those output formats, end to end (delivery rows, column `want`) | `want` |
| `--bind native,dense,coo,all,SDS,...[:fresh|:pinned]` | the case re-bound: `dense` = every operand a dense buffer, `coo` = every operand COO, a letter string = one role per operand (`S` COO, `D` dense, `N` as given), `all` = every S/D assignment (2^n, n ≤ 5). Case name gets `@<roles>.<fresh|pinned>`. `:fresh` = the conversion is paid per call (an unpinned operand): its measured cost is the feature `bind_ms` (total = `ms + bind_ms`); `:pinned` = converted once, `bind_ms = 0` | `pin`, `bind_ms`, `nsp`, `nde` |
| `--backward 1` | also the gradient einsum of every operand (`EinsumSpec::grad_plan`: upstream gradient, the other operands, ones for summed-out labels); a sparse operand's gradient is restricted to its pattern (SDDMM family), a dense one is a full gradient (`tspmm` family); `bwd = 1` | `bwd`, `opat` |
| `--stream 1` | also the streamed delivery (`stream.auto`: the cursor consumed batch by batch, nothing kept; not automatic) | `strm` |
| `--threads 2` | parallel routes at that many threads | `thr` |

`gen_structural_dataset.py` passes `--bind`, `--backward`, `--stream`, `--wants` through. The tensors written by `gen_workloads.py` / `gen_spgemm.py` need no regeneration for the role combinations: roles are a property of the binding, applied when measuring.
Cold / warm auto: `bench_yaml --engine auto --cold` (models only, no feedback) / `--engine auto` (feedback converges after a few calls). Forcing one algorithm: `tune_routes --routes a,b`, `bench_yaml --force-route r`.

**Run parameters.** Every table carries the parameters it was taken under: `tune_routes` writes `<table>.params`; the `extra` column of `bench_yaml` (C++ and Python) carries the same keys (`machine`, `cpu_affinity`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `gemm`, `build`, `route_models` (hash of the models in force), `learned_prior`, `sparse_params`, `grad_pattern`, `forced_route`, `open_gate`, `min_time`). Two tables are comparable where the shared keys agree. Python cannot set what the library chooses (the torch dispatch, its sparse kernels); those keys are written as `n/a` and the library default is used.
Backends: the C++ benchmarks use `StdBackend` (`--impl std`, default) or NumCpp (`--impl numcpp`); the Torch backend has no route registry (full gradient, no pattern gradient, no streaming) and is used only as the reference from Python.

## Algorithms as types, and the route catalogue
Every built-in kernel is a type (`include/logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp`): its name, family, phase (fwd / bwd / any), native result format, flags (automatic, parallel, exploits_pattern), what it takes, the library of cost-model terms, the cold-start coefficients, its sources (literature / library / own) and its time and space complexity are `constexpr` members next to the `probe` and `run` of the kernel, and `register_algorithm<A>()` does not compile when one is missing. A gradient kernel names the forward algorithm it is the gradient of. Planner routes (`legacy.*`, `plan.*`) get their metadata from the strategy they wrap. `tune_routes docs x > ALGORITHMS_ROUTES.md` regenerates the catalogue; the test `[routes][meta]` fails when a registered route lacks documentation, terms or a model; `tune_routes dump-routes x` prints every attribute the dispatcher reads (the golden file of the refactor: the 115 routes were identical before and after).
New kernel checklist: write the type, `register_algorithm<A>()`, add it to a tune case, `tune_routes fit`, regenerate the catalogue.
