# Python ↔ C++ discrepancies and proposals

Every item below is also written as a comment next to the code it concerns (`DISCREPANCY[Dn]`, `PROPOSAL[Pn]`, `KEPT`).

* **DISCREPANCY** – the Python behaviour is a defect; the C++ port contains the **fix** (the comment explains both).
* **PROPOSAL** – a probable defect/weak point that is **left as in Python**; the comment describes the proposed change.
* **KEPT** – deliberate stabiliser or surrogate gradient, ported unchanged.

## Applied corrections (DISCREPANCY)

| Id | Where | Python behaviour | C++ |
|---|---|---|---|
| D1 | Permute, Reshape, Squeeze, Slice, OneHot | `static_shape_inference` reads `input_shapes[1]` (IndexError); Slice/Stack were special-cased in `TapeBuilder` | shape rules take the operator parameters |
| D2 | Logical | `Backend.array(..., dtype=float)` → TypeError in backward | fixed |
| D3 | EinsteinSum | no backend `einsum`; shape rule `(s[0][0], s[-1][-1])`; wrong backward | general einsum, shape + gradient derived from the equation |
| D4 | Aggregate | shape ignores `retained_axes`; SUM backward mis-broadcasts; PRODUCT has no backward; `Backend.min`/`ones_like` missing | all four modes, correct shape and gradient |
| D5 | LogicalQuantifier | `input_shapes[1]` IndexError; AllCount over several axes re-binarises the running count; STE broadcast problem | fixed (surrogate STE kept) |
| D6–D12 | Permute/Squeeze/Reshape/GatherNd/OneHot/Stack | wrong shape rules; GatherNd backward drops duplicate indices (`=` instead of `np.add.at`); Stack assumed axis 0 | fixed, duplicates accumulate |
| D22 | `accumulate_grad` | in-place `+=` raises on a non-broadcastable shape | explicit shape check, same error |
| D23 | graph backward | `inter_node_grads[pred] += pred.output.grad` adds the **running total** once per consumer (1,2,…,k times with fan-out k) and once per matching input slot (`And(A,A)` counts twice) | the accumulated output gradient is read once; verified against a Python copy with only this fix |
| D24 | `TapeBuilder` | DAG edges only from `parent_op_names`; forgetting one gives a wrong topological order | edges inferred from the inputs, declared parents still honoured |
| D33–D35 | ScalarAlgebra, Filter, AlternativeFuzzy, FuzzyImplication, LukasiewiczOrLogit, Logical | unknown modes silently give `None`; arity not checked | rejected when the node is built |
| D36 | dry run | shapes stored under the op name, parents looked up under another key | both keys populated |
| **D37** | `transform()` | never zeroes the gradients (only `forward()` does): in a training loop the parameter gradients of **all previous epochs accumulate** and stale intermediate gradients leak into the next backward | `transform()` zeroes like `forward()` |
| **D38** | `save_checkpoint` / `load_checkpoint` | pickle (code execution on load); `AdamW.get_state()` omits the step counter `t`, so a resumed AdamW run is not the original one; optimiser type not checked | YAML, bit-exact floats, scalars saved, optimiser name checked, shape checked, unknown parameters warned |
| **D39** | `save_learned_model` | stores only `{type, name}` + a whitelist of attributes: the DAG cannot be rebuilt | every operator with all parameters, input slots and parametric shapes: `load_learned_model` really rebuilds the model |
| **D40** | `benchmark_nesy.py` verification | `builder_nesy.build()` returns the *same* parameter tensors, so the "isolated" check can never fail | a brand-new builder loads the file; the check compares outputs bit for bit |
| D-L1 | focal loss | the derivative is not the derivative of the loss | corrected |
| D-O1 | RMSprop, Lion, NSLion | do not inherit `Optimizer` (duplicated norm/clipping, no `requires_grad` filter) | single base class, same update rules |

Also noted: the metrics dict in the Python benchmark is called `C1_mean…` but stores whole arrays; the C++ stores real means (`Backend::mean_all`/`mean`).

## Left as in Python (PROPOSAL)

| Id | Where | Proposal |
|---|---|---|
| P1 | Log, Log2, Log10 | backward divides by X with only exact zeros replaced, forward clips: use the same floor in both |
| P2 | FuzzyImplication (Łukasiewicz) | the mask `(1-A+B) < 1` lets gradient through at the lower saturation point |
| P3 | MAE | at `pred == target` returns `-1/N` instead of the sub-gradient 0 |
| P4 | cross-entropy | divided by `pred.size` (batch × classes) instead of the batch |
| P5 | KL divergence | not normalised by the batch, unlike the other losses |
| P6 | Dice/F1 | `/N` and the eps in the numerator are not the exact derivative |
| P7 | GradMax | the push is added along `+sign(g)` (ascent direction) |

## Kept on purpose (KEPT)

Anti-NaN / anti-vanishing protections: each gradient contribution clipped to ±2 (`accumulate_grad`), per-node clip ±5, `safe_sigmoid` clip ±15, softplus gates, epsilon floors, global-norm clipping in `clip_grad_and_step`.
Surrogate gradients that keep back-propagation alive through fuzzy/boolean operators: Filter sigmoid surrogate, Logical product relaxation, Where→cond, Quantifier STE, Gödel −0.1 push, Łukasiewicz mask.

## Numbers

* `main`, step 0: Python (as shipped) reports norm 2.2259 because of D23 on the shared layer (fan-out 3); C++ and a Python copy with only D23 fixed agree to ~1e-7 until the chaotic dynamics amplify float32 noise (≈ step 300–1000).
* `benchmark_nesy` / `multiclause`: with D23 + D37 fixed in Python the numbers equal the C++ ones (classic 0.0001, NeSy 1.0460; multiclause last epoch C1 0.758, C2 0.279, C3 0.610, norm 0.962). The unmodified Python gives 61.1 / 1005.1.

## Applied proposals P1–P9 (all applied; two are switchable)
Regression test: `tests/test_proposals.cpp` (Catch2; independent double-precision references and finite differences; it also pins the old Python behaviour of the
switchable ones). Mutation-checked: re-introducing the Python behaviour of P1, P3, P4, P6, P8 and P9 makes it fail.
| id | change | switch |
|----|--------|--------|
| P1 | Log/Log2/Log10 backward clips the argument to [1e-6, 1e12] | – |
| P2 | FuzzyImplication (Łukasiewicz) mask also requires `1-A+B > 0` | param `exact_mask` (default true; false = Python) |
| P3 | MaeLoss sign is 0 at equality | – |
| P4/P5 | CrossEntropy / KL-logits divide by rows (`size/shape.back()`) | – |
| P6 | DiceF1 backward is the exact derivative (quotient rule) of `L = 1 - (2I+eps)/(S+eps)`: eps in numerator AND denominator, `(S+eps)` in the product term, no `/N`. Verified against finite differences (error ~1e-10; the eps-in-denominator-only form is off by ~2e-5 when probabilities are near 0). Gradient is N times larger than Python's. | – |
| P7 | GradMax push direction is descent-consistent | optimiser param `push_sign`. MEASURED on the dormant-ReLU experiment of main.cpp: -1 does NOT revive the unit (mean output stays 0.0000), +1 (Python) does (mean output ≈ 4). Default therefore kept at +1 = Python; -1 is opt-in. |
| P8 | GELU uses the full-precision sqrt(2/pi) | – |
| P9 | Aggregate MAX/MIN share the gradient among ties | – |

D41: the v5 "JIT-safe" None-skipping in sums and the relaxed Hadamard/sum shape checks are NOT ported.

## JIT (`TapeBuilder::build(true)`, `include/logds/AGREE/jit/`)
Correctness criterion: the optimised graph must return the same forward values and parameter gradients as the plain one (`test_jit`).
* Chain fusion (Linear→activation, Sigmoid→Slice→And/Or→Logit): runs the original operators, bit-identical (0.0 difference in tests).
* Affine fusion (`[CellWiseSum]→ScalarAlgebra…`): scalars folded algebraically (adds summed, multiplications multiplied); forward equal up to float rounding (~1 ulp relative), backward reproduces the per-step clipping (0.0 difference).
* A node is absorbed only if all its data consumers are in the cluster; absorbed names raise an explicit error in `add_loss`/external grads; the exit keeps its name; checkpoints are saved un-fused.
* Why the Python JIT failed: missing parent edges (D24) made a shared Logits look single-consumer; clusters keyed by tensor name instead of node; different logit epsilon than the Logit op; sigmoid derivative applied twice; `.grad` overwritten instead of accumulated; hard-coded fallback 0.00493 (the observed 1.00493 diff).
* Limit: savings are mostly scheduling/allocation; intermediates of affine runs are not computed.

## Strided views in NdVec
Tried and REVERTED at the user's request: NdVec is a dense, copying tensor again (permute/slice/reshape copy).

## Pointwise + Linear-epilogue fusion (std backend)
`FusedPointwiseOp`: `[Linear] -> Sigmoid|Tanh|ReLU|LeakyReLU|SiLU|GELU|Square|Exp|Exp2|Sqrt|Log|Log2|Log10|Abs|Clip|ScalarAlgebra(ADD/SUB/MUL) ...` in ONE forward loop and
ONE backward loop; no intermediate tensors (bias add and the activations run in the matmul epilogue; the only saved value is the
pre-activation, the rest is recomputed per element). Every scalar expression mirrors the float arithmetic of the original
operators and the clipping (+-2 per contribution, +-5 per node) is reproduced stage by stage: `test_jit` requires difference 0.0.
Pure ScalarAlgebra runs are left to the algebraic (affine) fusion, which runs first.
Heads: `Linear` gets the real matmul-epilogue treatment (bias + stages inside the matmul loop); `EinsteinSum` and `Conv1D` run as the original
operator (own kernel, own backward) and only the stages behind them are fused (one loop, no intermediate tensors) - the gradient fed
to the head is exactly the one the un-fused tape would feed (`test_jit`: difference 0.0).

Not fused (honest list): reductions and normalisations (by decision: their backward couples elements), mixes of a unary stage with a binary
operator such as Hadamard(Sigmoid(z), y) (explicitly excluded by the user), and any pointwise kernel on the NumCpp / torch backends (chain, affine and
merge fusion are backend independent).

## Merge pass: n-ary operators of one family collapsed into one (`computation_graph/components/nodes/JitFusedMergedOp.hpp`, tests `tests/test_merge.cpp`)
| family | members | forward | backward |
|---|---|---|---|
| Sum | CellWiseSum | bit-identical | bit-identical (clip2(clip5(clip2(g))) == clip2(g)) |
| Min / Max | GoedelAnd / GoedelOr / AlternativeFuzzy(Goedel, AND/OR) | bit-identical | bit-identical; the first extremum gets the gradient, which is where the nested binary operators send it |
| Prod | HadamardProduct / ProductAnd / AlternativeFuzzy(Product, AND) | bit-identical (left fold order kept) | rounding; **only merged with clipping OFF** |
| ProdOr | ProductOr / AlternativeFuzzy(Product, OR) | bit-identical (fold x+y-xy kept) | rounding; closed form up * prod(1 - x_j); **only merged with clipping OFF** |
| Einsum | EinsteinSum trees | rounding (re-association) | rounding; **only merged with clipping OFF** |
| Identity / Not | not(not(x)) / odd runs of `Logical not` | exact on 0/1 masks, <= 1 ulp otherwise (1-(1-x)) | bit-identical |
Rules: an inner operator is absorbed only if it is used once, by its only consumer, and the float association order is preserved (first operand, or
either operand of a binary root because x*y == y*x bitwise); Min/Max/Einsum have no order restriction. Absorbed names raise the usual error.
Gradient clipping policy (`include/logds/AGREE/grad_clip.hpp`, was hard-coded): `GradClip{contribution = 2, node = 5}` (Python values, default; bit-identical to the old
literals), `GradClip::off()` disables both. `TapeBuilder::set_grad_clip` / Python `set_grad_clip(contribution, node)` (None = off), to be called before `build`.
The chain / affine / pointwise kernels follow the policy stage by stage (tests `[clip]`, 5 policies, tolerance 0.0 for chain and pointwise).
Why the lossy merges need clipping OFF: the nested graph clips the gradient of every INNER node (+-2 per contribution, +-5 per node); a merged operator has no inner node,
so whenever such a clip fires the gradient differs (this is a non-linear step, not a rounding effect): measured 1155 on a saturating Hadamard test and 3.18 on an einsum
test with the default clip, versus 0.0 with clipping off (same graphs). JitCompiler therefore merges Prod / ProdOr / Einsum only for `GradClip::off()`; Sum / Min / Max / Not
(sums and 0/1 masks) are exact whenever node >= contribution (clip_c(clip_n(clip_c(g))) == clip_c(g)) and are skipped otherwise. Checkpoints do not store the policy
(it is a tape setting, not architecture): set it again on the builder that loads a checkpoint. Not merged: Logical and/or (the surrogate
gradient uses the raw operand values, so the product form is not equivalent), Lukasiewicz And/Or (logit-space, not associative).
Why merging einsums pays only with a planner: `NdVec::einsum` loops over the product of ALL label ranges, so `ij,jk,kl->il` costs i*j*k*l instead of i*j*k + i*k*l.
`einsum_path.hpp` plans the evaluation like a relational optimiser plans a multi-way join: operands are "tables", labels are columns, shared labels are join
columns; labels private to one operand are aggregated before any join (projection push-down); the join order (bushy) comes from dynamic programming over subsets
(<= 10 operands, greedy beyond) with cost = multiply-adds from the label sizes. The advantage of the merge is therefore memory first (the intermediates and their
gradients are not kept: 67% fewer kept elements in the 3-matrix test; the backward recomputes partial contractions, a time-for-space trade as in gradient
checkpointing) and, when the dimensions are skewed, speed (the planner may re-associate, which the nested graph cannot: about 40x fewer multiply-adds in the m=512, a=4, b=96, c=4 test).

## Performance layer: GEMM dispatch, OpenMP, in-place buffers (`computation_graph/components/nodes/maths/dense_kernels.hpp`, `Backend` "in-place layer")
* **Numerics.** The std / NumCpp matmul used a textbook triple loop with a sequential float accumulator; OpenBLAS / MKL / the blocked kernel sum in a different
  order, so results differ from the old ones by a few ulps (same order of magnitude as the backend-to-backend differences already tolerated). Plain tape vs JIT tape
  stay equal because every path calls the same `sgemm` with the same transpose flags (`Backend::matmul_t`, also inside `FusedPointwiseOp`); tests that used absolute
  gradient tolerances now scale them by the gradient magnitude (with clipping OFF the gradients are large).
* **In-place mode is part of the JIT** (not an option): it never changes a value (same float operations, in place), except for the order in which the loss / external
  / accumulated terms of a node gradient are summed when more than one is present (`grad + loss + ext` instead of `(0 + loss) + ext + grad`), a 1-ulp effect.
  It is a property of the backend INSTANCE, i.e. of the builder: a plain tape built from the same builder after a JIT build also runs in place.
* **Fused activations / `fast_exp`.** Sigmoid, Tanh and GELU (forward and gradient) go through `Backend::act_*` (std / NumCpp: one vectorised loop with a Cephes
  `fast_exp`, relative error <= 3e-7; torch: ATen kernels). Results differ from the old libm chains by <= 2e-6 (tests). The anti-NaN clips are kept (+-15 sigmoid, +-7.5 tanh, +-20 GELU exponent).
* **Topological order.** Execution order is the node-id order of the Lemon `SmartDigraph` (valid by construction; one O(E) check, flat-array Kahn fallback, cached). It differs from
  networkx' generations; only the float summation order of gradients with >= 3 consumers changes. No cycle test on the execution path; `acyclic()` after JIT contraction.
* **Layer schedule (opt-in).** `GraphState::layers()` gives the DAG layers; `set_layer_parallel` / `LOGDS_LAYERS=1` runs independent nodes concurrently (backward only for layers whose
  nodes share no input tensor). Same results up to summation order. Measured gain on 2 cores: none to +-6 % (layers 2 nodes wide), hence off by default.
* **Pointwise fusion is OFF by default** (`LOGDS_POINTWISE=1`): even block-wise it is slower than the un-fused graph with fused activations, GEMM into persistent buffers and in-place
  accumulation (L4 H128 B2048: 115 ms vs 50 ms). It stays correct and tested (`test_jit`, `test_grad_clip`).
* **Optimisers / Conv1D / losses.** All seven optimisers update their state in place in JIT mode; Conv1D uses the same GEMM-into-buffer / GEMM-accumulate paths as Linear; the loss gradients reuse their temporaries through the rvalue layer (tests: `[optim]`, `[conv]`, `[loss]`). Not implemented: persistent buffers for the remaining ops and liveness-based overwrite of stored tensors (see the allocation measurement below for why they were not pursued). CUDA is untested.
* **Allocation is not the bottleneck (measured).** `bench_scalability` with `LOGDS_ALLOC_STATS=1` (L4 H128 B2048, numcpp/jit): ~700 `operator new` per step, 70-140 MB, **0 page faults** (glibc recycles the blocks); malloc itself costs < 0.1 ms of a ~80 ms step. What mattered were redundant passes: the bias-gradient column sum (1.1 ms x 12 per step, now 0.04 ms), scalar libm / baseline-ISA loops (sigmoid 2.4 ms -> 0.3 ms, log 1.5 -> 0.29 ms), whole-tensor copies in the merged-product / scalar-affine fusions and the clip pass that did nothing with clipping off. Pre-allocating across steps can even hurt: a persistent buffer written one step ago is cold in cache once the step's working set (tens of MB) exceeds the cache, while a recycled malloc block is hot.
* **Single-pass element-wise kernels.** The n-ary sum / product and the activation forward / gradient now touch each operand once per block and allocate nothing (allocated bytes per step 139 MB -> 14 MB, merged-product backward 1.56 -> ~1.0 ms/call). End-to-end gain was small (~5 %), confirming that the cost is not allocation.
* **Lazy gradient reset (the 15 ms).** `--probe` showed the torch backend allocating LESS than libtorch-eager (98 allocations / 60 MB vs 143 / 91 MB per step) but issuing `aten::zero_` 144 times (~12 ms of 72): `zero_graph_grads` cleared every tensor once per consumer, and Linear / activations then accumulated into the cleared buffers. Fix: dedupe + stale marking (`Tensor::grad_stale`, first contribution overwrites). Effect at B2048 L4 H128, 1 thread: numcpp/jit 70 -> 56 ms, torch/jit 67 -> 52 ms (libtorch-eager ~52-55 ms). Behavioural note: between `forward` and the end of `backward` the stored gradients of a tensor may contain stale numbers; they are zero again (or real) as soon as `backward` returns, after `zero_graph_grads()` and whenever the Python `tensor_grad` is read.
* **String names are not a cost.** A whole forward+backward of a 4-layer width-16 net takes 40 us on numcpp/jit (~60 node executions, < 1 us each, including the arithmetic), against ~56 ms per step at B2048: pre-compiling names to indices could save at most a few microseconds per step, so it was measured, not built.
* **Matrix multiplication.** OpenBLAS (scipy wheel) selects its SkylakeX kernels on this CPU. For the skinny forward shape 2048x128 . 128x128 it reaches ~68 GFLOP/s vs ~87 for MKL (dW 77 vs 77, dX 88 vs 102 GFLOP/s); the single-core AVX-512 peak is ~90-180. `-DLOGDS_BLAS=MKL` removes that part of the gap.
* **Evidence that the rest was structural, not kernel quality:** our `torch` backend runs the SAME ATen kernels and MKL GEMM as libtorch-eager, yet is ~15 ms (B2048, 4x128) slower: that difference is the tape (separate clip / accumulate / zero-fill passes and op-by-op execution), not a kernel.
* **Remaining gap to LibTorch (B2048, 1 thread):** numcpp/jit is ~1.4x libtorch-eager after the fixes (was ~1.9x). About half of the remaining time is GEMM (OpenBLAS ~25 % slower than MKL here, which LibTorch uses); the rest are memory passes of the element-wise ops of a graph executed op by op.
* **Threads.** libgomp and a pthread OpenBLAS both spin; with 2 threads numcpp/std slowed 4x until `OMP_WAIT_POLICY=passive` (the benchmark driver sets it) and then gain nothing over 1 thread
  for small layers. The test machine has 2 cores, so scaling beyond 2 threads could not be measured.

## Python binding (nanobind)
`src/python/bindings.cpp` exports TapeBuilder / GradientTape (including `build(optimize)` and `jit_report`), losses and optimisers for every
compiled-in C++ backend. Python-implemented backends (numpy / pytorch) were deliberately NOT done (decision of the user): they would need
a `Backend<nb::object>` calling back into Python for every primitive, and would not benefit from the single-loop kernels.

## Performance round 4 (epilogue fusion, unary kernels, tape order)
* **D40 (tape)**: `forward()` / `transform()` reset the gradients BEFORE running the forward sweep, so the zero buffers were sized from the previous step's
  tensors; feeding a different batch size made the next backward raise "broadcast: forme incompatibili". The reset now runs after the sweep (same observable
  result: gradients are cleared before any backward). Python has the same ordering; its numpy broadcasting hid it only when the old shape happened to broadcast.
* **PROPOSAL[P10] (not applied to the semantics, only to the schedule)**: bias+activation epilogue, shared scratch for the pre-activation of Sigmoid/Tanh chains,
  single-pass ReLU / LeakyReLU / Square / Exp / SiLU. All are bit-identical (or <= 1e-5 relative where the composite path used a different exp/log) to the
  un-fused graph, verified by `[epilogue]` and `[unary]` in `tests/test_inplace.cpp`.
* **Evaluated and NOT done** (measured / reasoned, see README "Performance layer"): fusing an activation with the following ScalarAlgebra affine (the
  backward must stay the chain of original operators to keep the clipping contract; forward-only fusion saves ~2 ms of ~60 ms), a bias+activation epilogue
  for the torch backend (ATen exposes no fused op and eager mode has no fusion; TorchScript/inductor are the tools for that), CUDA (no device here).

## Zero-copy tensors (`computation_graph/operands/intermediate/float_buf.hpp`)
* **PROPOSAL[P11]**: std (`NdVec`) and NumCpp (`NcArray`) tensors now hold a `FloatBuf`, a shared copy-on-write handle with `torch::Tensor`-like
  semantics. Copying a tensor, `reshape`/`squeeze`/`expand_dims`, and the tape's inputs/outputs share the storage; the first mutable access to a
  shared or foreign buffer makes a private copy, so a caller's array can never be corrupted. Kernels that overwrite everything (`gemm` with beta = 0,
  every `*_into`) use `data_for_overwrite()` and never copy the old content.
* `Backend::from_buffer(ptr, shape, owner)` wraps foreign memory without copying (default: a copy). The Python binding uses it for NumPy inputs.
  The torch backend uses `torch::from_blob`: like `torch.from_numpy` it has NO copy on write, so in-place writes (optimiser updates on a parameter)
  are visible to the caller. Outputs returned to NumPy are still copied (`to_vector`).
* Verified: all suites pass (OpenBLAS cfg at 1 and 2 threads, second CPU cfg, torch cfg); new test `[zerocopy]`. CUDA remains untested.

## Einstein sums: CSF multiway join, factorised plans, cost model (`backends/einsum_exec.cpp`, `computation_graph/operands/intermediate/csf.*`, `computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp`)
- DISCREPANCY vs Python: none in results; Python's `einsum` is a single dense `np.einsum`/`torch.einsum` call. The C++ port evaluates the same
  equation along an optimised plan; outputs agree with the reference loop nest bit for bit (single-component multiway join) or to float rounding
  (GEMM, re-associated or factorised plans), and with `torch::einsum` / torch autograd within 5e-5 relative (tests `[einsum]`).
- PROPOSAL (implemented, switchable by `LOGDS_EINSUM=dense|reference`): cost-based dense / CSF choice. Assumptions: **finite data** (non-finite
  operands force the dense path), **uniform-random sparsity** in the cost model (structured sparsity changes performance, not results), 1 thread
  calibrated; > 2 threads not measured. CUDA not built or tested here (the attached `csf_einsum.cu` inspired the sort-merge/galloping design).
- Literature check (see report): LFTJ/Generic Join (worst-case optimal joins) = the multiway strategy; FAQ/InsideOut (variable elimination) = the
  factorised strategy; Insum (indirect einsum, GPU) = gather/scatter formulation of the inner loop, relevant to a future CUDA backend; SySTeC
  (symmetry) is not implemented. Not implemented: sparse intermediates between graph nodes, symmetric-operand savings, non-sum reductions.

## Sparse COO einsum (`computation_graph/operands/intermediate/sparse_coo.*`)
- DISCREPANCY vs Python: none in results (Python has no sparse einsum; `torch.einsum` rejects sparse COO/CSR operands - measured). New, additive API.
- PROPOSAL: gradients of a sparse operand are the dense gradient restricted to the stored pattern (the stored values are the parameters, every other cell a
  constant 0); verified against dense autograd masked to the pattern and against `torch.sparse.mm`'s gradient. Pattern growth is a separate dense-gradient mode, not implemented.
- Layout: one allocation per tensor (keys | vals | CSF slack); values are stored in the order of the chosen loop nest and move with their keys (one in-place sort per tensor, only when
  the plan disagrees with the stored order); the backward uses derived views (permutation + index) and never re-stores a forward tensor. Not thread-safe (the CSF cache is mutated).
- Known limits: break-even density is ~1-3 % (dense GEMM wins above ~10 %); chain3 never won; two plans that need opposite orders of one tensor would re-sort it (not hit in the tests);
  the in-place radix is unstable (duplicates summed in an unspecified order; the default ingest sort is the stable LSD); the NumCpp-only storage rebuilds its CSF per call; the NumCpp
  CSF construction has one scalar loop (duplicate segment sum); single-thread numbers only (> 2 threads not measurable here); CUDA not built or tested.
- Not done: specialised kernels / SIMD for the join (roadmap step 5 stays open), symmetric-operand savings, sparse intermediates between graph nodes of the tape (only inside one einsum).

## Dispatcher, free loop order, precision modes, persistence (`computation_graph/components/nodes/ForeSum/sparse_dispatch.*`, `csf.*`, `profile.*`)
- DISCREPANCY vs Python: none in results. Strategies agree within the rounding bound of (operands + 1) roundings, not bitwise; free-order joins sum duplicate leaves in an unspecified order.
- PROPOSAL (implemented): precision modes fast/balanced/exact for the join accumulation (default fast = the reference's float order; balanced/exact differ from the reference loop nest by
  design and the bit-equality test applies to fast only). Not implemented: bf16/fp16 storage, deterministic plan pinning.
- PROPOSAL (implemented): persisted machine profile and plan hints; they refine and never decide validity (missing/corrupt/foreign files change nothing).
- Measured limits: uniform, block, power-law and 2:4 sparsity only; one host (Sapphire Rapids container, 2 cores, 1 thread measured, +-30% jitter); the cost model still mispredicts sparse
  time by a geo-mean 0.78x (rms-log 2.1x) because conversion and iteration costs are not separately identifiable; PyTorch comparison at rank >= 7 is impossible (dense or dense-result).
  On the dense-representable rank-5 case PyTorch is faster for sparse-result-size problems (dense einsum 6.5 ms, sparse.mm 9.9 ms vs our dense-target join 7.9 ms, our COO-result join 66 ms).
- Streaming (`einsum_auto_stream`): additive API, results identical to `einsum_auto` (tests `[stream]`: join, dense, tiled dense, pairwise plan, partial sums). Torch rows of `python/logds/AGREE/experiments/benchmarks/torch_highdim.py` are
  measured in subprocesses under an address-space limit: rank 7 / 9 and the 50^6 case fail with a real `DefaultCPUAllocator` error (`oom`) for dense einsum and `sparse.mm`; `torch.einsum` on sparse
  operands fails (`reshape is not implemented for sparse tensors`); `sparse.mm` needs a dense right operand. On the dense-representable cases PyTorch from DENSE input is faster (rank 5: 3.8 ms vs our dense-target
  join 7.4 ms; 2:4 sparsity, 50% density: 2.4 ms vs 27 ms), PyTorch from SPARSE input (`sparse.mm`) is 7.0 / 24.8 ms against our 7.4 / 27 ms.

## Sorted-unique stream via output slabs (item 1A)
`einsum_stream` may now pick the free loop order even when the consumer wants sorted unique cells. The join then runs one pass per slab of the leading output label (fibres clipped by binary search to `[lo,hi)`), the slab's leaves go into a bounded buffer (`slab_leaves`, default 2^20), are radix-sorted, duplicates are summed in double and rounded once, and sorted unique batches are emitted. A pass that reaches 2x the buffer is discarded and re-run with half the slab width; small slabs widen again. No spill, no heap.
Measured (hd6_x_sparse, 1 thread, ±30% jitter): sorted-unique stream 6.4 s -> 0.34 s (materialised 0.41 s, partial-sum stream 0.14 s), sampled err_u 0, stream RSS growth ~0. hd6_huge is unchanged (the planner keeps the class order there: 21.3 s vs 21.1 s partial). Test: `[slab]` (3 equations x 3 buffer sizes, all exact, sorted, unique). Full suite: 265,335 assertions in 78 test cases pass.

## Lazy sorted runs + min-heap merge (item 1B)
For an equation with exactly ONE contracted label, `einsum_stream` can run the order "contracted label, then the output labels in output order": every value of the contracted label is then a sorted unique run. The runs are the depth-0 snapshots of the join; each keeps only its snapshot queue and a small buffer (`slab_leaves / k`, clamped to 16..4096 cells), is refilled lazily with the shared `Join`, and a binary min-heap merges them (equal keys summed in double, rounded once). Memory = k small buffers; no spill, no big sort.
Planner rule (`join_once`, streams only): runs are taken when `1.5 * (work(runs order) + 0.5*leaves + reorder) < min(w_class, w_free)`. The constant 0.5 (heap merge, visit-equivalents per leaf) is fitted on two cases only; the visit-count model itself matched measurement exactly (hd6_huge: 786M class / 286M runs predicted = measured).
Measured (1 thread, ±30%): hd6_huge 21.3 s -> 6.06 s (275M cells sorted unique, sampled err_u 0.94); hd6_x_sparse 6.4 s -> 0.28 s. On the dense-operand cases (hd5_ttm 26 ms, block 8 ms, powerlaw 23 ms, nm24 128 ms, hd7 44 ms, hd9 33 ms) the auto stream keeps the class order; a forced runs plan is 4-8x slower there (133, 64, 122, 1027, 147, 73 ms), so the rule has to stay a cost decision. Data: `bench_data/highdim_stream_runs.csv`. Not done: merge tree for several contracted labels; merging parallel morsel streams in order (the heap utility is in place, the morsel producers are not).

## Items 2-5 of the user's priority list (this session)

**2. Cheaper result format - `coo::BlockCoo` / `einsum_blocks` (first phase).** One key per non-empty ROW (flat index of its first cell) + the dense row, produced by the join itself (`csf::join_blocks`; the compact row block was already built per outer prefix, it is just no longer expanded into 12-byte cells). Needs trailing output labels owned by dense operands only (TTM, mode products, x dense factor); otherwise `block == 1` (plain cells). Measured (`bench_data/highdim_blocks.csv`): 2.3-3.0x fewer bytes (hd5_ttm 20.4 vs 57.7 MB, hd9_ttm 8 vs 19.2 MB), 3-6x faster than the cold cell-sparse join + sort (hd5_ttm 11.4 ms vs 65 ms). Tests `[blocks]`.
NOT done: carrying the format through the tape. Plan, by operator class, so the format can flow between JIT nodes: (a) zero-preserving unary ops (ReLU, LeakyReLU, Tanh, SiLU, GELU, Square, Abs, Sqrt, Scalar mul) map over `val[]` only - same loop as the dense kernel on a shorter array; (b) Hadamard / ProductAnd with a dense factor: gather the factor's rows at `key[]` (row-compressed mask), with a sparse factor: merge on keys; (c) CellWiseSum: sorted merge of two key lists (union), dense partner: scatter-add of rows; (d) reductions over the row axis: per-row reduce, over other axes: key-grouped; (e) Einsum with the block tensor as OPERAND: a CSF whose leaf level is a dense row (the leaf already is a dense block in the join); (f) everything else (softmax, gather, slice, reshape across the block axis, conv): `to_dense()` at the node boundary - the same conversion that exists today. The JIT's `may_sparse_` analysis already marks which tensors can be sparse; the next step is a `SparseValue` variant (dense | Coo | BlockCoo) in the tape's value slot, with (a)-(c) and (f) first.

**3. Skip the sparse-to-dense conversion - `Coo::dense_mirror()`.** Persistent original-layout float32 mirror, shared with the dense engine as a copy-on-write `FloatBuf` (zero copy, zero fill, zero scatter on a repeat dense route). Explicit `refresh_dense_mirror()` after in-place value edits, `drop_dense_mirror()` to release; a copy of the Coo starts without; `invalidate_csf()` drops it; counted against the memory budget (OutOfBudget). `AutoOptions::mirror` builds it on the first dense route; the dense-route cost drops the mirrored operands' zero+scatter; the plan-cache key includes the mirror state. Measured (`bench_data/dense_mirror.csv`, forced DenseFull): 1.4-3.1x per repeat call (n=96, r=4, density 0.5: 0.84 -> 0.39 ms), break-even after 1-2 calls. Test `[mirror]`.

**4. Block-hybrid row kernel.** For sparse x dense -> row joins with one contracted label whose last level is the sparse operand's leaf fibre, the fibre is consumed 4 non-zeros at a time and the output row is loaded/stored once per group (`csf::simd::axpy_group`, Highway, AVX2/AVX-512 dispatch). Same arithmetic order and rounding as 4 single axpy calls (no FMA; bit-identical, tests unchanged). `LOGDS_GROUP=0` disables it; `LOGDS_FMA=1` fuses the multiply-add (about 10% more, more accurate, NOT bit-equal to the reference order; off by default). Measured vs the one-entry kernel on 8 matricised SpMM shapes (bench_mkl, 1 thread): 2.0-4.0x faster; on the hd5-hd9 joins end to end 1.09-1.39x (best of two, +-30% jitter).

**5. MKL sparse BLAS (optional, `-DLOGDS_MKL_ROOT=<prefix>`).** `coo::mkl::spmm` for two-operand equations that matricise to S[M,K] * D[K,N] -> dense C (S in identity level order; CSR indices cached per pattern hash, values read LIVE from the Coo, no optimize step needed), used by `einsum_auto_dense` when `AutoOptions::mkl` (default true) and nnz*N >= 4096. Measured on 8 shapes (`bench_data/mkl_spmm.csv`, 1 thread): MKL 0.015-0.62 ms vs our join 0.108-1.66 ms: 3.7-8.6x faster than the join even after the group kernel (and 1.1-6x faster than the previous `auto`); err_u against a double reference 1.4-2.5 for both (equal accuracy). Not covered: sparse x sparse (mkl_sparse_spmm), batch labels, transposed layouts, threads (MKL runs with its own thread setting; the numbers are 1 thread), CUDA. The cost model has no MKL constants yet (the route is taken by rule where applicable); calibrating them per machine belongs with the cost-model refit below. Tests `[mkl]`. Kernel gap after the group kernel: our join is still 2-8x behind MKL on these shapes (at N=4: 3.4 ns vs 0.4 ns per non-zero). FMA gave only ~10%, so the multiply-add is not the bottleneck; where the rest goes (per-row iterate/dispatch, output zero-fill, row write-back) has NOT been profiled yet - that profile (callgrind on bench_overhead --profile) is the next kernel step.

## Python comparison of the SpMM / sparse x sparse cases (PyTorch 2.15 CPU, SciPy 1.18, NumPy; 1 thread)
`python/logds/AGREE/experiments/benchmarks/python_spmm.py` (data: `bench_data/python_spmm.csv`), `python/logds/AGREE/experiments/benchmarks/python_spmm_ss.py`. Same shapes and densities as `bench_mkl`, but each side draws its own random matrix (same nnz to within sampling, not the same entries). Warm medians, ms.
| M x K x N, density | our join | our auto (MKL route) | torch CSR mm | torch dense mm | scipy CSR @ dense |
|---|---|---|---|---|---|
| 4096x256x32, 0.01 | 0.108 | 0.022 | 0.067 | 0.505 | 0.077 |
| 4096x256x32, 0.1 | 0.399 | 0.101 | 0.283 | 0.498 | 0.440 |
| 4096x256x32, 0.5 | 1.662 | 0.603 | 1.020 | **0.492** | 2.065 |
| 16384x512x8, 0.02 | 1.639 | 0.187 | 0.344 | 2.412 | 0.451 |
| 16384x512x64, 0.02 | 1.491 | 0.617 | 1.264 | 7.373 | 1.643 |
| 1024x1024x128, 0.05 | 0.565 | 0.369 | 0.387 | 1.494 | 0.789 |
| 65536x64x16, 0.1 | 2.480 | 0.727 | 1.504 | 1.219 | 1.756 |
| 2048x2048x4, 0.01 | 0.148 | 0.019 | 0.028 | 1.223 | 0.074 |
Reading: (1) our pure join (no MKL) is 1.2-5x SLOWER than torch's CSR mm (which is MKL-backed) in every case - the kernel gap is real against Python, not only against raw MKL. (2) With the MKL route `auto` is 1.05-3.1x faster than the best Python route in 7 of 8 cases (torch's CSR path adds its own dispatch cost). (3) At density 0.5 torch's DENSE matmul (0.49 ms) beats everything we have (MKL sparse 0.60, our dense_full ~1.2): our dense engine is ~2.4x behind a BLAS GEMM, so a GEMM route (torch/MKL sgemm) inside `auto` would pay at the dense end - larger than the ~30% guessed earlier. (4) Sparse x sparse (hd6_x_sparse flattened, nnz 200000 x 2000, 8.0M output cells): SciPy CSR@CSR 0.93-1.18 s vs our 0.25-0.28 s sorted unique stream (0.41 s materialised); torch.sparse.mm on COO@COO did not finish within 200 s.

## Cost model, reworded: t = α + Σ β·work (not big-O)

Big-O says every route is "O(nnz·N)" or "O(M·K·N)" and hides exactly where the measured gaps live. Each route is therefore modelled as
one **additive** term (α: parse/plan/allocate/library call, independent of size) plus **multiplicative** terms (β_j × a work count w_j):

| route | t = |
|---|---|
| SparseJoin | α_J + β_leaf·(nnz·R) + β_out·(M·R) (zero-fill + write-back of the dense target) + β_visit·V (trie visits) |
| MKL SpMM | α_M + β_M·(nnz·R) |
| GEMM route | α_G + β_G·(M·K·R) + c_scatter·nnz + c_zero·(M·K)  (the last two vanish when the dense mirror is current) |
| Dense full/tiled | α_D + zero·numel + scatter·nnz + Σ_pairs (α_gemm + β_mac·MKN) + extraction |

Consequences: (1) crossover SpMM↔GEMM is at density ≈ β_G/β_M, not where the flop counts cross; (2) for tiny problems α dominates and the
cheapest route is the one with the smallest α, whatever its β; (3) conversion (scatter/zero) is a *multiplicative* cost on nnz and numel, so it
can outweigh the GEMM itself at low density — the mirror removes it.

Fit (`python/logds/AGREE/train_models/cost_model/fit_matprod.py`, weighted NNLS on 1/t, forced-route timings of the ttm family, 1 thread, ±30% jitter):

| fit on ranks | held-out | route picked = fastest | regret geo / worst |
|---|---|---|---|
| 2,3,4 | 5,6,7 | 60/69 | 1.017 / 1.60 |
| 5,6,7 | 2,3,4 | 63/72 | 1.122 / 3.26 |

Fitted constants (ns): GEMM β≈0.034–0.044 /MAC, scatter≈2.5 /nnz; join β≈0.2–0.56 /(nnz·R), α≈4.5 µs; MKL α≈2.4–6.5 µs, β≈0.07–0.12 /(nnz·R).
Honest caveat: the MKL *absolute* prediction extrapolates badly from the small ranks (held-out geo-mean pred/meas 0.06 when fitted on ranks 2–4),
because those rows are α-dominated; the routing decision is nevertheless mostly right. The worst regret (3.26×) comes from the tiny cases where
α_J≈4.5 µs vs α_M≈2.4 µs — the planner currently skips the matrix-product block when nnz·N<4096 and pays uncached parse/matricise cost.
Next: cache parse_eq/matricise per equation, drop the nnz·N<4096 skip in favour of the α-aware comparison, persist the new constants.

## Calibration from C++, GEMM route, npy interop, full sweep (2026-11-03)

* `calibrate()` (calibrate.hpp): times OUR forced MKL / GEMM / join routes on synthetic products, fits t = α + Σβ·work by weighted NNLS, validates leave-one-size-group-out, applies only a sane fit.
  Features beyond the first model: MKL and join per-row and per-output-cell terms; the GEMM route split into bare GEMM (C0 + c·M·K·max(N, N*) + pack·K·N + scale·M·N, N* by variable projection: 20 on this machine) and conversion (scatter·nnz, zero·M·K). Bare-GEMM rms log error 1.01 → 0.18; c_compute 0.0128 ns/MAC (AVX-512 peak at 2.3 GHz is 0.0136).
* All dispatcher constants are persisted and reloaded BY NAME (`dispatch_params()`, `param <name> <value>` lines in the profile; unknown names ignored, missing keep defaults). `LOGDS_PROFILE=<path>` loads on the first einsum_auto call; `LOGDS_CALIBRATE=1` calibrates and writes it when the load fails. CLI: `calibrate --out p.txt [--budget s] [--dump pts.csv]`, `--load p.txt`.
* Matrix-product route: parse once per equation (thread_local), no `nnz*N<4096` skip: tiny ttm now picks MKL (0.0018–0.0023 ms vs 0.0044–0.0064 ms).
* Sweep (821 cases, 8 workloads; scripts gen_workloads / bench_scale / bench_workloads / scale_python*.py / scale_report.py / scale_html.py): see the report. Geo-mean speed vs best Python: ttm 1.09, mttkrp 1.59, star 1.45, triangle 3.23; behind on ss 0.62, batched 0.60, outer2 0.43, chain3 0.36.
* OPEN (measured, not fixed): worst regrets (up to 39x) come from `auto` choosing dense on ~1e8-cell images. Estimated join 311 ms vs measured 5.3 ms (planner prices a fused 3-way loop nnz·R², execution is pairwise nnz·R); estimated dense 138 ms vs measured 225 ms (image cost beyond the last-level cache). Same picks with the default constants.
* The join model is the weakest fit (rms log 0.96). The calibration was fitted on matrix-product shapes only.
* Bug fixed in the generator: star equations at rank 3–5 reused label letters (private labels now x,y,z); the Python side was never affected.

## Ingest statistics and calibrate update (2026-11-03)

* `Coo::prefix_counts()` = distinct prefixes per level of the stored order (the CSF node counts), `Coo::axis_distinct()` = per-axis distinct estimate. Cached, dropped with the keys / on reorder (prefix counts only).
  n <= 16384: exact single pass (a division only where a node boundary is crossed). Larger: levels with < n/32 nodes counted EXACTLY by galloping from boundary to boundary; finer levels estimated from 4096 stratified adjacent pairs.
  Per-axis: exact up to 4096 entries, GEE estimate from a 4096-entry strided sample above.
* Measured (`bench_stats`, ranks 2-7, density ~2% random): sampled counts within 1-2.2% of brute force (up to 1e6 entries). Cost of prefix_counts as % of from_keys: nnz 1e7: 0.1-2.3%, 1e6: 0.8-6.1%, 1e5: 4-11.5% (ranks 6-7 just over 10%), 1e4: 84-147% (0.05-0.09 ms absolute).
  My first single-pass version (no sampling) cost 4-7 ns/nnz at rank >= 4 (35-50% of the load at 1e5-1e6) against my estimate of 1-2 ns: the estimate was wrong, hence the hybrid.
* Planner use: the tuple count T(L) of the free-order chooser now uses the measured prefix count when the bound labels of an operand are a prefix of its stored order, min(prod distinct, nnz) otherwise; only for operands with >= `stats_min_nnz` non-zeros
  (LOGDS_STATS_MIN overrides, huge = off). Effect on the high-dimensional suite: none measurable (A/B on hd9_ttm 30-31 ms vs 30-34 ms, strategies unchanged). A BENEFIT is not demonstrated: it needs skewed / correlated data where independence is wrong.
* calibrate(): measures the statistics cost against from_keys (stats_min_nnz = smallest size with cost <= 10%: 200000 here, 0.59 ns/nnz vs 21 ns/nnz load), adds very large dense images (up to 5e7 cells) and fits the beyond-cache conversion surcharge
  (`zero_far` 0.285 ns/cell beyond `llc_cells` = 2.5e5 cells on this machine). New persisted parameters: zero_far, llc_cells, stats_min_nnz (+ gemm_ridge_n, gemm_kn_ns, gemm_mn_ns, mkl_row_ns, mkl_cell_ns from before). Held-out routing 261/278, regret geo 1.020.
* NOT fixed by this: chain3 / batched still pick dense on ~1e8-cell images. The dense estimate moved from 138 to 162 ms (measured 225-243 ms) but the join estimate is unchanged (311 ms vs measured 5.8 ms): the planner prices a fused 3-way loop, the executor runs pairwise. That needs the sparse-aware contraction planner (extend computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp).

## Planner fixes: data-driven join estimate, header-only plan key, extraction model (2026-11-04)

**Join estimate from the operands' own statistics.** `coo::plan_einsum(eq, args)` returns the loop order and the predicted visits, leaves, dense-inner elements and output cells of the
join the executor would run, without building views or executing anything. A single multiway join is predicted from the tuple counts T(L) (independence model, measured prefix counts and
per-axis distinct counts for operands above `stats_min_nnz`); a pairwise plan is predicted step by step on virtual intermediates, mirroring the executor's greedy pair loop. The dispatcher prices
`join_fixed_us*steps + join_visit_ns*visits + join_mac_ns*inner + join_cell_ns*intermediate_cells` (+ the output terms it already had), instead of the density model.
Two bugs found while validating the predictor, both in the predictor and not in the model: (1) the dry run planned the streaming path's lazy-runs order while the eager executor runs the class
order (visits then 3.6x low); (2) the distinct output cells were not capped by the number of terms. After both, predicted visits are within 2x on all 110 sparse x sparse cases (bias +13%,
rms 0.18 in log), output cells within 2x on 99%.

**Effect on `auto` (448 workload cases, one thread, regret = auto / best of our forced routes):** worst regret 39x -> 3.0x, geo 1.071 -> 1.047, cases above 1.5: 29 -> 24.
chain3 at 1e8 cells: 219 -> 5.5 ms; batched: 275 -> 33 ms. The tiny cases that remain are microsecond-scale (fixed costs), plus outer2 at density 0.5 (n = 5..10).

**Dense -> COO extraction needed a branch-misprediction term.** Measured beyond the last-level cache: 1.4 ns/cell at density 0.001, 2.8 at 0.1, 4.6 at 0.25, 6.8 at 0.5, 5.6 at 0.9. Model per element:
`scan + nnz_term*p + mis*2p(1-p)`. Fitted per machine by `calibrate` (new "extraction" fit; rms log 0.12 here). Before this, the dense route's estimate for a 25%-dense 1e8-cell result was 4x low.

**Negative results (kept so they are not repeated).**
- A least-squares fit of the join cost (features: steps, node, leaf, inner, intermediate, output, dense-output elements, pre-reduction nnz), also weighted toward the crossover, routes WORSE than the
  hand-set constants out of sample (leave-one-family-out regret geo 1.083 vs 1.053; chain3 cases above 1.5 went 11 -> 26). Fitting time is not fitting decisions. The adopted change comes from a
  direct grid search on routing regret over three parameters: `join_visit_ns` 9 -> 6 (in-sample geo 1.037, worst 2.3x; held-out it ties, 1.055 vs 1.053, outer2 being the family that pulls elsewhere).
- A density-only rule for small problems is worse than the cost model on the same yardstick (geo 1.19-1.21 vs 1.09-1.11 for images up to 1e4..1e5 cells). Dense is NOT always better when tiny:
  with a dense time under 0.01 ms, dense is within 10% of the best route in 0 of 14 cases (MKL wins 10, join 4). Tiny cases are also where the loss is smallest: cases whose best route takes < 0.2 ms are
  0.4% of the time `auto` loses; 90% of it is in cases above 10 ms.
- Join accuracy vs the best Python route (units of u*sum|terms|): mttkrp 1.2-2.3 u vs 0.6-0.9 u, chain3 1.6x on geo-mean. `LOGDS_PRECISION` has no effect on mttkrp (identical to 7 digits): that path
  already accumulates in double, the residual is per-term float product rounding. Not fixed; a double-precision leaf product should reach the 0.5 u floor (open).

**Header-only plan key.** Everything the cost model reads below `stats_min_nnz` is in the tensors' headers (dims, nnz, stored order, mirror flag). For small problems the plan is looked up by a key built
from those alone, without the O(nnz) pattern hash; a plan is stored under it only when it carries nothing pattern-specific (no pruned pages). A fresh tensor object with the same header then costs 14 us
instead of 60 us on a 9 us call (header hit on 290 of 305 small cases). `plan_cache_size()` counts distinct plans. Test: "plan cache: the header-only key never shares a pattern-specific plan".

**Target design (not built).** Statistics belong to the materialised tensor, are produced by the node that builds it (nnz, level node counts and fibre-length histogram fall out of the CSF build pass),
and the next node plans from them; static look-ahead over a graph uses the predictor and is re-planned when the real statistics exist. Per-depth, per-strategy pricing of the join (run, bitmap AND,
probe, SIMD merge, linear merge, leapfrog) with branch-and-bound pruning on cheap bounds is the next model step; scanned non-matches are not in `visits`.

### Multi-factor inner row (`join_mac_multi_ns`), auto precision, profile checksum (2026-11-04)
- Join cost gained `β_multi·inner·nd` for joins with >=2 dense factors (MTTKRP). mttkrp routing vs best route, 117 cases, valid derived profiles: before 15 bad (>1.5x), worst 7.2x; with 0.44: 2 bad, worst 1.93x, geo 1.024; with the calibrate-fitted 0.27: 5 bad, worst 2.84x. The calibrate fit (18 points, rms log ~0.5) is therefore reported but NOT applied; 0.44 comes from the regression on the 117 cases.
- `calibrate` currently rejects the whole fit on this machine (poor generic sparse_join fit, rms log 1.14), so profiles are produced with `calibrate --derive base --out new --set name=value --precision N`. Hand-edited profiles are rejected by the checksum and silently fall back to defaults; this invalidated wl_full6 and the first "precision has no effect" finding.
- Precision default is now `auto` (balanced accumulation iff predicted terms per output cell >= 64): mttkrp error below Python at no time cost; a global balanced default slowed chain3/batched join by 63-71%.
- Full suite after the change: 86 test cases / 336361 assertions pass.
- Not yet re-run: workload-family regression sweep with `join_mac_multi_ns=0.44` (chain3/batched/star/triangle/outer2).

### Header-only fast path, per-depth scan term, workload sweep (2026-11-04)
- **Header fast path in the decision.** On a plan miss with all operands below the statistics threshold, `run_auto` now tries to decide from headers (dims, nnz) before calling `plan_einsum`: (a) dense estimate below the join's fixed-cost floor (exact lower bound; fires on 3/210 small cases, all star), (b) one sparse x one dense operand: join leaves = nnz and inner work = nnz * (extent of the dense-only labels) exactly, visits within [nnz, rank*nnz], so the join cost is an interval; decided when the dense estimate clears it by 1.5x (dense model held-out rms log ~0.25). Fires on 33/210 small cases (30 batched -> join, 3 star -> dense), 0 decision changes against the full planner, planner time on those cases 36 -> 22 us. `PlanInfo::header_decided`. Weak: the interval is only tight for 2-operand sparse x dense; everything else still plans. The first-call total on all small cases moved 149 -> 119 us median in one run but that is not attributable to this (exec time dominates and is noisy).
- **Per-depth scan term (negative result).** `JoinPlan::scan` = sum over depths where >= 2 sparse operands own the label of N_d * min_k f_k - T_{d+1} (candidates scanned by the shortest-fibre intersection minus matches). Fitted free on 389 workload cases the coefficient is 1-3 ns and rms log does not improve for star/triangle (1.17 -> 1.19) and only slightly overall (1.45 -> 1.41). It is reported (bench_workloads `f_scan`) but NOT priced in the dispatcher. The dominant error of the join time model on star/triangle is the independence visit/output prediction and a ~9 us fixed cost vs the 2 us hand-set (the hand-set value is what routing regret preferred), not the unscanned non-matches. Per-strategy (merge/probe/bitmap) pricing is therefore not implemented: no evidence it would change a decision.
- **Workload sweep, profile = lg_profile_v2 + join_visit_ns=6, join_mac_multi_ns=0.44, precision auto** (448 cases, auto vs best of join/dense/mkl/gemm): cases more than 1.5x slower than the best route 50 -> 38, worst 9.75x -> 2.38x, geo 1.123 -> 1.089. Per family (geo / worst / bad): batched 1.231/5.83/21 -> 1.201/2.38/21, chain3 1.182/9.75/25 -> 1.108/2.29/15, outer2 1.115/1.84/2 -> 1.048/1.23/0, star 1.106/1.40/0 -> 1.114/1.64/1, triangle 0.891/1.93/2 -> 0.895/1.53/1. (The earlier run's profile differed in more than this one constant, so the table is a before/after of the whole planner state, not of the mac constant alone.)
- **CORRECTION (same day): the "13 us vs 7 us warm call" was a benchmark artifact, not dispatcher overhead.** The timed lambda of `bench_workloads` also ran the error check against the reference on every rep and, for `auto` only, built the `why` string and copied the join plan. Measured in one process (`probe_warm_loop`, 9 x 2000 calls, steady state): auto 5.07 us vs bare `coo::einsum` 3.98 us (batched_r4_n10_d0.001), 9.97 vs 9.71 (r3_n22_d0.01), 10.56 vs 9.13 (r3_n100_d0.0001); auto equals forced join. Callgrind (steady state, 61.5k instr/call): executor 84%, dispatcher ~16% (budget_bytes getenv 3.4%, ~110 mallocs/call ~25% of all instructions, run_auto self 3.6%). So the warm-path shortcut can win at most ~0.3-1.4 us per call; it is not implemented. A first-call exploration run of the alternative route (explore_after = 8) is in the loop too and is a one-off ~10k instr per run.
- **Sweep with the harness fixed (call alone timed; wl_full10):** more than 1.5x slower than best 38 -> 24, geo 1.089 -> 1.033, worst 2.39x. batched 21 -> 4 bad (geo 1.033), chain3 15 -> 17 (geo 1.096, noise), outer2 0, star 0, triangle 3. 21 of the 24 are REAL routing misses: auto picks the join, dense is 1.7-2.4x faster (mostly chain3, tiny cases and chain3_r3_n100_d0.01 2.39x). That is the next planner target.
- Tests: 87 test cases / 340826 assertions pass (new: header fast path matches the forced join).

### Dense route: two performance bugs, the node cost model, and the Python gap (2026-11-04, evening)
**Host change.** Between 02:24 and 02:43 the sandbox moved to another host (Xeon 2.30 GHz -> 2.10 GHz, kernel fc-v230 -> fc-v233). Every saved profile is then rejected ("profile of another machine") and the run silently uses the built-in defaults; `all_python.csv` (22:01 on 11-03) and `wl_full10.csv` (02:24) are old-host numbers, `wl_chain11/12.csv` and the dense fits are new-host. The "new dense formula is worse on chain3" comparison (wl_chain11 vs wl_full10) mixed hosts AND ignored the profile: WITHDRAWN. `calibrate --derive` now loads a foreign-host profile and saves it with this host's fingerprint. Everything below the line "re-baseline" was re-run on the new host.

**Finding 1 (routing is not the Python gap).** On the old-host data: auto/best-of-our-routes geo 1.03 (batched), 1.10 (chain3), 1.01 (outer2), 1.09 (star), 0.88 (triangle); but best-of-ours/best-of-Python geo 1.40, 2.27, 2.08, 0.74, 0.39 (Python faster in 81/117, 128/141, 30/45, 34/74, 13/71). The deficit is in the kernels/around them, not in the choice between them.

**Finding 2 (what Python runs).** `torch.linalg.multi_dot([A,P1,P2])` = DP over the chain, then `aten::mm(P1,P2)` (tiny) and `aten::mm(A, P12)`, both MKL 2024.2 `sgemm`; order A(P1P2) is 2.3x faster than (AP1)P2 on the large case (240 vs 545 ms). Our `EinsumPlanner` picks the same order and `kernels::sgemm` is the same MKL (libmkl_rt from the same environment). NdVec::einsum alone on the large shape = 253 ms vs torch 240 ms.

**Finding 3 (two bugs in `DenseRun`, both fixed).**
 (a) `densify()` allocated and zero-filled a full dense tensor BEFORE taking the zero-copy mirror shortcut and then discarded it: 476 -> 262 ms on chain3_r7_n14_d0.01 (1e8 cells; torch_dense 241 ms). 
 (b) the scatter loop at the end of `step()` did `kept.at(l)` (std::map) + `old_of` per output element per label, i.e. thousands of instructions per cell when the page prefilter had pruned: 1919 -> 135 us on chain3_r4_n18_d0.0001 (forced dense; the remaining difference to 51 us is the full-output zero fill). Replaced by per-label precomputed offsets and a gather-add inner loop. 
 These inflated every forced-dense measurement of the earlier sweeps (not the join), so the dense baselines of wl_full3..10 are pessimistic.

**Finding 4 (allocation is a first-order dense cost).** A bare sgemm into a reused buffer on the large shape: 81 ms; the same with a fresh 421 MB output each call: 273 ms (first touch of fresh pages). PyTorch pays it too. The old `moved*copy` constant was hiding this.

**Dense node model.** Per pairwise sgemm node: nb*(call + mac*m*k*max(n,ridge) + kn*k*n + mn*m*n) (+ naive loop for tiny batches) + perm*permuted elements + alloc*produced elements + alloc_far*(produced elements beyond llc_cells, per tensor). Fitted by NNLS (weights 1/t) on 448 timed NdVec::einsum runs of the workload shapes (probe_dense_fit): call 79 ns, mac 0.0145, kn 0.40, mn 0, naive 0.30, perm 0.28, alloc 0.194, alloc_far 0.419 ns/element; rms log 0.54 (batched 0.40, chain3 0.56, outer2 0.71, star 0.64, triangle 0.49), worst x5.2. The legacy shape (flops*mac + moved*copy) refit on the same data: rms log 1.97. Switch: `dense_node_model` (1 = node model, 0 = legacy). No pack-A column was offered to the fit (not exported by the work counters): open.

**Like-for-like (Priority 5), status.** Python times its own pre-built CSR / dense operands (conversion in `conv_*_ms`, not timed); our bench now has `dense_mirror` / `auto_mirror` routes (persistent dense image, same scope) and times the einsum call alone. Python numbers are being re-measured on this host.

## Batched products, first-touch and the measurement method (2026-11-04)

**Method.** Benchmarks that run all routes of all cases in one process are not reliable on this VM: a fresh 330 MB output costs 2-5x more after other routes have left large mirrors behind
(`batched_r6_n22_d0.0001`: 350 ms in a 117-case sweep, 144 ms in its own process). All figures below come from ONE PROCESS PER CASE on core 0 with nothing else running, for the C++ side
(`/tmp/sweep1.sh`) and for Python (`/tmp/pysweep.sh` -> `python/logds/AGREE/experiments/exp1bc/scale_python2.py --only`). The stored `py_new.csv` was off by -60%..+140% against the clean re-run (e.g. `torch.bmm`
`r3_n215_d0.5`: 3.08 ms stored, 7.9 ms clean), so every ratio built on it was withdrawn.

**Batched matrix products.** `mkl::matricise_batched` folds shared-and-kept labels into a block-diagonal CSR (row = b*M+m, col = b*K+k) over contiguous dense blocks; `mkl::spmm(..., batch, beta)`;
per-block `sgemm` for the dense image. Tests: batched equations on every route, empty operands, dirty output buffers (MKL with beta = 0 overwrites every cell, also empty rows).
Fixed on the way: `DenseRun::densify` read out of bounds when pruning left an empty extent.

**What the MKL cost really is.** `probe_mkl_shape`/`probe_mkl_batched`: thread count is irrelevant (default and MKL_NUM_THREADS=1 agree within 3%); row count and gather width barely matter;
the time is the write of C: 0.2 ns/cell while C fits in cache, 0.5 ns/cell beyond ~17 MB, plus the FIRST TOUCH of a fresh output (0.43-0.45 ns/B, i.e. 100 of 144 ms for 330 MB). An earlier
explanation in terms of gather misses and per-row overhead was wrong for the hyper-sparse cases (11k non-zeros cannot cost 350 ms of misses) and was withdrawn.

**Removing the first touch.** `coo::scratch` (grow-only, thread-local, touched once, obeys the memory budget) and `einsum_auto_dense_into(eq, args, out, n, accumulate)` write into a buffer the
caller owns; `accumulate` is MKL/GEMM beta = 1 (gradient accumulation across consumers). `r6_n22`: 137-150 ms by value, 46-48 ms `_into`. Saved forward values and gradients belong to their node
(allocated once); the scratch is for transients only. Transparent huge pages (`MADV_HUGEPAGE`, 2 MB aligned) cut a by-value 330 MB result to ~75 ms (SciPy: 77.6 ms; NumPy does this) but
stalled for 1.5-5 s in about one run in ten on this Firecracker VM, so they are OPT-IN (`LOGDS_HUGEPAGES=1`).

**Planner.** Always choosing MKL SpMM for batched products gives 4 regrets of 67 (densities 0.01-0.5); a refit batched constant set gives 3 (leave-one-out): not significant, constants unchanged.
The dispatcher's own per-call overhead on tiny matrix products is ~0.5 us above a bare `mkl::spmm` (best of 200), so a decision/handle cache cannot help; the 26 us gaps seen in sweeps were cache
warmth. Against clean Python (117 batched cases): `auto_into` slower in 13, worst 1.36x (half-dense cases where `torch.bmm` wins), median ratio 0.56.

## Pairwise chain route, compiled equations and the dense-output term (2026-11-04)

**Route.** For three operands with one sparse factor (chain `S*D1*D2`, star with a sparse centre) auto now has a candidate `pairwise_chain`: MKL SpMM `S*D1 -> I` (a dense intermediate, batch|M|N), then the dense engine on `I,D2`. Candidate B (a fused row-workspace kernel, `fused_chain.cpp`, TACO's workspace idea) is correct but latency-bound: in a 42-shape probe it beat the pairwise route in 9 (the smallest) and needs hand-vectorised intrinsics to compete. It stays reachable by force only (`Strategy::ChainFused`); its constants are guesses, not calibrated.

**Compiled equation (`equation.hpp/.cpp`).** The einsum text is compiled once into label ids, per-operand axis tables and 64-bit label masks (constexpr: `"ab,by,yz->az"_eq`; runtime: `compile_equation` interns it, so a hit is one hash + memcmp). The matrix-product and chain routes classify a pair as batch / M / K / N with three mask operations (`classify_pair`, `pair_out_matches`) and cache their decision in an integer-keyed per-thread table (equation id, constants generation, nnz, mirror flag, force, all shapes) that also stores the intermediate shape and the second-step equation. A warm call does no string work and no cost estimate; memory is checked at execution, never cached. `einsum_auto_dense(_into)` have `const Equation&` overloads; the string versions intern and forward. `clear_plan_cache()` bumps the generation. The general planner (`run_auto`) still takes strings.

**Cost-model deficiency found by the sweep.** The join's dense-output price was `dense_target * out_elems` = 0.15 ns/cell. Measured on tiny-nnz cases (work negligible): ~0.5 ns/cell up to 6M cells, ~1.1-1.4 at 12-16M, **3.5-3.7 ns/cell at 40-120M cells** (the join zero-fills a fresh DRAM-resident output after the pages are faulted; a GEMM overwrites it). The estimate was 5-22x too low for rank 5-7 chains whose dense output is 160-480 MB, so auto picked the join where `dense_mirror` / `pairwise_chain` were 30% faster. Added `dense_target_far = 1.2 ns` per output element beyond `llc_cells` (join only; not yet in the profile file format, default applies).

**chain3 (141 cases, one process per case, core 0, vs clean Python re-timed the same way)**

| | before route A | A + decision cache + Equation | + `dense_target_far` |
|---|---|---|---|
| auto slower than best Python | 105 | 61 | **52** |
| >1.5x slower | 50 | 23 | **11** |
| >3x slower | 18 | 3 | **1** |
| median ratio auto/Python | 1.25 | 0.95 | **0.84** |
| material regrets (>1.1x and >0.05 ms vs best forced route) | - | 29 | **12** |
| sum of auto times | - | 2813 ms | **2202 ms** (oracle of forced routes 2304) |

Remaining slower-than-Python cases are rank-2..4 micro-problems (tens of microseconds, fixed overhead) and the 3162/10000 rank-2 cases at density 0.5. Strategies chosen: 38 pairwise_chain, 13 sparse_join, 90 dense_full. All 98 test cases pass (342019 assertions).

## A1: RowSparse output (sparse prefix, dense rows) for S*D1*D2 chains (2026-11-04)

**Why.** Dense delivery of a rank-5..7 chain writes 160-480 MB of mostly zeros (zero-fill 3.6 ns/cell); COO delivery emits every cell of the support (3.8 ns/cell) and loses by up to 400x when the support is large. The support of `S[M..,K] * D1[K,N] * D2[N,Z..]` is whole rows of Z cells, so `RowSparse` (`row_sparse.hpp`) stores one sorted linear key per touched row plus `tail = prod(Z)` dense cells: index and emit cost are paid per row, empty rows are never allocated or filled. COO is the interchange (`to_coo`), `to_dense` the dense image; CSF views for a later join are built from the COO on demand.

**Kernel.** `fused::chain_rows_sparse`: one pass over the sorted keys of S, a dense workspace `w[N] = sum_k S[m,k] D1[k,:]` per row, then `out[row,:] = w * D2` into a compact buffer (two passes: count rows, then fill; the data buffer is allocated uninitialised - `std::vector::resize` zero-filled it and doubled the first-touch cost: far term 4.19 -> 1.03 ns/cell, total 2061 -> 1812 ms). Entry: `einsum_rows(const Equation&, args, RowSparse&, double* est_ms)` (force-only, experimental; returns false for equations that are not this shape).

**Time equation (header inputs only).** `rows = M(1 - exp(-nnz/M))`;  `t = fixed + c1*nnz*N + c2*rows*N*Z + c3*rows + c4*max(0, rows*Z - llc_cells)`.
NNLS on relative error over the 141 chain3 cases: fixed 0.0145 us, c1 0.377 ns, c2 0.428 ns, c3 0, c4 1.03 ns; rms log error 0.172, worst 1.8x, identical on a 2-fold split (before the fit the guessed constants were 3x low, rms log 1.15). Needs the nnz and M only; with ingest statistics `rows` can be the exact count.

**chain3, sparse delivery, 141 cases, one process per case on core 0 (sum of times)**

| COO auto | RowSparse | dense auto | best of the three per case |
|---|---|---|---|
| 10063 ms | **1812 ms** | 2202 ms | **628 ms** |

RowSparse beats COO-auto in 128/141 cases and dense-auto in 54/141; the oracle over the three formats is 3.5x faster than dense delivery alone and 4.2x faster than the best Python (2623 ms, dense delivery). Precision identical to auto (same `err_u`, e.g. 34.96 u on r7_n14_d0.0001). Test: `[rows]` (813 assertions, includes an empty sparse operand); full suite 99 cases pass.

**Not merged into auto yet.** Gate not met: it needs the format selector (A4) and evidence on star / MTTKRP-like families. Auto restructuring implied: candidates are (route, output format) pairs, each with `applicable / estimate / run`; the planner picks the cheapest delivery for callers that accept RowSparse/COO.

## A2: Gustavson sparse x sparse product, skew and the estimator tiers (2026-11-04)

**New family `spgemm`** (`python/logds/AGREE/data_gen/gen_spgemm.py`, Python baseline branch in `python/logds/AGREE/experiments/exp1bc/scale_python2.py`): `C = A @ B`, both sparse, `n in {100..10000}`, density `{1e-3,1e-2,1e-1}`, skew alpha `{0, 0.8, 1.3}` (index probability ~ (i+1)^-alpha on the contracted label, hub columns of A meet hub rows of B), 34 cases. Skew raises the flops of the same nnz by 10-100x (n1000_d1e-3: 1e3 -> 8.8e4).

**What the existing auto does here (sparse delivery):** the multiway join is 5-85x slower than SciPy's CSR@CSR (n3162_d0.01_s0: 2988 ms vs 37.5 ms), sum over the 34 cases 13726 ms vs best Python 681 ms. The join is the wrong kernel for a plain sparse x sparse product with accumulation.

**Kernel (`spgemm.hpp/.cpp`).** Gustavson row-by-row with a dense accumulator, CSR indices (32 bit) cached per pattern. Two accumulator bookkeepings chosen per row by its flop count against `N/64`: short rows keep a list of touched columns (stamp array, sort), long rows set one bit per product in a touched-column BITMAP (no branch) and emit by scanning the words with ctz. The first version scanned the stamp array per column: at 10-50% fill the test mispredicts about every other column - 57 ms -> 22 ms on n3162_d0.01_s0 after the bitmap. Two variants: two-phase (symbolic count, exact allocation, in-place fill) and one-phase (growing buffers + one copy); neither dominates (one-phase wins for small outputs, two-phase for large). Operands left in another loop order by an earlier query are restored with one in-place sort.

**Results (34 cases, one process each, core 0, sparse delivery, results canonical sorted COO; SciPy's result is an unsorted CSR):**

| auto (join / dense) | Gustavson 2-phase | Gustavson 1-phase | best Python |
|---|---|---|---|
| 13726 ms | **987 ms** | 1084 ms | 681 ms |

Best of the two phases beats the best Python in 19 of 34 cases (median ratio 0.72). It loses where d=0.1 (torch dense GEMM wins at n<=1000: 17.7 ms vs 34-127 ms) and at the heaviest skew (n3162_d0.01_s1.3: 442 vs 318 ms, n3162_d0.001_s1.3: 62 vs 37 ms). Precision: max 1.7 u over all cases, same as auto and SciPy.

**Estimator tiers (the point of the family).** `python/logds/AGREE/train_models/cost_model/fit_spgemm.py`: forward selection over structural terms, NNLS on relative error, leave-one-n-out CV.
- *stats tier* (exact flops from the row-length walk `sum_k colcount_A(k) * rowcount_B(k)`, expected output `N(1-exp(-f_row/N))`, non-empty rows): two-phase terms `{flops, rows, 1, rowscan, outlogs}`, **LOFO rms log error 0.23, worst 2.0x**.
- *header tier* (uniform `nnzA*nnzB/K`): **rms log 1.32, worst 79x** - skew breaks the header estimate by up to two orders of magnitude, as predicted; the stats tier removes it at O(nnz(A)) once per pattern pair (cached).

## outer2: direct Kronecker emit (2026-11-04)

**Kernel** (`outer.hpp/.cpp`, `einsum_outer`, force-only): an outer product has no shared and no summed label, so nothing is accumulated; the result is the Kronecker product of the two sorted entry lists, emitted in order: `key(i,j) = keyA[i]*numel(B) + keyB[j]`, `val = valA[i]*valB[j]`, `nnzA*nnzB` entries written once into a block allocated uninitialised (AVX-512/AVX2/default clones). Accepts output label order A-then-B or B-then-A; interleaved orders, shared labels and private sums are refused (general planner). Test `[outer]` (4722 assertions).

**Results, 45 cases (one process each, core 0, sparse delivery, canonical sorted COO, max err 0.98 u):** sum auto 3484 ms | **direct emit 710 ms** | best Python 493 ms (torch_csr 494 ms but unsorted, unvalidated, error not checked; scipy kron 6129 ms). Faster than the best Python in 39/45; the 6 slower are 1.1-1.5x (the three largest, 25-29M entries = 340 MB written: bandwidth / first-touch bound, ~0.43 ns/B; the n=10000 d=0.1 case at 2.2 ms vs 1.4 ms is the fixed cost of two small allocations).

**Time equation (header inputs only: nnzA, nnzB).** Forward selection + NNLS on relative error, leave-one-RANK-out: `t = 0.6 us + 4.5 ns*(nnzA+nnzB)/2... [coefficients: out_ge_llc 1.73, nnz 4.52, far 8.56, fixed 0.60 us, out 0.34 ns]` with `out = nnzA*nnzB`: `t = 0.6us + 0.34*out + 1.73*max(0, out-2e5) + 8.56*max(0, out-5.3e6) + 4.52*(nnzA+nnzB)` ns; rms log error 0.115, worst 1.4x. No statistics needed: the output size is exact from the headers.

**Relation to the graph-join literature** (Bergami et al., "On Joining Graphs", arXiv:1608.05594): their conjunctive join is the Kronecker (tensor) product of the two graphs restricted to theta-matched vertex pairs, evaluated by co-grouping vertices by a hash of the join key and pairing only inside equal-hash groups. With theta = true (our outer2) nothing is pruned and the output is inherently nnzA*nnzB, so the kernel is bandwidth-bound as above. The co-grouping idea matters for the *restricted* case (a shared key = our multiway join / Gustavson; skip neighbours not in the key intersection = our page prefilter).

### outer2 delivery variants (2026-11-04): by value, reused block, pull-style stream, non-temporal stores

| 45 cases, sum of ms | auto (join) | emit by value | emit into a reused block | pull-style stream (never materialised) | best Python |
|---|---|---|---|---|---|
| | 3592 | 769 | **212** | **52** | 493 |

- *By value* pays the first-touch of a fresh result block (the 25-29M-entry cases: 340 MB at ~0.43 ns/B); 4 of 45 cases slower than the best Python (2 by > 1.5x).
- *Reused block* (`einsum_outer` into an `out` of the right size/dims: same storage rewritten, no allocation, no first touch - the node-owned buffer of the tape): 212 ms, 1 case slower than Python (< 1.5x), median ratio 0.18. r3_n22_d0.5: 272 -> 79 ms; Python 182.
- *Pull-style stream* (`outer::stream`, bounded blocks of 2^16 entries in one reused buffer, sink = checksum; memory 768 KB whatever nnzA*nnzB is): 17 ms for 28M entries (0.6 ns/entry, ~19 GB/s) - materialisation is 94% of the by-value time. Not comparable with Python (which materialises); it is the right delivery when the consumer reduces or feeds the next contraction. The 34 "slower" small cases were the block buffer allocated at 2^16 entries; fixed (block <= nnzA*nnzB).
- *Non-temporal (streaming) stores* for the row bodies: **negative** (381 vs 284 ms, 318 vs 243 ms): the time is page first-touch (kernel zeroing + faults), which NT stores do not avoid and the lost write-combining in cache hurts; code removed.

## Batched live-row products (A3a MKL on compact CSR, A3b own kernel) - 117 cases

Query: `apq,aqz->apz` (and rank 4-7 variants): a block-diagonal sparse matrix times contiguous dense blocks. A whole-matrix SpMM (MKL, scipy, torch) writes every cell of the
Bt*M*N output; when most (b,p) rows are empty that output pass is the whole cost. `coo::batched::run` (src/backends/batched.cpp) touches only the live rows:
- A3a: compact CSR over live rows (cached per pattern) + one MKL SpMM into a compact block; A3b: own register-accumulator row kernel (N=16 specialised, target_clones).
- Delivery: RowSparse (live rows only) or dense into a lazily zeroed buffer (`FloatBuf::zeroed`: untouched zero pages are never faulted). Huge-page advice is chosen per case by
  `batched::prefer_huge` (page model: expected touched 4K pages x 2.2 us vs touched 2M pages x 500 us). Huge pages cost 100 -> 50 ms at d=1e-3 (rank5 n40) and would cost 2x at d=1e-4.
Results (sweep `/tmp/wl_batched_G.csv`, one process per case, core 0, err_u max 2.06 - same scale as auto):
- Dense by value, best of ours (old routes U new) vs best Python: 93/117 faster (old routes alone 89); total 791 ms vs 1360 ms. New routes win 38 cases, all at d<=1e-2; by density: d1e-4 236->108 ms, d1e-3 406->200, d1e-2 471->286, d0.1 173->113, d0.5 74->84 (0/20 beaten there: torch_dense batched GEMM wins; a cblas batched-GEMM route is missing).
- RowSparse delivery: 411 ms total, 0.02-6 ms where Python takes 7-1000 ms (not like-for-like with Python's dense output).
- Losses: 24 cases, 10 at d=0.5, most under 3 ms (timer noise region); worst 3.9x at 0.01 ms.
- Time equations (python/logds/AGREE/train_models/cost_model/fit_batched.py, forward selection + NNLS, leave-one-rank-out CV mean |rel err|): own RowSparse 1.80*live*N+0.162*nnz*N+0.0007 (29%); MKL RowSparse 0.47*live*N+0.135*nnz*N+0.002 (37%); own dense 1.76*live*N+0.134*tot*N+0.154*nnz*N (37%); MKL dense 0.173*tot*N+0.74*live*N+0.137*nnz*N (41%); units ms per 1e6. Errors are dominated by sub-ms cases; the fit is adequate for the route choice, not for absolute prediction.
- Open: not yet wired into auto (needs per-slice live-row count at ingest; delivery-format selector); batched GEMM for d>=0.1.

## Star (sbx,sby,sbz->s): factorised reduce-then-intersect - 74 cases

Trace: x, y, z each occur in ONE operand and not in the output, so out[s] = sum_b prod_i (sum_private T_i[s,b,private]). `coo::star::run` (src/backends/star.cpp) sums the private
labels first in one linear pass per operand (keys+values, or the persistent dense mirror), leaving sorted (s,b) lists that are intersected by galloping from the shortest. Reductions
accumulate in double (error 3-10x below auto's). It is exact for any such equation (shared labels in the same order, output a prefix of them); anything else is refused.
Sweep `/tmp/wl_star_G.csv` (one process per case, core 0), best of ours vs best Python:
- beats Python on 45/74 (previous routes alone 34): d1e-4 16/16, d1e-3 15/16, d1e-2 13/16, d0.1 1/16, d0.5 0/10. Totals per density (ms) py/old/best: 9.0/0.4/0.2, 11.6/1.9/1.4, 26.1/17.4/13.3, 43.5/153.9/74.3, 2.0/17.8/4.1.
- Remaining losses are d>=0.1, where Python sums dense float rows (4 B/cell, cache-resident) and we read 12 B/nonzero or a dense mirror at about the single-core bandwidth (~10 GB/s measured);
  tried and rejected: galloping vs 32-key counting for group ends (no gain), 8-lane dense row sums with lane tails (0.22 -> 0.14 ms at n46 d0.5, still 2.3x Python). Closing it needs multithreading or a pattern-bitmap + value-run format, not a better loop.
- Time equations (leave-one-rank-out CV): star = 0.0012 + 1.48 ns*nnz + 15.3 ns*reduced_entries + 36.8 ns*matches (15%); star_mirror = 0.41 ns*cells + 9.95 ns*reduced_entries (30%).
- Not wired into auto yet (planner must detect the private-label shape from the Equation; a header estimate is nnz-linear, so it needs no probing).

### Star, closing: bitmap variant, Highway reduction kernels (sweep `/tmp/wl_star_H.csv`)
- Python's dense sum is not bandwidth-bound at 10 GB/s: torch reaches ~20 GB/s on a 4 MB operand (1 thread, core 0). The loop, not the bytes, was the gap: scalar-lane tails and a double-precision horizontal sum per run. A micro-benchmark
  (`/tmp/rs.cpp`: current 0.18 / 4-accumulator + masked tail 0.16 ms per 4 MB, 22-25 GB/s) fixed the design; it is now a Highway kernel (`star_simd.cpp`, runtime dispatch, `LOGDS_SIMD` cap; same speed as the raw AVX2 version).
- Third reducer, `bitmap`: pattern bitmap (1 bit/cell, cached per pattern) + packed values, group boundaries from popcounts, no key read. It wins where the dense mirror is huge (n3162 d0.1: 1.5 ms vs mirror 15, keys 6, Python 2.0).
- Result, best of ours vs best Python: beats Python on 57/74 (previous routes 35; first star version 45). d1e-4 16/16, d1e-3 15/16, d1e-2 14/16, d0.1 8/16, d0.5 4/10. Winners: keys 32, bitmap 12, mirror 17, older routes 13.
  Totals (ms) py/old/best: d0.1 43.5/152.1/66.3 (the loss is rank5 n25: 35 vs 18 ms), d0.5 2.0/18.5/1.8. Remaining 17 losses: worst 2.6x, nearly all < 0.2 ms absolute except rank5 n25 d0.1.
- Run-to-run timing noise of this VM is ~2x on 1 ms cases (the same kernel gave 0.7-1.5 ms across VM restarts), so the d>=0.1 comparisons are within noise at the margin; the kernel micro-benchmarks are the reliable signal.
- Max err_u of the star routes 2.02 (same scale as auto).

## Route registry and the C++ retuning loop (auto restructuring)

Design (include/logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp, tune.hpp; src/backends/routes*.cpp, tune.cpp; CLI src/examples/tune_routes.cpp):
- A `Route` = probe (applicability + FEATURES from headers / cached ingest statistics, never a speculative run) + predictor (`Model`: sum of coefficient x product-of-features terms, data not code) + run (the kernel,
  delivering its native `Output`: dense buffer, COO or RowSparse). Built-in routes: batched.{own,mkl}.{rowsparse,dense}, star.{keys,mirror,bitmap}, outer.emit, rows.chain, spgemm.twophase, and one
  `legacy.<family>.{dense,coo}` route per family that runs the general planner (AutoOptions::routes = false) so planner and specialised kernels are ranked by the same kind of model.
  A new kernel is one `register_route` call; a new decision rule is a new Model; nothing in the dispatcher changes.
- `choose` ranks applicable routes by predicted ms + the modelled conversion from the native format to the requested one (`Request::want`: Any / Dense / Coo; RowSparse is native-only).
  Conversion costs and thresholds are named parameters (`conv.*`, `allow_mirror`; the `conv.*` are measured by `tune_routes conversions`). The machine constants `llc_cells`, `hp4_us` and `hp2_us` are NOT in the models file: they live in the machine configuration file (`machine.hpp`; `$LOGDS_MACHINE` or `<project>/config/machine.conf`), which `tune_routes measure/cover/add-eq/conversions` measures the first time it runs. (Earlier versions kept hand-measured defaults for them and described them as re-fitted; they were not.) Dense results that do not fit the memory budget are never chosen (the planner refuses or tiles).
  `einsum_auto` / `einsum_auto_dense` consult the registry first (AutoOptions::routes, default on; PlanInfo::route names the winner, Strategy::Routed); when the planner ranks first it runs directly with no wrapper.
- Retuning with no Python: `tune_routes measure` (probes + median of warm runs per route, each result verified against the first route, 0 mismatches > 1e-3 on 1765 rows), `tune_routes fit` (per route: forward term selection from its
  library, non-negative least squares on relative error, leave-one-group(rank)-out CV, term added only if CV improves >= 3%; installs the model when not worse), `tune_routes report` (what `choose` would pick per case vs the best
  measured route: regrets, ms lost, predicted vs measured), `tune_routes compare` (ours-best vs any table, including wide-format CSVs written by Python experiments), `tune_routes emit` (models -> routes_defaults.inc, the compiled-in cold-start models),
  `tune_routes conversions`. Models persist with save_models / load_models (LOGDS_MODELS, or `<LOGDS_PROFILE>.models`).
- Measured on the 449 workload cases (table /tmp/tune_table.csv, one process per case on core 0), want = the family's natural format. Chosen total vs always-planner total (regret count, 5% rule):
  batched/dense 925 ms (39) vs 2635 (83); star/dense 74 (14) vs 201 (67); chain3/dense 2035 (9) vs 6525 (70); outer2/coo 719 (0) vs 3740 (45); spgemm/coo 1596 (6) vs 12090 (34).
- Honest limits: predictor CV error is 11-45% (worst: legacy and dense-delivery models, where first-touch/huge-page behaviour is not smooth); the remaining batched regrets are dense-delivery cases where the compact-then-scatter route is
  chosen but plain whole-matrix MKL (the planner) is faster at high live-row fractions; abs-weighted fitting (big cases dominate) was tried and is worse (more regrets on small cases, no gain in total), so relative error stays the default.

## Time equations per route and the (route x output format) pairs (steps 4 and 5, 2026-11-05)

Source: `/tmp/tt_all4.csv` (11,245 measured rows: 5 families, one process per case on core 0; batched also at 2 threads on cores 0+1), fitted by `tune_routes fit` (forward term selection from each route's library, non-negative least squares on RELATIVE error, leave-one-group(rank)-out CV; a term is kept only if CV improves >= 3%). Features come from headers / cached statistics only. `cv` = mean |relative error| out of sample. Units: ms. `inv_thr` = 1/threads, `par` = 1 if threads > 1.

### Step 4: the equations (native output of each route)

| route | what it does | n | cv | t_ms = |
|---|---|---|---|---|
| `batched.mkl.dense` | MKL on the compact CSR, then scatter of the live rows into the dense buffer | 234 | 0.45 | `1.36e-07*cells + 7.252e-07*liveN*inv_thr + 8.436e-08*nnzN*inv_thr` |
| `batched.mkl.rowsparse` | live-row products, one MKL SpMM on the compact CSR, RowSparse out | 234 | 0.38 | `3.368e-07*liveN*inv_thr + 0.001925 + 8.035e-08*nnzN*inv_thr + 0.001453*par` |
| `batched.mkl.stream.coo` | MKL per block, sink appends non-zeros to a COO (sequential) | 117 | 0.32 | `4.982e-06*liveN + 0.00256` |
| `batched.mkl.stream.dense` | MKL per block of live rows, sink scatters into dense (sequential) | 117 | 0.41 | `1.432e-07*cells + 5.55e-07*liveN + 8.234e-08*nnzN` |
| `batched.own.dense` | own kernel straight into a lazily zeroed dense buffer; cells = first-touch of the output | 234 | 0.42 | `1.231e-07*cells + 0.06043*par + 5.339e-07*liveN*inv_thr + 1.214e-07*nnzN*inv_thr` |
| `batched.own.rowsparse` | live-row products, own SIMD kernel, RowSparse out; cost = per-live-row + per-nnz*N work (both divide by threads) + thread start-up | 234 | 0.24 | `8.351e-07*liveN*inv_thr + 0.06066*par + 0.0009441 + 1.005e-07*nnzN*inv_thr` |
| `batched.own.stream.coo` | own kernel in blocks, sink appends non-zeros to a COO (sequential) | 117 | 0.29 | `4.448e-06*liveN + 0.001461 + 1.725e-07*nnzN` |
| `batched.own.stream.dense` | own kernel in cache-resident blocks, sink scatters into dense (sequential) | 117 | 0.35 | `1.024e-06*liveN + 9.859e-08*cells + 1.015e-07*nnzN + 1.617e-07*out_far` |
| `legacy.batched.coo` | general planner, forced to the coo entry (opaque mixture of its strategies) | 117 | 0.35 | `8.281e-06*liveN + 0.005957*H2` |
| `legacy.batched.dense` | general planner, forced to the dense entry (opaque mixture of its strategies) | 117 | 0.33 | `1.556e-07*cells + 6.583e-08*nnzN + 1.067e-06*out_far + 2.053e-07*liveN` |
| `legacy.chain.coo` | general planner, forced to the coo entry (opaque mixture of its strategies) | 141 | 0.45 | `6.083e-07*rowsNZ + 0.01727 + 1.139e-10*dflops` |
| `legacy.chain.dense` | general planner, forced to the dense entry (opaque mixture of its strategies) | 141 | 0.37 | `3.899e-07*out_cells + 9.439e-08*nnzN + 2.098e-06*out_far + 0.00531` |
| `legacy.outer.coo` | general planner, forced to the coo entry (opaque mixture of its strategies) | 45 | 0.39 | `1.498e-05*out_stored + 0.006549` |
| `legacy.outer.dense` | general planner, forced to the dense entry (opaque mixture of its strategies) | 45 | 0.25 | `2.243e-07*out_cells + 1.761e-06*out_far + 0.003255 + 1.607e-07*out_stored` |
| `legacy.spgemm.coo` | general planner, forced to the coo entry (opaque mixture of its strategies) | 33 | 0.46 | `1.304e-05*out_nnz + 0.0001642*rows_ne + 0.006567 + 4.154e-07*out_far` |
| `legacy.spgemm.dense` | general planner, forced to the dense entry (opaque mixture of its strategies) | 33 | 0.44 | `0.0001711*rows_ne + 2.346e-10*dflops + 5.371e-07*flops + 0.006854` |
| `legacy.star.coo` | general planner, forced to the coo entry (opaque mixture of its strategies) | 74 | 0.46 | `0.01498 + 2.778e-06*nnz + 4.414e-06*red` |
| `legacy.star.dense` | general planner, forced to the dense entry (opaque mixture of its strategies) | 74 | 0.45 | `0.01615 + 6.27e-06*red + 2.779e-06*nnz` |
| `outer.emit` | direct Kronecker emit of the non-zeros (COO) | 45 | 0.26 | `0.0005677 + 4.551e-07*out_stored` |
| `rows.chain` | S*D1*D2 chain with a RowSparse intermediate (einsum_rows) | 141 | 0.12 | `6.104e-06*rowsZ + 3.216e-07*nnzN + 0.0009474` |
| `spgemm.twophase` | Gustavson sparse x sparse, symbolic then numeric phase | 33 | 0.21 | `3.069e-06*flops + 5.79e-05*rows_ne + 1.839e-07*out_far + 2.132e-06*out_nnz` |
| `star.bitmap` | star with a bitmap reducer / sieve of shared keys (Highway kernels) | 74 | 0.22 | `1.801e-05*nsh + 1.068e-05*red + 3.838e-09*tcells + 1.208e-07*nnz` |
| `star.keys` | factorised star: reduce each operand per shared key, intersect sorted key lists | 74 | 0.35 | `6.073e-06*red + 1.469e-06*nnz + 0.0008793` |
| `star.mirror` | star over dense mirrors of the operands (mirror built at ingest, not timed) | 74 | 0.38 | `1.432e-05*nsh + 1.403e-07*tcells` |

The planner's own strategies, forced one by one (`plan.<family>.<strategy>.{dense,coo}`: join, dense_full, dense_tiled, mkl_spmm, gemm, pairwise, chain_fused) are registered and fitted too (see the models file); `tune_routes prune` keeps only the ones needed to stay within 5% of the best delivery on every case. Their features include the header features `dflops` (product of all label extents) and `anumel` (sum of operand element counts).

### Step 5: output layout is part of the model (route x delivered format)

Running time depends on the pair (route, delivered format), not on the route alone: the earlier separable model "native time + conversion" is wrong where the kernel can write the requested layout directly (no intermediate, no extra pass, different page behaviour). Each pair was measured end to end (run + conversion, `tune_routes measure --wants dense,coo`) and fitted as its own delivery model; it replaces the separable estimate only when its cross-validated error beats it by >= 3% (all pairs below were installed). Error = mean |relative error|:

| route | delivered | n | delivery model cv | native+conversion error | delivery model |
|---|---|---|---|---|---|
| `batched.mkl.dense` | coo | 234 | 0.23 | 0.56 | `1.087e-06*cells + 1.482e-06*out_stored + 1.245e-06*out_far + 8.226e-08*nnzN*inv_thr` |
| `batched.mkl.rowsparse` | coo | 234 | 0.29 | 0.33 | `4.098e-06*out_stored + 0.002515` |
| `batched.mkl.rowsparse` | dense | 234 | 0.42 | 2.75 | `1.323e-07*cells + 6.653e-07*out_stored + 7.65e-08*nnzN*inv_thr` |
| `batched.own.dense` | coo | 234 | 0.24 | 0.51 | `1.097e-06*cells + 1.914e-06*out_stored + 0.04945*par + 1.122e-06*out_far` |
| `batched.own.rowsparse` | coo | 234 | 0.27 | 0.31 | `4.691e-06*out_stored + 0.05377*par + 0.0008769` |
| `batched.own.rowsparse` | dense | 234 | 0.38 | 1.96 | `1.059e-06*out_stored + 1.107e-07*cells + 0.05734*par + 9.508e-08*nnzN*inv_thr` |
| `legacy.batched.coo` | dense | 117 | 0.26 | 0.35 | `1.489e-05*liveN + 2.521e-07*cells + 1.078e-06*out_far + 0.00913*H2` |
| `legacy.batched.dense` | coo | 117 | 0.22 | 0.61 | `1.116e-06*cells + 1.115e-06*liveN + 2.269e-06*out_far` |
| `legacy.chain.coo` | dense | 141 | 0.37 | 0.39 | `0.0002612*out_rows + 2.926e-07*out_cells + 0.02092 + 1.823e-10*dflops` |
| `legacy.chain.dense` | coo | 141 | 0.24 | 0.45 | `1.905e-06*out_cells + 8.529e-08*nnzN + 1.194e-06*out_stored + 2.994e-06*out_far` |
| `legacy.outer.coo` | dense | 45 | 0.20 | 0.67 | `4.758e-05*anumel + 1.931e-06*out_far + 1.366e-05*out_stored + 9.556e-08*out_cells` |
| `legacy.outer.dense` | coo | 45 | 0.20 | 0.42 | `1.072e-06*out_cells + 2.561e-06*out_far + 3.354e-05*anumel + 9.028e-07*out_stored` |
| `legacy.spgemm.coo` | dense | 33 | 0.34 | 0.45 | `2.5e-05*out_nnz + 0.0001636*rows_ne + 2.369e-10*dflops + 0.00993` |
| `legacy.spgemm.dense` | coo | 33 | 0.35 | 0.54 | `1.168e-06*out_cells + 1.184e-05*out_nnz + 3.68e-10*dflops + 0.01662` |
| `legacy.star.coo` | dense | 74 | 0.42 | 0.50 | `1.564e-05*red + 0.01937 + 2.599e-06*nnz` |
| `legacy.star.dense` | coo | 74 | 0.40 | 0.47 | `0.02427 + 1.562e-05*red + 2.475e-06*nnz` |
| `outer.emit` | dense | 45 | 0.17 | 1.47 | `1.185e-07*out_cells + 1.827e-06*out_far + 3.971e-06*out_stored` |
| `rows.chain` | coo | 141 | 0.20 | 0.19 | `0.0001543*out_rows + 3.215e-07*nnzN` |
| `rows.chain` | dense | 141 | 0.23 | 1.37 | `6.65e-06*rowsZ + 8.637e-08*out_cells + 3.091e-07*nnzN + 1.46e-07*out_far` |
| `spgemm.twophase` | dense | 33 | 0.16 | 0.73 | `7.317e-06*out_nnz + 1.129e-07*out_cells + 2.868e-06*flops + 2.251e-06*out_far` |
| `star.bitmap` | coo | 74 | 0.23 | 0.20 | `1.743e-05*nsh + 1.217e-05*red + 3.328e-09*tcells` |
| `star.keys` | coo | 74 | 0.34 | 0.30 | `5.629e-06*red + 1.431e-06*nnz + 0.0009889` |
| `star.mirror` | coo | 74 | 0.35 | 0.36 | `1.177e-05*nsh + 1.209e-07*tcells` |

### Step 6 (so far): what auto now does, and what it cost

- **Delivery models** (above) replace "native + conversion" per (route, delivered format) pair. Separable baseline error reached 4.1x; delivery fits 0.17-0.45.
- **Range guard.** Each model stores the training range of its features (`range.slack`=4). Outside it the candidate is `reliable=false`, ranks behind trusted ones and is explored on call `routes.explore_unreliable`+1/+2 (instead of 8).
- **Plan memory / assimilation.** Unseen equation strings are reduced to a plan signature (`ab,bc->ac|SD`), matched to the nearest measured plans (`mem.near`=0.6, k=3, scaled by work^`mem.beta`); when none is near, the family's min/mean/max time ratio to the planner (envelope) decides: a route that never lost is trusted, otherwise it stays unreliable and is explored early. `tune_routes add-eq` measures a new equation from C++ alone.
- **Threads.** `Route::parallel`, `Request.threads`, candidates `route@T`; features `thr`, `inv_thr`, `par`. Parallel batched routes carry only `*inv_thr` terms plus a start-up term (`0.05-0.06 ms*par`), so tiny cases stay at 1 thread. A persistent pool is not built: per-call thread spawn is the remaining reason T=2 loses on small cases.
- **Planner strategies as routes** (`plan.<family>.<strategy>.{dense,coo}`) + `tune_routes prune` (greedy set cover) + `rank.risk` (score x (1+risk*cv)) against the winner's curse with many noisy models.
- **Streams.** `batched.{own,mkl}.stream.{dense,coo}` (sink-based, cache-resident blocks) are registered and fitted. Measured sequentially they give no clear speed-up and the COO exit is slower (equations above); their motivation is parallelism without splicing, which is a later step. Peak memory of the stream variants was not measured.
- **Bugs found on the way** (all fixed): header gate skipped outer products (gate_work); `routes.min_work` read before defaults were loaded (ensure_builtin_routes first); 0.65 ms per-call overhead from copying plan memory in assimilation (now ~0.01 ms); duplicate plan.* names across families; extra library features dropping rows from the delivery fit; polluted MKL-init row (slow routes now run twice, min taken).
- **End to end (single core, auto vs Python logds, ms totals):** batched 839 vs 1360; star 126 vs 92; outer2 463 vs 493; chain3 1646 vs 2623 (before this work: 2215, 131, 768, 5628).
- **Decision report (in-sample, rank.risk=1, regrets = >5% over best; chosen ms / best ms):** batched any 24/117 (152/152) with 2 threads, 69/117 (268/152) with 1; star 13/74 (59/46); outer2 0/45; chain3 41/141 (992/662); spgemm 11/34 (1351/685).

### Honest limits

- Model CV is 0.2-0.45 and measurement jitter is about +-25%; regrets cannot go to zero with such predictors. Star at density >= 0.1 and large chain3 still lose to the best own route; star total (126 ms) is still above Python (92 ms).
- The holdout evaluation currently gives identical numbers to in-sample, so it is NOT evidence of generalisation; do not cite it.
- Tables 2/3 were measured while builds ran on core 1. A re-check gave a clean/old ratio median 0.96 (p10-p90 0.68-1.17), with no systematic bias, but timing and building were not strictly separated.
- Feedback and plan cache are not persisted across processes; no MKL SpGEMM baseline; no batched-GEMM route for d >= 0.1; no joint refit across families.
- The reports above are in-sample (models fitted on the same table); the end-to-end sweeps are the independent check.

## Sparse-tensor experiments: C++ (legacy / auto engine) against PyTorch (2026-11-05)

Workloads as `src/examples/bench_engine.cpp` (spmm, chain3, star, batched; 36 points x fwd / fwd+bwd), one thread, core 0, 3 repetitions of each side (medians; spread in the CSV).
PyTorch side: `python/logds/AGREE/experiments/benchmarks/bench_sparse_pytorch.py` (dense `torch.einsum`, hand rewrites, `torch.sparse` mm/bmm/sum, with the conversion of the dense input INSIDE the timing for the `_conv`
variants, because the tape receives X dense). Join: `python/logds/AGREE/experiments/benchmarks/compare_sparse.py`. "Best Python" counts the variants that start from a dense X; `--all-variants` adds those fed a
pre-converted sparse tensor (unfair to a tape that receives X dense, but the right comparison once COO inputs can be handed to the tape).

| | python best | legacy | auto |
|---|---|---|---|
| fwd+bwd, sum of 36 points (ms) | 282.6 | 313.3 | 297.4 |
| spmm fwd+bwd (9 points, ms) | 130.8 | 146.8 | 89.4 |
| chain3 fwd+bwd | 140.9 | 144.6 | 178.1 |
| star fwd+bwd | 3.1 | 13.6 | 21.6 |
| batched fwd+bwd | 7.9 | 8.2 | 8.4 |

C++ best-of-engines is faster than the best dense-input PyTorch variant at 23 of 36 points (fwd and fwd+bwd); against variants fed a pre-converted sparse tensor only at 9-10 of 36.
So the claim "faster at all points" holds for the dense MLP sweep (cpp_vs_python.csv; 34/36 on a re-run, the two exceptions within noise) and NOT for sparse einsum workloads:
star is 3-9x slower than a hand-factored torch `sum*sum*sum`, chain3 auto is slower than legacy, spmm at low density only wins if the conversion is counted in PyTorch too.
Changes made this round: pre-decision memo (`memo_revalidate`), planner as a ranked candidate in the `ndvec` family, `rule.planner_density` (sparse x dense, d >= 0.05: the planner stays ahead of unmeasured fitted routes),
gate knows the planner's spmm cost (`spmm_over_gemm`, `convert_ns_per_elem`). Not yet done: an automatic post-refit regret gate in `tune_routes` (today: `add-eq` on the cited shapes + `report`).

**Correction (same day).** The PyTorch star rewrite used in the table above (`X.sum((1,2))*P2.sum((1,2))*P3.sum((1,2))`) computes a DIFFERENT function from `sbx,sby,sbz->s`
(b is shared, so the result is `sum_b (sum_x X)(sum_y P2)(sum_z P3)`; the wrong form summed b per operand, max error 46 on values of order 15). Its timings were therefore not comparable.
`bench_sparse_pytorch.py` now has the right form and refuses to time any variant whose output differs from `torch.einsum` (rtol 1e-3). Corrected result (dense-input PyTorch variants, same C++ runs):
fwd+bwd C++ best-of-engines faster at 17 of 36 points (was reported 23), sums: python 267.6, legacy 313.3, auto 297.4 ms. Star fwd+bwd: C++ wins at n=64 (0.5-0.7x), loses 1.1-2.3x at n=512 and 2.2-3.0x at n=4096
(previously reported as 3-9x). The earlier "23 of 36" must not be quoted.

## Three experiments (2026-11-06; core 0, 1 thread, 3 reps, medians; C++ std backend; Python torch 2.15 CPU, 1 thread)
Raw: data/results_3exp/all.csv, per-point table: data/results_3exp/summary.txt. "cold" = fresh process, compiled-in models + tree, no feedback, no exploration.
1. **jit (34 rows = 17 ids x {fwd,fwd_bwd}; one sweep point is shared by two sweeps)**: C++ Legacy beats best Python (eager/script) on 34/34; summed 345 ms vs 511 ms. Errors <=3e-6 (Python <=9e-7).
2. **jit_memory (same points + prototype memory/gate, P [K,H] 2% dense, K up to 16384)**: C++ cold 1874 ms vs Legacy 1999 ms vs best Python 2180 ms (fair) / 1917 ms (with pre-built sparse P). Cold beats Python on only 12/34 rows: it wins clearly at large batch (B>=512: 0.2-0.5x) and small H, and LOSES at small batch / large K (B=8: 6.5x, B=32: 3.3x, H=512: 2.1-2.5x). Cold ~ Legacy in most rows: the gate picks Dense for the memory einsums. The loss is NOT a routing error: C++ DENSE `bh,kh->bk` / `bk,kh->bh` is itself ~4x slower than torch's dense path at small B (e.g. B=64,H=32,K=16384: 12.9 ms vs 2.8 ms). Not yet diagnosed (likely transposed-operand GEMM layout in the dense planner); sparse P routes are not taken because the gate/cost model is trained on other shapes. Pattern-restricted sparse backward for P (dense gradient now) is also still pending. Errors <=3.5e-6.
3. **einsum suite (72 rows) vs hand-written Python only**: cold beats best fair Python (dense variants and non-pre-built sparse) on 59/72, Legacy on 47/72; sums 278 / 347 / 373 ms. Against Python with a PRE-BUILT sparse operand (not available to the C++ tape, which receives dense data) cold wins 30/72. Weak spots: batched fwd_bwd (cold 1.0-1.6x slower than dense bmm), star fwd_bwd at n=4096 (1.3-1.7x slower), chain3 n=8192 d=0.001 fwd_bwd (1.29x). Errors <=6e-7 both sides.

### Correction and final tables of the three experiments (2026-11-06)
The first tables (above) mixed sessions: the same Legacy engine measured 10-17% slower in the first session than a few hours later (L4_H128_B2048: 12.0/35.8 ms vs 10.0/33.3 ms), which made later "auto" columns look better. Final data: ALL C++ engines of a backend come from ONE interleaved run (per case and repetition: legacy, auto-cold, auto (warm, feedback+exploration), auto+bound (sparse inputs bound as COO)): std = raw_std_all_engines_interleaved.csv, numcpp = raw_numcpp.csv (2-D cases only: star and batched are 3-D and are skipped). Python rows stay from session 1 (raw_session1_*.csv): Python vs C++ ratios carry the same +-10-15% drift; gaps larger than that are real. The first run's apparent "warm auto is 1.6x slower than Legacy on jit_memory" was this drift: interleaved, auto/legacy = 0.98-1.01.
Binary: commit 941ed3d + dense row-sum sharing (per-step OperandCache::rs; star forward and both gradient einsums read each big operand once) + numcpp placeholder fix. Tables: summary.md; tensors: tensors.csv.
Status (std, geometric mean vs Python variants that must convert dense data; "pre" = torch sparse tensors built outside the timing):
- star: SOLVED. fwd 2.9x, fwd_bwd 2.55x faster than Python (was 0.7x before the row-sum sharing; the star backward re-read the big operands 7 passes instead of 3).
- spmm: fwd 2.3x, fwd_bwd 2.3x vs fair; vs pre-built sparse Python 0.42-0.52x; with the COO input bound C++ is 2.2x faster than pre-built for fwd, 0.59x for fwd_bwd (backward is dense-gradient, pattern-restricted backward still pending).
- chain3: fwd 2.5x, fwd_bwd 1.2x vs fair (n8192 d0.001 fwd_bwd slower than Python); vs pre-built sparse Python 0.36-0.62x. NOT solved: binding the COO input does not help chain3 (bound = auto).
- batched: fwd 1.28x, fwd_bwd 0.89x vs fair (5 of 9 points >10% slower). NOT solved; vs pre-built 0.6x.
- jit (exp 1): C++ 2.8x / 5.1x / 3.7x faster than Python (batch/depth/width sweeps), numcpp even faster (2.8-5.2x).
- jit_memory (exp 2): C++ is SLOWER than Python at depth/small batch (0.43x depth sweep, 0.71x batch sweep), faster only at B>=512. Warm auto = Legacy: the dense memory einsums (bh,kh->bk / bk,kh->bh with K up to 16384) are ~4x slower than torch's dense path and the gate does not route them to the sparse routes. OPEN.

### Correction of the ablation above (same day): the "total ms" columns were dominated by my failure penalty
A pick that FAILS (the route timed out or ran out of memory in the table) has no measured time; the script charged it 10x the slowest route that ran + 1 ms. Those penalties, not measurements, were 92-99% of the regret of L2 and L3 reported above
(e.g. the "6979 ms" pick `legacy.outer.dense` on `outer2_r7_n4_d0.1` is a timed-out route: 10 x 698 + 1; the `plan.ndvec.join.coo` pick on `batched_r4_n56_d0.0001:bwd1` is a timed-out route as well). The table now reports failing picks and the picks that ran
separately (`data/route_tree/ablation_summary.md`, last column). On the 5696 queries where no level picked a failing route (3 splits; picked ms / oracle 238 ms):
| level | regret ms | regret % |
|---|---|---|
| constant route | 573 | +241% |
| L0 fitted cost models | 2246 | +945% |
| L1 CART dense/sparse + cost models (old / all columns) | 763 / 747 | +321% / +314% |
| L2 CART over routes (old / +q.* / all columns) | 212 / 314 / 306 | +89% / +132% / +129% |
| L3 expert stack | 90 | +38% |
| L3b power-law baseline + forest residual | 77 | +32% |
| L3 risk-aware (+1 sd) | 39 | +16% |
So, on real measurements, the order is L3 < L2 < L1 < L0 < constant, and "L1 has the best total ms" was an artifact. What remains for L3: 3 failing picks out of 5826 queries (two of the same case), all timed-out routes
(`plan.ndvec.join.coo` on a batched bwd query, `legacy.outer.dense` at 2.7e8 cells); L0 and L1 have none, L2 has 3-7. A failing pick costs at least the case timeout (8-30 s here), which is more than the whole regret of any level, so the ok head
(and a hard rule for the largest outputs) is where the remaining work is, not the time models. The decision-time table given in the conversation used the penalized totals and is superseded by this one.

### Size tier: decide only above a threshold (`routes.min_dflops`, in config/machine.conf) (2026-11-09)
Below a size the best route runs in microseconds (5-36 us in the dense-flops bins below 1e7) and the decision itself costs 0.06-0.1 ms, so deciding is a loss; above it the learned decision pays. Implemented: `routes.min_dflops` (dense flops of
the query, a header feature, free): below it `run_routed` returns false and the default path runs, no decision; a forced route is never skipped. It is a machine property, so it lives in `config/machine.conf` next to llc_cells / hp4_us / hp2_us
(read by `machine::Machine`, never taken from a models file, `machine::store` rewrites one line in place) and is fitted by `tune_routes tier <cases> <table> [--tree f --models m --overhead-ms x --write 1]`: per case the default path (best planner row, dense
delivery) against the picked route + the decision cost, threshold = the size from which deciding gains most. Shipped value 1e7.
- Held-out evidence (3 base-case splits; Python prototypes of the levels, no decision cost): below 1e7 flops the regret of any level is <= 0.17 ms/query (default path: 0.005-0.05); above it L3 risk-aware 0.02-0.025, L2 0.03-0.49, default 0.35-1.03 ms/query.
  Choosing thresholds on two splits and testing on the third picked T1 = 1e7 three times out of three.
- `tune_routes tier` with the C++ tree trained on the other cases and the measured `choose` cost (0.062 ms): 2.5e5 on all three splits; with the end-to-end per-query overhead (0.078 ms median) 2.5e5, with 0.15 ms 5e6. The threshold is flat between 2.5e5 and 1e7 within noise.
- End-to-end, cold `einsum_auto_dense`, core 0, 355 cases without the huge-output family: registry always 30.0 ms (median 0.081 ms/query), tier 2.5e5 17.1 ms (0.015), tier 1e7 12.8 ms (0.014); best route 3.3 ms. Within 5% (+0.02 ms) of the best route: 118 -> 301 of 416.
  The 61 huge-output cases (2.8 s in total, fresh 1e8-cell allocation) differ by +-4% between runs, with no systematic direction. 1e7 shipped because it was the best of the three measured end to end and agrees with the held-out split choice; `tier --write 1` re-fits it for another machine.
- NOT in C++: the L3 expert stack (and its risk-aware variant) is a Python prototype; its decision time in the policy tables was assumed (0.05-1 ms). The shipped decision above the tier is the C++ route tree (L2, measured 0.06-0.10 ms).

### Against Python, measured fresh on the same files (2026-11-09; core 0, 1 thread, same session)
Python: `python/logds/AGREE/experiments/exp1bc/scale_python2.py` (PyTorch 2.15 CPU, SciPy, warm medians, results checked against the reference; variants with err > 5e-3 relative are dropped: torch_csr is wrong in 24 cases); C++: `tune_routes autotime` = cold `einsum_auto_dense` with the
route tree trained WITHOUT the case (3 base-case splits, seeds 7/8/9) and the size tier 1e7 from config/machine.conf, i.e. the SHIPPED decision (the C++ route tree), not the L3 stack. Raw: data/route_tree/python_thin.csv, auto_final_{7,8,9}.csv.
"fair" = the best Python variant charged with the conversion of its inputs; "pre-built" = sparse tensors built outside the timing. Dense result on both sides.
| set | n | C++ ms | Python fair ms | C++ faster in | geomean speedup (fair) | vs pre-built (sum / geomean) |
|---|---|---|---|---|---|---|
| all but outer2 | 287 | 24.75 | 23.54 | 76% | x1.84 | x0.72 / x0.94 |
| batched | 81 | 16.57 | 9.35 | 90% | x3.67 | x0.34 / x0.91 |
| chain3 | 65 | 3.66 | 3.75 | 82% | x1.48 | x0.46 / x0.42 |
| star | 79 | 2.33 | 2.77 | 51% | x0.94 | x1.19 / x0.94 |
| triangle | 62 | 2.19 | 7.66 | 85% | x2.23 | x3.50 / x2.23 |
| outer2 (dense output both sides, torch_dense) | 37 | 1108.6 | 961.9 | 30% | x0.73 | - |
- The all-but-outer2 sum is a tie because of ONE mis-pick: `batched_r2_n3162_d0.0001`, the tree picks plan.ndvec.chain_fused.dense (8.2 ms, best route 0.008 ms); without it 16.5 ms vs Python 23.4 ms (x1.41 faster; vs pre-built x1.07). The best routes alone would
  total 2.87 ms: the gap between the shipped decision and the oracle (24.75 vs 2.87) is bigger than the gap to Python.
- Against pre-built sparse tensors Python is faster on chain3 and batched sums; against Python that must convert dense data (fair) C++ is faster in most cases.
- outer2 with a dense 1e7-1e8-cell result: C++ is slower (x0.73 geomean): the fresh zero-filled output costs more than torch_dense's.
- The L3 risk-aware stack is not in C++: nothing here measures it. Its predicted benefit is on the tree's mis-picks (ablation: regret +16% vs +89-132% for the CART on queries where nobody failed) and its decision time is unmeasured.

## Expert stack (L3) in C++ — parity with Python

`python/logds/AGREE/models/expert_stack/trees/cart/expert_stack.py` trains the portable experts (one time forest + one ok forest per algorithm and fwd/bwd, score `expm1(mean + λ·sd)`, p(ok) < 0.5 excluded) and exports them; `src/backends/experts.cpp` evaluates them without any library (`LOGDS_EXPERTS=<file>` or `routes::load_experts`). Checked with `tune_routes experts-dump` against the Python dump on split seed 7 (182 held-out cases): 15,808 shared (sample, candidate) pairs, max |Δ log-mean| 5e-5 (float rounding), |Δ sd| 5e-6, |Δ p(ok)| 5e-7; the argmin pick is identical on all 542 samples. Held-out quality (seed 7): mean ratio ×1.109, 2 failing picks. `data/route_tree/experts.txt` is trained on all cases (its own evaluation means nothing). Opt-in for now. The two MKL batched tests decline in a build without MKL; the full suite (144) passes in the MKL build.

## Expert stack: pooled periodic-embedding residual MLP vs forests (held-out base cases, seeds 7/8/9)

`python/logds/AGREE/train_models/others/fit_mlp_stack.py (model: models/others/mlp_net.py)`: one pooled network (periodic sin/cos embedding, expert embedding, 2 residual blocks, time head + ok head), 5-seed ensemble gives the sd, same score and same evaluation as the forest experts.

| split | forests: mean ratio / within5 / failing / ran ms | MLP: mean ratio / within5 / failing / ran ms |
|---|---|---|
| 7 | x1.109 / 92.4% / 2 / 734 of 632 | x1.085 / 95.6% / 2 / 664 of 632 |
| 8 | x1.129 / 90.9% / 1 / 436 of 358 | x1.078 / 95.9% / 2 / 213 of 203 |
| 9 | x1.114 / 92.3% / 0 / 172 of 108 | x1.061 / 96.0% / 0 / 164 of 108 |

Accuracy is better; the cost is the decision time, which has NOT been measured in C++ (about 1.9e5 multiply-adds per candidate and member, against ~75 us total for the forests). Failing picks are not reduced.

## Tiny student (x -> scores over all 114 routes, ListNet on measured times), held-out base cases

`python/logds/AGREE/train_models/student/fit_student_stack.py (model: models/student/student_net.py)`: 2 hidden layers of 32 (~5.7k multiply-adds, one pass for all candidates), softmax-over-routes target built from the measured log-times (tau 0.3), no ok head; the forest experts can verify the top-K.

| split | forests (all cands) ratio / within5 | student top-1 | student top-3 + forest check | top-5 + forest check |
|---|---|---|---|---|
| 7 | x1.109 / 92.4% | x1.091 / 95.8% | x1.092 / 95.2% | x1.108 / 93.7% |
| 8 | x1.129 / 90.9% | x1.062 / 96.1% | x1.083 / 95.0% | x1.096 / 93.6% |
| 9 | x1.114 / 92.3% | x1.062 / 96.8% | x1.082 / 94.4% | x1.091 / 93.8% |

Failing picks are unchanged (2/1/0). Verification by the forest lowers quality here because the verifier is the weaker ranker; its value would be the ok check only. Not ported to C++, decision time not measured.

### Student in C++ (routes.student, experts.topk; LOGDS_STUDENT=<file>)

`experts.hpp::Student` ranks every route in one pass (~5.7k multiply-adds); the forest ok-models verify the top `experts.topk` (3) and the first that passes wins; none passing, or any measured candidate present, falls back to the full forest search. Parity on split 7: 526 of 542 samples pick the same route as python/logds/AGREE/train_models/student/fit_student_stack.py (model: models/student/student_net.py); the 16 others are picks of routes that the benchmark table never measured (Python only sees measured candidates). Decision time (autotime, split 7, core 0, mean `choose`): tree 79 us, forest experts 147 us, student cascade 85 us; total auto time 796 / 755 / 750 ms. The student itself costs ~1 us; the remaining ~70 us is shared infrastructure (probes, candidate construction, cost models, ~12 us case features), not the model. `data/route_tree/student.txt` is trained on all cases.

### Where the ~80 us of a decision goes (LOGDS_STAGE_TIMES=1, split 7, core 0, student path)

header+gate ~7 us; candidate construction ~50-55 us (route probes ~18, cost-model delivery ~6, feedback/range ~3, ~25 us of allocation/string/map churn: Candidate copies, route keys, probe_key maps); student + forest ok-checks ~35 us (the student's matrix products ~5.7k multiply-adds are a small part; the rest is mapping the case-feature map onto the input vectors and the 3 ok-forests); rest ~7 us. No LibTorch/ATen is involved in the decision; replacing the student's loops by Eigen would not change this picture. Cheap fixes made: getenv per decision (~10% of instructions) cached; feature ids and cached llc/hp4/hp2 params in the candidate loop; student layers with 8 independent partial sums. Mean `choose` 85 -> ~81 us, total auto 750 -> 686 ms (noisy, ~+-10% run to run).

### Numeric route keys (experts, student)

Experts are keyed by `(expert-family id << 1) | bwd` (53 bits), the student's routes by `route id | threads << 52` (62 bits); both live in flat vectors sorted once at load and read by binary search, the family id is computed once at route registration (`Route::xfam`), the case-feature to input mapping is a merge join over name-sorted features instead of one map lookup per feature, `Candidate` carries its `Route*`. Picks are identical to the string version on all 542 held-out samples of split 7; all 146 tests pass. Mean `choose` 81 -> 74 us, student+experts stage 34 -> 30 us. Still string-based in the candidate loop: `Candidate::route` (built per candidate), the feedback lookup, `base_route()` round trips in the prior/memory/risk code, the `probed` map keyed by probe_key.

### Fast decision path, numeric feedback keys, load-error enum, decision-model singleton

* `routes.fast` (default 1): with the student and experts loaded, no feedback for the query, no pattern and no forced route, `choose` ranks straight from the gate mask with the student, probes and builds candidates only for the top `experts.topk` routes, and the ok-forests verify them. Anything else (no student, feedback, pattern, nobody passes the ok check) runs the complete path, which is unchanged (`--param routes.fast=0` forces it). Split 7, 542 held-out samples: the picks are identical to the complete path (and to the string-keyed version); mean `choose` 72 -> 38 us; total auto time 704 vs 728 ms in two timed runs (within the +-3% run-to-run noise: the kernels dominate it), mean ratio to the best 6.6 -> 5.9.
* A repeated query gets feedback (measured times) after its first run and then takes the complete path: the fast path helps the first decision of every query signature, not the repeats. A per-query decision cache would cover those; not done.
* Feedback is keyed by `(algorithm id, threads)` as one number (a variant suffix such as `@perm` keeps a hash of the whole name); `has_feedback(query)` is a set lookup.
* Loaders return `experts::LoadError` (enum) instead of a message; `to_string` is for logs.
* `experts::DecisionModel` is the single owner (unique_ptr) of the experts and the student, set up once at initialisation (`init`, or the LOGDS_EXPERTS / LOGDS_STUDENT environment at registry start) and read through plain pointers; replacing a model is allowed only while no auto node runs, and destroys the old one.
* (superseded below) `Candidate::route` was a string.

### Route identity is a number everywhere in the decision path (RouteKey)

`Candidate::route`, `RouteInfo::route`, `PlanInfo::route`, the feedback store, `MemEntry::ms`, the prior and the tree-class lookup are `RouteKey`s (algorithm id | threads << 52 | permuted-view bit 62); `Candidate::basis` is the enum `Basis`. Names are parsed once at the edges (`parse_route`: `Request::force`, tables, model files) and printed only for dumps (`route_name`). Standing rule recorded in `CLAUDE.md`. Same picks as before on all 542 held-out samples (complete and fast path); mean `choose`: complete path 72 -> 58 us, fast path 38 -> 37 us (split 7, core 0); 148 tests pass.

### C++ vs Python with every Python conversion charged (thin dataset, 507 cases, forward; corrects the previous version of this section)

**Corrections.** (1) The old "best route" included `stream.auto`, a streamed delivery that `auto` can never select; it is excluded now. (2) The chain3 "wrong picks, `rows.chain` where the best is 5-10x faster" was wrong: the pick was the best route; the loss was the size tier / decision cost (below). (3) The old Python figures were one-shot, "pre-built" (dense / CSR operands free) and, for triangle, star and outer2, without any conversion.

**Method (`python/logds/AGREE/experiments/exp1bc/scale_python3.py`, `python/logds/AGREE/experiments/exp1bc/reports/cmp_python_cpp.py`).** Every Python route starts from the same sparse COO keys/values the C++ call receives; conversion (COO -> dense by zeros+scatter, scipy CSR, torch CSR/COO) is inside the time; conversions and kernels are medians of 3-300 repetitions; 1 thread, core 0. `torch.einsum(eq, dense operands)` is timed too. Two comparisons: BEST = best measured C++ route (delivered format, no `stream.*`) vs the best Python implementation incl. conversion; AUTO = the whole `einsum_auto_dense` call (decision + kernel + delivery, held-out picks of splits 7/8/9) vs `torch.einsum` on the densified operands, i.e. what a Python user writes. "Slower" = more than 2 us AND 5 %. Data: `data/route_tree/cpp_vs_python_end_to_end.csv`.

| family | BEST: C++ slower than best Python, conversion charged (pre-built, old view) | AUTO slower than torch.einsum + densification | AUTO slower than einsum kernel alone (free dense) | sum AUTO vs sum torch.einsum+dens |
|---|---|---|---|---|
| triangle | 0/87 (2) | 2/62 | 2/62 | 1.7 ms vs 86.4 ms |
| chain3 | 3/81 (17) | 0/65 | 2/65 | 2.6 ms vs 7.7 ms |
| batched | 0/103 (0) | 0/81 | 0/81 | 7.1 ms vs 35.8 ms |
| star | 0/95 (1) | 11/79 | 19/79 | 1.9 ms vs 8.9 ms |
| outer2 (dense) | 11/61 | 8/35 | 10/35 | 965 ms vs 893 ms |
| outer2 (sparse delivery: native vs kron/COO) | 4/72 | | | 21.7 ms vs 23.4 ms |

Densification is 63 % of the best Python time for chain3 (median 5.8 us); charging it removes 14 of the 17 chain3 cases that looked slower.

**What remains.** (a) Star, tiny queries: the best route takes 2-14 us, the decision 25-48 us (median `choose` 28 us), `torch.einsum` 30-40 us: the decision costs more than the whole kernel. Chain3 (median auto - best route 7.6 us vs choose 36 us) and triangle show the same shape. The decision should be skipped when its cost exceeds the gain it can buy; the dense-flops tier is only a proxy for this (chain3: 17 of the earlier slower cases ran the default path through the tier, which is slower than `rows.chain`). (b) Outer2 dense delivery: 100-190 ms output buffers; `auto` pays fresh-allocation first touch that the table (reused buffer) does not; future work.


### 1b/1c: best C++ vs best Python, and the ForeSum ablation vs torch.einsum (ForeSum = the predictive-based Einstein-sum query optimizer, formerly "auto"; API symbols keep their names)

Scripts: `python/logds/AGREE/experiments/exp1bc/reports/analyze_1bc.py` (tables, instance rows, dimension ranking), `scripts/run_ablation_cpp.sh` (C++ side: baseline / cost model / L3 / student alone, each with and without the size tier, one core, held-out cases of splits 7/8/9 with models trained on the train split only), `python/logds/AGREE/experiments/exp1bc/scale_python3.py` (Python, conversions charged), `python/logds/AGREE/experiments/exp1a/reports/analyze_1a.py` (pipeline without the einsum node), `python/logds/AGREE/experiments/commons/bench_common.py`. Outputs in `data/route_tree/1bc/` (`1b_instances.csv`, `1c_instances.csv`, `dims.csv`, `1bc_summary.md`). Times in ms, one row per instance.

Held-out, 302 common cases (decision + kernel + delivery vs torch.einsum on densified operands), geomean speed-up vs torch.einsum / faster in %: baseline (default planner, no decision) 3.59x / 90 %; cost model 3.39x / 89 %; **ForeSum (L3) 3.31x / 89 %**; student alone 3.58x / 91 % (on 302 cases; 20 held-out cases were not timed in this first version: the table could not score the student's single top-1 route and `autotime` skipped the case - NOT a failed run, see the corrected section below); best of baseline/cost/L3 3.99x / 91 %. **With the size tier on, ForeSum does NOT beat our own baseline** (batched: 7.1 ms vs 3.5 ms summed; chain3 2.4 vs 2.9 ms; star 2.2 vs 2.3 ms). Regret vs the best C++ route (geomean time/best): baseline 4.17, cost 4.41, ForeSum 4.52, best-of-three 3.76, torch.einsum 14.98. With the tier off (decision quality alone) ForeSum is far better than the cost model (geomean time/best 8.3 vs 16.4; chain3 17 vs 119) but both lose to the baseline, because the decision costs 20-40 us on queries that take 2-10 us. The gap between ForeSum and the oracle is therefore decision overhead + a few mis-picks (batched), not the ranking model. Run-to-run variation of the 100-200 ms outer2 cases is a few percent (ForeSum 696.8 ms in an earlier run of split 7, 763 ms here).


### 1c v2: decision-cost work, the equivalence gate, and the choice of ForeSum (2026-11-10; supersedes the numbers above)

**What changed.** (1) `case_features_fast` (case_features.hpp/.cpp): the 35 route-independent features as a fixed array of numeric slots filled from `Equation::lab/in_mask/out_mask` (no string, no map, no allocation, numeric live-row cache key); the map form `case_features()` stays the complete reference (`routes.features=0`), `tune_routes features-check` compares both on every case: 438 cases, 14 892 values, 0 differences. Feature time 10.3 -> 1.6 us (star), whole decision 29.9 -> 16.5-19.4 us. (2) The fast path keeps its buffers (thread-local, fixed whitelist, top-K insertion with registration-order ties); picks of fast path, complete path and map-feature path are identical on all 178 held-out cases of split 7. (3) `autotime` writes the MAD of its repetitions (`auto_mad_ms`, 15 repetitions), times every case (a case whose first-ranked route has no measured row in the table is timed too and flagged: this was the cause of the "20 cases without result" of the first version; they were NOT exceptions), `--force <route>` forces a route for the whole call; `scale_python3.py` writes the MAD of every conversion and kernel.
**Equivalence gate** (`bench_common.verdict`): consistency = |median_A - median_B| / pooled(1.4826 MAD) >= 2 AND practical significance = |median_A - median_B| > AT + RT x min(median) (AT 2 us, RT 5 %): winner / comparable (noise or negligible) / inconclusive (large gap, too noisy). "faster %" in the tables counts only winners.
**Why skipping the decision was not the lever.** A threshold rule on nnz, numel or output cells never beat "never decide" on geomean (cross-split); even a per-case oracle skip only moves the geomean from 15.4 to 14.7 us (best route: 4.0 us). What matters is the cost of the decision itself.
**Result (322 held-out cases, times include decision + kernel + delivery; speed-up = geomean torch.einsum+densification / variant; faster % = gate winners):** baseline 4.70x / 93 %; cost model 4.35x / 91 %; L3 (experts + student, top-3 ok check) 4.51x / 93 %; student alone 4.68x / 93 %; **student + ok check on its top-1 (experts.topk=1) 4.70x / 94 %**; best of baseline/cost/L3 5.01x / 94 %. Regret vs the best C++ route (geomean time/best): 3.45 / 3.73 / 3.60 / 3.47 / 3.45 (torch.einsum 16.2). Pairwise verdicts (faster / comparable / inconclusive / slower): student+ok vs L3 17 / 277 / 22 / 6; vs student alone 2 / 300 / 13 / 7; vs baseline 11 / 274 / 14 / 23 (the 23 slower: batched 11, chain3 6, triangle 3, outer2 3; faster: chain3 7, batched 3). With the size tier off (decision quality alone) the student + ok check is the best: geomean time/best 4.98 (89 % faster than torch.einsum) against student alone 5.27, L3 6.35, cost model 15.7.
**Decision.** ForeSum = the student with the ok forest verifying its top-1 (`experts.topk` default 3 -> 1; none passing -> the full forest search): statistically comparable to student alone, but a pick that cannot run is caught. With the tier on it is at parity with our own baseline (default planner) overall; it wins in chain3 and star and loses in batched, where mis-picks (batched.mkl.rowsparse) remain. The remaining gap to the best route is the decision (about 17 us; header+gate 6-7, student 5, candidates 3) on queries that take 2-10 us.

## Profiling the last non-winning cases of 1c (configuration B; A = tag foresum-1c-v2, data in data/route_tree/1c_config_A)
Diagnosis on A (binary unchanged): star = the size tier sends small star queries to the default planner (114-166 us vs 19 us for the chosen route; torch 51); outer2 = the header gate (`routes.min_work`, input work 64) returned before the registry, so the legacy dense planner zero-filled and computed the whole output (100 MB, 55 ms); triangle_r5_n6_d0.2 = `pair_dense` permuted every operand and ran a scalar 6x6 loop (~1.3 ns per multiply-add).
Changes (B, `data/route_tree/1c_config_B/profiling_fixes.patch` + the files in this commit): (1) the gate lets a large DENSE result through (`routes.min_out_cells` 1e5); (2) COO -> dense delivery uses lazily zeroed pages and scatters (like the RowSparse path); (3) `pair_dense`: a common trailing run of labels is walked without transposition (SIMD multiply-add / dot), and `dense_eval` lays out intermediates as [private | shared in the sibling's order] so that run exists; (4) `header_features` / `gate_work` are numeric (they built strings and a std::map per decision). 148 tests pass. Table re-measured (`table_thin_v3.csv`), splits retrained with `scripts/train_splits.sh` (recipe verified on A: identical splits, est_ms, experts, student).
Result, held-out, on the 272 cases scorable in both A and B (the test sets differ because the new table has more cases): ForeSum (student + ok check, tier on) faster-or-comparable vs torch.einsum 96% -> 97%, outer2 faster 79% -> 93%, star 86% -> 89%; chain3 100% -> 98% (two inconclusive); triangle 98%. Remaining non-winners: small star queries (tier; tier off gives star 97% but costs batched/chain3), `outer2_r2_n22_d0.001`, 3 chain3 inconclusive. Not yet done: shape-aware tier.

## 1b/1c redone on the new kernels (configuration C, 2026-11-11; data in `data/route_tree/1c_config_C`)

What changed since configuration B: the new `outer.dense` kernel (write-once, Highway broadcast), destination reuse for forward dense results, lock-free route lookup and cached decision parameters.
* **Table `table_thin_v4`** = `table_thin_v3` + 183 `outer.dense` rows (`outer_dense_rows.csv`, `python/logds/AGREE/data_gen/merge_table_rows.py`). The other routes were not re-measured: a drift sample (14 cases over batched, chain3 (4 of 5), star, triangle (4 of 5)) ran before the measurement job was cut short; the incomplete cases (`chain3_r6_n9_d0.0001`, `triangle_r5_n14_d0.001`) were dropped, and a full re-measurement of all 188 outer2 routes was abandoned after 8 cases in two hours (the slow `plan.ndvec.*` routes time out). Rows of the 81 `skipped_mem` states of `outer.dense` are absent.
* `outer.dense` is the fastest measured route on 146 of 183 outer2 cases (37 of the 41 cases above 5 ms; those cases are 98.7% of the family's best-route time).
* Cost models, experts and student were retrained on the new table for splits 7/8/9 (`train_splits.sh`), then the five variants (± size tier) were timed on the held-out cases (`run_ablation_cpp.sh`, core 0, 15 reps).
* Held-out (396 cases) vs `torch.einsum`, faster-or-comparable: baseline 77%, cost model 81%, **ForeSum L3 99%**, student alone 99%, student + ok check 98%. Sum of times over the held-out outer2 cases: baseline 1734 ms, L3 504 ms, student 585 ms, student + ok 805 ms. Geomean time / best C++ route: baseline 4.85, L3 2.09.
* 1b (best C++ vs best Python, input conversion charged): geomean speed-up triangle 7.8x, chain3 4.5x, batched 7.1x, star 32x, outer2 16.8x; C++ faster on 99 / 96 / 100 / 100 / 95% of the instances.
* **Not yet redone** on this table: the per-class decide-vs-default thresholds (`fit_class_thresholds.py`; previous result 99% vs 96% held-out faster-or-comparable on configuration B), so the 99% above is *without* them.
* **Correction of an earlier figure:** a pick-tail of 21% reported earlier used a best-route denominator that included `stream.*` routes (`auto` cannot select them); with them excluded the tail is about 6.6-7.2%. The `best_ms` column of the ablation CSVs still includes `stream.*`.
* Memory effects for huge dense outputs (fresh 4 KiB pages vs fresh huge pages vs warm pages; a lazily zeroed mmap re-zeroes pages per call; `hn::Stream` and software write-combining were slower than write-intent prefetch) are the reason for the 68 ms (fresh) / 40 ms (reused buffer) difference on the 400 MB case.

## Piecewise-linear gateway for small queries (2026-11-11; `data/route_tree/1c_config_C/gateway`)

* New: `experts::Gateway` (member of `DecisionModel`, `LOGDS_GATEWAY`, parameter `routes.gateway`): below the size tier the route is chosen by one SIMD scoring pass instead of the default planner. Trained on the small cases (dflops <= 1e7) of the TRAIN split only. The default planner stays the fallback (no model for the class, no applicable route, the pick is the planner, a failing pick).
* Verification: C++ scores equal the Python fit to 2e-6 on 1633 (case, route) pairs of split 7 (same pick on 75 of 75 cases); route and COO tests pass with a gateway installed. Decision time (measured, core 0): 140-185 ns per call.
* Held-out ablation (`run_ablation_cpp.sh`, variants baseline / studentok / gateway, same cases, deduplicated over the three splits), geomean speed-up over `torch.einsum` / over the best Python implementation and share of cases faster than `torch.einsum`:

| cases | n | default planner | ForeSum (studentok) | ForeSum + gateway |
|---|---|---|---|---|
| dflops <= 1e5 | 199 | 2.37x / 1.50x, 75% | 6.16x / 3.89x, 100% | 7.79x / 4.92x, 100% |
| dflops <= 1e6 | 258 | 2.42x / 1.43x, 74% | 6.08x / 3.59x, 100% | 7.55x / 4.45x, 100% |
| all | 396 | 3.53x / 1.31x, 77% | 10.51x / 3.89x, 99% | 12.16x / 4.51x, 99% |

* Caveat: the median small-case time is the same for ForeSum and the gateway (5-7 us): `autotime` repeats each case and the registry memoises measured times of a query (feedback), which hides ForeSum's decision on repeated calls; the gateway is stateless (the ~150 ns are paid on every call). The gains are in the mean and the geomean (bad picks), not the median.
* Decision-path cleanup done together with it: 128-bit numeric gate key (was a string built per decision), lock-free registration-order route snapshot (was a mutex + vector copy), route flags `legacy` / `tspmm` (were `rfind` on the name), numeric probe ids (were string-keyed maps), numeric equation hash, per-thread lock-free feedback (the feedback of one thread is no longer visible to another). Still string/mutex based: plan-memory signatures and `param("mem.*")` (only used for out-of-range models).

### Hand-over between the gateway and ForeSum (threshold refit, 2026-11-11; `data/route_tree/1c_config_C/gateway_threshold`)

The held-out cases of the three splits were timed with the gateway everywhere (`routes.min_dflops=1e30`) and with ForeSum everywhere (`min_dflops=0`), 624 (split, case) pairs, `python/logds/AGREE/train_models/gateway/fit_gateway_threshold.py`.
* The gateway is faster than ForeSum on 95% (batched), 98% (triangle), 80% (star), 79% (outer2) and 75% (chain3) of the cases, but the large cases dominate the summed time and there ForeSum wins (outer2 757 vs 614 ms, chain3 40 vs 17 ms): the gateway was trained up to 1e7 dflops and extrapolates beyond.
* Per-class thresholds fitted leave-one-split-out on the SUMMED time overfit those few large cases (they fitted 1e8-2.7e8 or "never ForeSum"): 756 ms against 660 ms for ForeSum everywhere. Not used.
* A single scalar cap (gateway below it, ForeSum above), whole set: total ms / geomean time per case: ForeSum everywhere 660.2 / 22.2 us; cap 1e6 656.3 / 9.6 us; **1e7 651.4 / 8.75 us (the machine default `routes.min_dflops`, kept)**; 3e7 650.3 / 8.4 us; 1e8 650.6 / 8.3 us; gateway everywhere 821.0 / 8.6 us. Caps between 1e7 and 1e8 differ by less than the noise and lie outside the gateway's training range, so the default stays at 1e7 and `routes.by_class` stays off. The gain of the whole step is in the typical case (geomean -60%), not in the total.

## Experiment 3 redone with the deployed decision (2026-11-11; `data/results_exp3_foresum`)
Single einsum node (72 rows = 36 cases x {fwd, fwd_bwd}; spmm, chain3, star, batched; n/density sweeps) vs the hand-written Python variants. Core 0, one process per case and repetition, 3 repetitions interleaved (legacy, cold, ForeSum+gateway, Python), medians. C++: `legacy` = default planner; `cold` = fresh process with the compiled-in models; `ForeSum+gateway` = cold + `LOGDS_EXPERTS/STUDENT/GATEWAY` trained on the WHOLE table v4 (structural workloads: none of these 72 cases was in the training data). "fair" = best Python variant that converts its dense input; "pre-built" = also sparse tensors built outside the timing (not available to the C++ tape, which receives dense data).
| engine | summed ms | geomean speed-up vs fair | faster than fair | vs incl. pre-built (geomean / faster) |
|---|---|---|---|---|
| Python fair / incl. pre-built | 277.5 / 143.9 | - | - | - |
| legacy | 519.3 | 0.82x | 33/72 | 0.35x / 21/72 |
| cold (compiled-in models) | 188.7 | 1.64x | 57/72 | 0.70x / 31/72 |
| ForeSum + gateway | 194.8 | **1.70x** | **61/72** | 0.73x / 35/72 |
Per workload (ForeSum+gateway, geomean vs fair, faster in n/9): star fwd 2.54x 9/9, fwd_bwd 2.36x 9/9; spmm 1.96x 9/9, 2.77x 9/9; chain3 1.86x 9/9, 1.09x 6/9; batched 1.05x 6/9, 1.02x 4/9. Weak spots: batched (a tie with fair Python) and chain3 backward; against pre-built sparse tensors Python is faster on spmm/chain3/batched (0.37-0.70x), C++ is faster on star only.
The default planner alone is slower than the best fair Python (0.82x, 33/72): the gain over Python comes from the decision, not from the planner's kernels. ForeSum+gateway vs the compiled-in models: +4 wins (61 vs 57), the summed time is 3% higher (194.8 vs 188.7 ms): not separable with 3 repetitions.

## Experiment 2 (jit_memory) and two dense-path regressions found by it (2026-11-11; `data/results_exp2_foresum`)
Gated MLP + prototype-memory einsum block (`bh,kh->bk`, `bk,kh->bh`, P = K x H at 2% density), 34 points (17 cases x {fwd, fwd_bwd}), core 0, one process per case and repetition, 3 repetitions. The first run lost clearly to Python (ForeSum+gateway 0.41x against the best Python variant, legacy 0.35x; sum 2628 ms against 1760 ms). Two faults in `einsum_exec.cpp` (the dense pairwise path used by the legacy engine and by every dense route), both measured, neither a decision problem:
1. **Summed-run dot kernel (commit 4c76e16, "no-permute dense pair kernel").** A contraction whose operands end in the same *contracted* run (`bh,kh->bk`) ran a per-cell dot product instead of a GEMM: 1.4-2.2x slower fwd_bwd at H >= 32 than the previous commit. Found by a same-session A/B of binaries built from the Nov-7 tree, 35e58c9, 4c76e16, 95a83b9 and 84e73b4 (interleaved, 3 repetitions). Now restricted to elementwise runs, pure batched dots and work <= 4096.
2. **Physical transposition of the large operand.** `bh,kh->bk` permuted the whole K x H matrix P (2M cells, ~10 ns/cell) to [H, K] on every call; gdb stack sampling put 7 of 8 samples in `permute_fast`. An operand already laid out as [batch, K, M] / [batch, N, K] is now passed to the GEMM with its transpose flag (direct and cached-plan paths). L4_H128_B8 forward 26 ms -> 1.7 ms (Python 1.7), L4_H512_B128 forward 181 -> 34 ms (Python 55).
Result after both fixes (legacy / cold / ForeSum+gateway; `python/logds/AGREE/experiments/exp2/reports/analyze_exp2.py`): sums 938 / 813 / 842 ms against Python fair 1885 and best incl. pre-built 1731. Geomean speed-up vs fair Python 2.20x / 2.28x / **2.29x** (faster on 27 / 28 / 28 of 34); vs the best variant including the pre-built sparse operands (which are not charged the conversion, so unfair to us) 1.93x / 2.00x / **2.01x** (faster on 25 / 26 / 26). Remaining losses to the best variant (8 of 34, all against `eager_sparse_pre` unless stated): L4_H512_B128 fwd_bwd 0.51x, L4_H128_B32 fwd_bwd 0.59x, L4_H256_B128 fwd_bwd 0.62x, L4_H128_B8 fwd_bwd 0.65x (the backward of the memory block), L2_H64_B64 fwd_bwd 0.88x, L4_H128_B32 fwd 0.93x, L4_H256_B128 fwd 0.97x (script), L1_H64_B64 fwd_bwd 0.99x.
Honest consequences: (a) the earlier "C++ loses at small batch and large K" finding was these two faults, not a decision weakness; (b) the regression existed since 4c76e16, so every legacy / cold number measured with later binaries on dense-contraction-heavy workloads (experiment 3's batched / chain3 rows, the legacy column) is to be re-measured; (c) the gateway/ForeSum decision made no difference here (cold 2.00x vs ForeSum+gateway 2.01x): the gain is the kernel. Tests: 146 cases pass.

### Experiment 3 re-measured after the two dense-path fixes (2026-11-11)
Same suite, protocol and models as above, binary with the `pair_dense` fixes (see experiment 2). Summed ms: legacy 519 -> **229**, cold 189 -> 182, ForeSum+gateway 195 -> **167** (Python fair 286, best incl. pre-built 148). Geomean vs fair Python: legacy 0.82x -> **1.19x** (52/72 faster), cold 1.64x -> 1.70x (65/72), ForeSum+gateway 1.70x -> **1.77x** (63/72). Against the best variant including pre-built sparse operands (unfair to us): legacy 0.49x, cold 0.69x, ForeSum+gateway 0.72x (37/72). So the statement above that "the default planner alone is slower than the best fair Python" no longer holds: the legacy engine now beats fair Python on 52 of 72 points; the gain of the decision over the planner is real but smaller than first measured (167 vs 229 ms). Data: `data/results_exp3_foresum/*.csv`, previous (regressed) table in `before_fixes/`.

## Forward and backward decision models are separate; limitations of the backward data (2026-11-11)
**Done.** `experts::DecisionModel` holds one student and one gateway per direction (`LOGDS_STUDENT[_BWD]`, `LOGDS_GATEWAY[_BWD]`; a direction without its own model has none, it never borrows the other's). The experts were already keyed `(family << 1) | bwd`. Training takes `--phase fwd|bwd` (`ablation.py`, `expert_stack.py`, `student_stack.py`, `fit_gateway.py --phase bwd --classes`); the class of a gradient is the one the decision sees (`tune_routes classes`), not the family prefix of the case name. Held-out (3 splits, small cases): backward gateway 1.24-1.30x the best route against 2.1-2.3x for the default planner (picks > 2x off: 11-16% against 48-58%); backward-only student 1.148 against 1.158 for the shared student on the backward samples of split 7 (a tie; one seed).
**Limitation: the backward rows are derived from the forward cases, not recorded from training.** `tune_routes measure --backward 1` builds, for every operand of a forward case, the gradient einsum of the gradient plan (`EinsumSpec::grad_plan`): the upstream gradient is a *dense random* tensor U(-1,1) of the output's shape, the other operands are the forward ones, labels summed out of the operand become extra ones-vectors (hence the 3- and 4-operand backward queries, 479 of 1273 backward cases fall in the class `other` that has no gateway table), and the result is restricted to the stored pattern of a sparse operand. Consequences: (1) a real JIT step does not produce this set: the upstream gradient arrives from the downstream op (activation derivative, merged ops), it can be sparse or structured, only the parameters that need a gradient get one, and fused nodes change the equation; (2) the backward population is therefore paired with the forward one only structurally (same base case, same operand shapes and sparsity), not in distribution, which is why the models are separate and why every split is by BASE case (a held-out forward case takes all of its gradients with it); (3) the backward cases have no outer2 / star / triangle class (gradients of those are chain3 / batched / `other`), so the forward-trained intuition does not transfer; (4) 38 forward `outer2` cases had no gradient because the dense upstream gradient exceeded the twin limit (3e7 cells); measured afterwards with `--twin-max 2e8` (`data/.../bwdfill`, see below when present); (5) pattern-restricted gradients (`opat = 1`) are 434 of 82k rows, far too few: the route flips with size (dense-then-mask below, SDDMM above, e.g. memory block H512 / K16384: 279 ms picked against 141 ms for SDDMM, the best Python 136 ms) and the pattern grid (`exp/pgrid`) adds rows around the crossover.
**Future work.** Record the backward queries of real training steps (the tape's einsum calls with their true upstream statistics, in the fused JIT plan) and train / evaluate the backward models on them; an unmasked (dynamic fill-in) gradient route for parameters whose topology may grow, with its own decision class; a gateway class for the `other` backward queries (2-operand contractions, ones-vector reductions); a pattern-specific cost feature (`pat_work` against `out_cells`) for the dense-then-mask / SDDMM crossover.
