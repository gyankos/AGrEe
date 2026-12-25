# TASKS - memo of what is open, set aside, or important (updated 2026-12-01)

Standing rules of CLAUDE.md apply to everything below (numeric route identity, enums not strings, decision cost in microseconds, pinned timing, two agreeing sessions, <= 7 GB RAM, `/tmp/pt_env`, do not commit `third_party/`).

## 0. State at this point (branch `feature/sparse-layouts`, remote `github`)
- Kernels are autoregistered routes (legacy, plan, chains included), checked at configure/build time (`check_algorithm_registration.py`), indexed by canonical equation (`EqId`, `Equation::cid`).
- Plan framework: `StepKind::Kernel` (registered route as a step: sparse pairs, dense pairs when priced below the plan's own step, chain3 triple), `PlanOptions::kernels` (default off).
- `LOGDS_PLAN_FALLBACK` (CMake option, off by default): the dense fallbacks of `einsum_engine_run` (fused star, `NdVec::einsum` without mask) are replaced by `plan.general` with kernels on; old path stays behind it.
- Equivalence tests pass (`[plan_random]`: 2400 dense runs, `[plan_random_sparse]`: 600 runs, `[plan_kernel*]`), full suite green with the macro on and MKL.
- Probe tooling works: `tune_routes witnesses` (138 routes OK), `tune_routes cover`, `fit`, `estimate`.

## 0b. Cycles in the gradient engine (started 2026-12-24)
DONE (V1, plain dense sequential path): declared feedback (`TapeBuilder::declare_state` / `feedback` / `set_loop`), feedback arcs ignored by the DAG routines, SCC schedule (`GraphState::stages()`, `lemon::stronglyConnectedComponents`; `connectedComponents` is undirected-only), fixed-point forward + adjoint-iteration backward (implicit gradient, params rolled back per sweep, clipping only on the last sweep), recurrence forward + BPTT (activations recomputed per step, losses on the last step). Tests `[cycles]`: BPTT == the same recurrence unrolled as a DAG, fixed point == limit of the unrolled gradient and finite differences, non-convergence reported.
OPEN:
- DONE (C++ API): per-arc `delay` (`feedback(state, producer, delay)`: -1 = mode of set_loop, 0 fixed point, 1 recurrence; mixed arcs in one component rejected), sequence inputs (`declare_sequence`, step t reads slice t, `steps<=0` = from the sequence), per-step outputs (`record_sequence`, `sequence(node)`, `backward_with_sequence_grads`), nodes that depend on a sequence and feed a loop join its group (run per step). DONE: in-place buffers inside the loop body (default when the backend is in-place; `set_loop_inplace(false)` = value-semantic reference path; copies only where required: stored states of a recurrence, previous iterate of a fixed point, gradient snapshots of the rollback; stale in-place grads read as zero) and layer parallelism inside a component (`Stage::layers`, forward by level, backward only for conflict-free levels in in-place mode). No ablation of the individual copies was run (tests compare in-place vs reference path and vs the unrolled graph). DONE too: YAML (`inputs[].kind: static|sequence`, `requires_grad`; `states:`; `feedback:` with delay/steps/tol/max_iter; `loop:`; `record:`; enums parsed once with magic_enum in model_config.cpp), gradient w.r.t. a sequence input (`sequence_grad`), delay d > 1 (recurrence only), per-component steps/tol/max_iter. ALSO DONE: gradient w.r.t. the initial state (`declare_state(.., requires_grad)`, `state_grad`; zero for a fixed point), warm start of the fixed point and of its adjoint (`LoopSpec::warm_start`, `reset_warm_start`), `loop_report()` (iterations, last change, estimated contraction rate forward and backward; a non-convergence error quotes the rate), examples `config/recurrence.yaml`, `config/fixed_point.yaml`. OPEN: none of the approved cycle items. Not done: sparse/Coo gradient inside a loop under JIT (off by design with in-place), rate estimate is the last-step ratio (not a spectral-radius solver).
- Weakly connected components (`lemon::Undirector` + `connectedComponents`) to split independent subgraphs: not used yet.
- JIT / layers / in-place on cyclic graphs: DONE for the acyclic regions (`GraphState::segments()`, `cyclic_node_mask()`): nodes inside an iterating component are never contracted or elided, the feedback arcs/states/loop are carried to the rebuilt graph, layers and in-place run in the regions, in-place is switched off while a cyclic component runs. Nodes carry a group id and their place in the group's topological order (`group_of`, `order_in_group`); no nested-graph fusion of a loop (decision). Sparse paths inside a loop: DONE on the plain path (Coo gradients densified before a sweep reads them, rolled back with their Coo, sparse inputs/COO einsum operands); `[cycles][sparse]`. NOTE: in JIT builds (in-place on) the sparse backward is off by design, so inside a loop it is the same. OPEN: ablation of the densify step (test would fail without it?) not run.
- A feedback must close a real cycle and may not duplicate a direct arc (rejected at `feedback()`).
- Warm start of the fixed point from the previous solution (cold start from `initial` now); gradient w.r.t. the initial state is not exposed; convergence diagnostics (spectral radius estimate) not reported.

## 1. SET ASIDE - timing / learning (blocked by the machine, not by the code)

> Next: this needs a quieter machine, or more repetitions and a larger case set, before the decision comparison means anything. Your own machine, which has the shield and governor, is the natural place. `scripts/timing_session.sh` and `tune_routes cover` run the same procedure there. Or I can raise `--reps` and add scales here, which will cost more time and may still not be enough.

Evidence (this 2-vCPU shared VM, cpu 1 chosen by bench_cores, no shield/governor): two `cover` sessions disagree row by row (rows > 0.02 ms: median 14 %, p90 61 %; rows > 1 ms: p90 16 %; no session-wide shift to normalise). A fit on session 1 predicts session 2 far better than the compiled-in models (median error 45 % vs 344 %) but picks routes no better (mean regret x1.38 vs x1.29, 32 cases). Not installed, not committed.

If the learning model is the problem, it can be changed afterwards (not a blocker for the rest).

To do, on a quiet machine:
1. `bench_cores` -> `LOGDS_TIMING_CPU`; shield / governor if allowed; `timing_busy` clean; one process per timed case.
2. `tune_routes cover <t.csv> --scales 1,2,4 --densities 0.5,1,2 --reps 5` twice (two sessions); compare per row; rows that move more than a few percent are reported as noisy, not fitted.
3. `scripts/fit_plan_coeffs.sh` (plan coefficients, `CostCoeffs`, still at defaults; the Kernel-vs-own-step choice depends on them) and `tune_routes fit` (route models) from agreeing sessions; install via the file loaders (never hardcode).
4. Decision comparison old ForeSum vs new (build with and without `-DLOGDS_PLAN_FALLBACK=ON`): same queries, `tune_routes autotime`, two agreeing sessions.
5. Only then decide whether the learning model (student / gate / thresholds) must change.

## 2. Plan / fallback integration (open)
- Chain3 Kernel step has no cost comparison against the plan's own steps (accepted whenever a route is ranked).
- `own_pair_ns` ignores permutation passes (favours the plan's own step); refine after the coefficient refit.
- DONE (correctness pass): under `LOGDS_PLAN_FALLBACK` the engine fallbacks are the plan: fused star / library path, planner replay, planner-ranked-first, operands > `csf::kMaxOps`, and the candidate-mask path (masked operands as COO views). `[plan_mask]` tests legacy-with-mask vs plan vs engine entry (200 random queries).
- NOT replaced on purpose: the `NdVec::einsum` calls inside `sparse_dispatch.cpp` (tiled-dense densify) and `einsum_exec.cpp` (per-node pairwise): they are the legacy engine's own implementation, which stays as the old path.
- DONE: exact `equations` on every algorithm (from `dump_applicability` + the full run; `star.mirror` is state-dependent and was caught by the full run). `[index]` tests: necessary condition on a wider grid (scales, twin on/off) and choose() identical with the index on/off (`set_equation_index`).
- Still open: the kernel probes accept by structure on synthetic data; a route whose probe depends on state (mirror, params) can be missed by `dump_applicability`: keep the full-run test as the guard.
- `PLAN_PHASES.md`: keep the Differences list and mimicry matrix in step with the above.

## 3. Ablation / experiments (last, regression check only)
- Items 8-11 ablation checks; item 4 threshold refit (`scripts/refit_thresholds.sh`, `scripts/timing_session.sh`) after agreeing sessions.
- `fit_class_thresholds.py` must be parameterised (hardcoded old layout).
- Re-run `test_machine` timing checks pinned (known unpinned failures: monotonicity checks).

## 4. Small items
- Gate training labels.
- DONE: page rounding uses `os_page_size()` (`utilities/os_page.hpp`); the other sites already used sysconf. `kSimdAlign = 64` is the vector width, kept.
- `run_1bc.sh` PYTHONPATH.
- DONE: stale "forward only" comment in `routes.cpp`.
- ForeSum-picks column: NOT identified (no such column found; `tune_routes autotime --out` has `pick`, analyze_1bc has none) - needs the owner's definition; `diagnose_1c` reuse.
- #291: n > 8 / Legacy path test.
- Task-list cleanup.

## 5. Environment notes (this session)
- Container was replaced once: `third_party/` restored by `scripts/bootstrap_deps.sh --with-mkl`; build dir `/tmp/cfg_pf` (`-DLOGDS_PLAN_FALLBACK=ON`, examples on), needs `LD_LIBRARY_PATH=<repo>/third_party/mkl_env/lib` and `MKL_THREADING_LAYER=GNU`.
- Background jobs do not survive between replies: run long builds in foreground chunks (`timeout 590 ... cmake --build`).
- `/tmp/pt_env` recreated (numpy, scipy, tree-sitter, tree-sitter-cpp, torch cpu); lightgbm is not installed (a wheel was attached by the owner earlier).
- Push goes to remote `github` (repo moved to `gyankos/AGrEe`); `master` checkout is stale, work is on `feature/sparse-layouts`.

## GUI: data exports for the two extra tabs (done) and what remains
* Decision-model tab: `python/logds/AGREE/gui/export_decision.py` -> nodes (tensor icons by rank, operators with hyperparameters) and edges (kind = arrow style) of gate -> gateway | student -> experts -> pick. Missing: the gate's cost-model constants (embedded text), the gateway weights per route, the real experts file (only the test one is in the repo).
* Machine tab: `gui/export_machine.py snapshot|replay|follow` -> the hw.py attribute paths (same object calibration builds), provenance (measured / derived / fitted / default), constants and probe per parameter; `calibrate_machine.py --events FILE` appends one JSON line per stored constant while the probes run, `follow` turns each into a frame (the parameters that changed, old -> new) for the live view. The renderer follows the visualiser sample (boxes, packets along the access path).
* Not yet: the renderer (TikZ-style layered layout for the decision tab, SVG boxes for the machine tab), the live socket, a probe-start marker (frames come when a constant is stored, not when a probe starts).

## Language: drop-down suggestions (done: data + engine; open: the editor widget and the grammar)
* `utilities/catalog.hpp`: the auto-registrars record every operator (with aliases), loss and optimizer with parameters, defaults, required flags and closed choices (`kChoices` on 8 operators). Built lazily (the `static inline kDefaults` are not constructed yet during static init).
* `dump_catalog [out.json]` writes it (`agree.catalog/1`); 43 operators, 8 losses, 7 optimizers.
* `python/logds/AGREE/gui/web/completion.mjs`: `complete(catalog, text, cursor)` -> CodeMirror-6-shaped result; context = section (`in:` `par:` `states:` body `out:` training), call parameters (not repeated, required first), choices after `param=`, tensors in scope, time index `h[t-1]` in loops. `node test_completion.mjs catalog.json` (12 checks).
* Assumed syntax, all in `KEYWORDS` / `STYLE` at the top: `:=` assign, `=` compare and parameter value, `Op(args, param=value)`. Replaced by reading the ANTLR parse tree when the grammar exists.

## Language: expressions (grammar done; lowering, C++ parser, editor open)
* `gui/language/AGrEe.g4`: ONE grammar, math notation with UTF-8 and LaTeX spellings (Σ/\sum, ⊙, ∧_P, ⇒_L, ∀_i, √, e^x, x², |x|, [x]_{a}^{b}), juxtaposition = product, index notation (`Y[i,k] := Σ_j A[i,j] B[j,k]`), time index `h[t-1]`, call form `Name(T1,…; param=value)`, sections/loops/out/training of the editor spec.
* `gui/language/NOTATION.md`: the contract of the lowering (expression -> node + parameters, implicit nodes `_n<k>`, einsum equation from labels, loops, out/training -> YAML keys). Assumptions flagged there: `do steps`, `grad`-less `sequence`, soft keywords.
* TypeScript parser: `gui/language/build_ts.sh WORKDIR` (antlr-ng + antlr4ng, no Java needed); `node WORKDIR/test_grammar.bundle.mjs` (12 checks over `examples/*.agree` and error cases).
* Open: the C++ parser (ANTLR C++ runtime vendored under third_party, generated by antlr-ng) and the lowering to ModelConfig / graph; the printer back to text (graph -> program); catalogue entries for the notation aliases.


## Program language: C++ lowering (`logds_lang`)
- `lang::compile(source, dims)` (`include/logds/AGREE/language/program.hpp`, `src/language/lower.cpp`) parses a program with the ANTLR parser generated from `gui/language/AGrEe.g4` (`src/language/gen`, regenerate with `scripts/gen_language.sh`) and lowers the expressions to a `ModelConfig` following `NOTATION.md`; errors are diagnostics (line, column, message).
- `ModelConfig` gained `minimize`, `outputs`, `tracked`; the trainer seeds a ones-gradient on each `minimize` node.
- ANTLR runtime: submodule `submodules/antlr4` (4.13.2), fallback `third_party/antlr4`; the library is skipped, with a status message, when neither is present.
- `to_program` / `camel_names` (`src/language/emit.cpp`): YAML -> program; `ModelConfig::to_yaml / to_json / from_yaml`: the serialised graph. Round trips are tested on `config/*.yaml`, the example programs and every notation.
- `fold_names`: a YAML file opens as composed expressions (`hs[t] := tanh(hs[t-1] W + Xs[t] U)`), not one statement per node.
- `axes:` in YAML: sizes of named axes, kept through both editors; `data` also gives the first values of parameters, constants and states.
- Several optimizers, identified by name (`slow := AdamW(b){...}`, YAML `{name: slow, type: AdamW}`) (`optimizers:` in YAML, several items in `out:`): one backward pass each, all gradients before any update; checkpoints store all of them. `optimizer:` (one) is unchanged.
- `main --config f.agree [--dim h=4] [--data d.yaml]` runs a program; `agree_service --to-yaml | --to-program | --check FILE` converts and checks.
- Known limits: no loop inside a loop; no division by a tensor (a compile error); a tensor power only for 2 and 1/2.
- Tests: `[language]`.

## Editor (`python/logds/AGREE/gui`)
- `python -I server.py --service BUILD/agree_service [FILE]`: program editor and graph editor over one model, kept in step by `agree_service` (JSON lines), errors in both; compiled graph (Graphviz of the JIT's output) with previews of constants and tracked tensors drawn as ParaMoNeuR's `SparseTensor` draws them (Matplot++ slice heatmaps, `tabulate` cell table, `i,j,...,value` CSV); dashboard in the manner of TensorBoard (runs, smoothing, log scale, linked hover, histograms, CSV); log.
- `web/build.sh` bundles the page (`web/dist/app.js` is committed); `web/test_app.py SERVICE` drives it in a browser.
- Tensors tab: a file for every input (`.npy`, sparse `.dims/.vals/.keys.npy`, CSV `i,j,...,value`), first values of parameters, the tensors a run returns (any tensor: `out: name`), the trained model.
- Train checkbox: on = training (the model is dumped every tenth of the run and at the end, also after Stop); off = the forward pass only, with the trained model. Command line: `main --config F --tensor X=x.npy --outputs DIR --save m.yaml`, then `--resume m.yaml --test`.
- Runs use the JIT-compiled graph (`training: {jit: true}`; the trainer's default stays the plain tape). `TapeBuilder::keep` protects the tensors named by losses, optimizers, outputs and track from fusion.
- Hardware tab: the HardwarePlatform visualizer on `hw.py` itself (`machine_service.py`): replay of a calibration, live probes, saved `machine_constants.json`, the fit against measured patterns (`validate_machine.py`), refinement of a constant against the same measurements.
- Decision model tab: gate, gateway, student and experts in the style of the TikZ figure (`export_decision.py`).
- One timing core for everything the editor times, chosen and pinned by the project's rule, one job at a time, the server off it: `gui/cores.py`, `scripts/run_gui.sh BUILD [FILE]`; how it works: `gui/README.md`.
- Decision model tab, training: `gui/training.py` runs `train_models/agree_pipeline.py` (measure or take a route table, held-out scores, fit, use in runs). New in the pipeline: stage `h` (held out), `--table`, `--table-only`, `--no-gate`, `--events`, `--machine`, cores `auto`.
- Hardware tab → route decision: `gui/route_machine.py` writes a copy of `config/machine.conf` with the refined constants, used by the runs through `$LOGDS_MACHINE`; the run then lists the routes and what changed. Only the last-level cache size is read when a route is chosen (`llc_cells`, and the new optional key `plan.l3_bytes`: before, the plan search always priced with 16 MiB).
- Fractions and matrices drawn in the program (`web/maths.mjs`); cells of a parameter in the program: `C [1,h] := [0, 2.5, 0]`.
- Python: `agree.compile / load / from_yaml(...).run({...})` (`pipeline/model.py`, nanobind), test `logds.AGREE.tests.test_model`.
- Open: the plan search does not read L1 / L2 sizes nor latencies; whether `plan.l3_bytes` should be on by default needs its coefficients refitted with it. The training was run end to end on a 2-core VM with the small size only; medium and full, the gate, and SHIELD / GOVERNOR from the editor have not been.
