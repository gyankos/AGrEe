# Census traits -> simulator parameters -> probes

Every mechanism is an off-by-default parameter of a `hw.py` component; `calibrate_machine.py` measures it (or chooses it by model selection on calibration data, the plain model as the
fallback), `build_machine.py` / `adapters.py` set it in the machine wiring. Threads are out of scope. `lowering.py` turns an extractor descriptor into `LoopIteration`s.

| census trait (hot kernels) | what the loop does | hw.py parameter (component) | probe (probes.cpp) | status |
|---|---|---|---|---|
| SIMD_LOADSTORE, STRIDED_INDEX, ODOMETER, BULK_COPY/FILL (reads) | affine address streams | caches, TLBs, prefetcher, fill buffers, DRAM | chase, runwalk, bw | validated (earlier work) |
| INDIRECT_GATHER_READ, SIMD_GATHER, CHASE_DEPENDENT | data-dependent addresses | same + `LoopIteration.dep_distance` | chase | validated; index data is a workload choice (`Workload.clustered`) |
| SIMD_FMA | FMA throughput / chains | `CorePipeline.fma_units`, `op_units[FMA]`, `op_latency[FMA]` | fma | validated |
| SIMD_OTHER, SIMD_CMP_MINMAX, SIMD_INT_BIT | vector ALU | `op_units/op_latency[VEC_ALU]` | op valu | new |
| SIMD_SHUFFLE_REDUCE | permutes, horizontal reductions | `op_units/op_latency[SHUFFLE]` | op shuffle | new |
| SIMD_MASKED | compare-to-mask, blend | `op_units/op_latency[MASKED]` | op masked | new |
| INT_DIV, INT_MOD | scalar 64-bit divide | `op_units/op_latency[INT_DIV]` | iop idiv | new |
| SCALAR_SQRT_DIV, SIMD_DIV_SQRT_TRANSC | divider, square root | `[FP_DIV]`, `[FP_SQRT]` | op div, op sqrt | new |
| SCALAR_TRANSCENDENTAL | libm call | `[TRANSCENDENTAL]` | iop exp | new |
| BIT_INTRINSIC, BITMAP_SCAN | ctz, popcount | `[BIT]` | iop bit | new |
| (every loop) | allocation width, load / store ports | `CorePipeline.issue_width`, `load_ports`, `store_ports` | issue, ports | new |
| LOOP_BRANCH, MERGE_TWO_POINTER, BINARY_SEARCH | data-dependent branches | `CorePipeline.mispredict_penalty_cycles`; `LoopIteration.branches / mispredict_rate` (the workload) | branch random / sorted | new; rates are lowering assumptions |
| INDIRECT_SCATTER_WRITE, INDIRECT_RMW, BULK_FILL, BULK_COPY (writes) | stores, write-back traffic | `StorePath.writeback`, `buffer_entries`, `drain_in_order`, `Prefetcher.trains_on_stores` | stream 1 / 3, sbuf | writeback selected from data; store-buffer rows are NOT reproduced by any capacity (see below), so it stays off |
| streaming stores | write-combined line, no read | `StorePath.nt_bypasses_cache`, `AccessKind.NT_STORE` | stream 2 | new |
| PREFETCH_NT | software prefetch | `MemorySubsystem.sw_prefetch_level`, `AccessKind.PREFETCH` | swpf | new; the model over-estimates the benefit (see below) |
| ALLOC_UNINIT, ALLOC_ZEROED, TLS_WORKSPACE, DYN_GROW (first touch) | fresh pages | `OSPageManager.minor_fault_cycles`, `LoopIteration.first_touch_pages` | fault | new |
| SORT, HASH_*, OPAQUE_LIB (MKL), DYN_GROW (copy on growth), SWITCH_DISPATCH | algorithmic / library | not hardware: a trace generator or a measured cost term | - | reported by `lowering.Lowered.unmodelled` |

Known gaps found while building this (validation rows `execution ports`, `branch misprediction`, `store streams`, `software prefetch`):
* the store-buffer probe (`sbuf`) grows by ~1.4 ns per hot store on the VM, ten times what store-port throughput allows; no capacity or drain order reproduces it, so selection keeps stores
  waited-for like loads (an unexplained effect, not a modelled one);
* software prefetch: with the level chosen by selection (L1 here) distance 16 matches (real 26.9 ns, simulated 25.2 ns) but the no-prefetch baseline with 384 NOPs between the loads is
  54% too slow in the model (real 80 ns, simulated 124 ns): the window overlap of a load with the NOPs after it is under-modelled; the 128/256-NOP rows used by the selection are closer;
* branch loop (random bits +20%, sorted bits -39% on the VM): the loop's own overhead is only approximated by `issue_width` (probe `issue`: NOPs, not real uops); calibration noise on the penalty is about 10% between sessions.

## Machine state (what earlier computations left behind)

`MemorySubsystem.snapshot() / restore()`, `flush()`, `preload(base, bytes, level, dirty)` and `pollute(fraction, levels, dirty_fraction)` set the caches, TLBs, page-walk cache and prefetch
tables to a state, and `HardwarePlatform.run_loop(..., initial=state, warm=False)` starts a loop from it (`warm=True` replays the loop first and so forgets the state). Setting a state
never counts as the loop's DRAM traffic. A composition of kernels either carries the state from one kernel to the next (the platform object keeps it) or restarts each kernel from a chosen one.

## Probe-call programs (the walker as a compiler for the hardware)

`probecalls.py`: `Program(root, arrays, state)`; `Loop(trips, body)` iterates over basic operations (`Access` UNIT / STRIDED / INDIRECT / APPEND with a kind LOAD / STORE / NT_STORE / PREFETCH,
`Ops`, `Branch`), `Seq`, `Repeat`. Trip counts, strides, index extents, index locality and branch misprediction rates are expressions (symbols of the data inputs), evaluated at an `env`
when the program is instantiated (`instantiate` -> `LoopIteration`s) or simulated (`simulate`). The declared `State` defaults to empty caches (`flush()`); resident arrays and pollution are
opt-in. `lowering.to_program(descriptor, census traits)` compiles an extractor descriptor to a program (symbols `ext_<array>`, `clustered_<array>`, `rate_<TRAIT>`; assumptions and unmodelled
traits listed on the program). The second backend, a pricer from the measured probes alone, is not written yet.
