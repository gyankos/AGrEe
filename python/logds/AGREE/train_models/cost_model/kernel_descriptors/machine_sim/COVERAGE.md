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


## Interdependencies and grey areas (hw.py components that act together; blueprint for the kernel probes)

Status: H = hypothesis of hw.py (seen only in a composite), I = an isolating probe exists. VM = the development VM (one session unless stated).

| # | Components | What the composite showed | Evidence | Status | Isolating probe / next |
|---|---|---|---|---|---|
| 1 | Prefetcher x level delivery channel x MSHRs | Prefetched lines occupy the channel of the level that supplied them; charging lines that were already in L2 to L2 made L2-resident arrays 4-14x too slow | sum/dot L2, before/after the `src > 1` fix | H | prefetch-only probe: sequential read with the prefetcher on/off per level (needs `pf` control) |
| 2 | Store path x level channels x DRAM bus | RFO reads and dirty victims move through the next level's channel; at DRAM the steady state needs a cache full of dirty lines (write-back traffic) | axpy L2 -28% -> +6%; axpy DRAM -23% -> +8% | H | write-back-only probe (store stream over a span that evicts dirty lines) beside `stream` kinds 1-3 |
| 3 | Capacity x bandwidth knee x declared state | The level that holds an array follows the bandwidth knee, not the reported size (VM: ~64 MB vs 8 MB reported); sizes of rows, simulated LLC and declared state must agree | sum/dot LLC and DRAM within ~5% after the change | I (`bw` sweep gives `llc_effective_bytes`) | repeat on other hardware; a latency sweep as a second witness |
| 4 | Core vector ports x L2 delivery | Dot at L2 still +39%: vector load/store throughput probably differs from the scalar port probe | dot L2, one session | H (not modelled) | `ports vload|vstore` probes, `LoopIteration` vector loads/stores |
| 5 | Prefetcher training on stores x RFO | Letting stores train the prefetcher brings scale at DRAM from +28% to -7% on the VM; the selection tables did not choose it | scale rows | H | store-stream probe with the prefetcher trained by stores only |
| 6 | OS page faults x stores (fresh output) | First touch of fresh output costs ~1 ns/element extra on the VM | fresh vs non-fresh rows | I (`fault` probe) | check at larger batch sizes (THP, zeroing) |
| 7 | Front end (walker) x hw.py | Unrolled copies must touch consecutive elements; same-address copies made streaming ~4x too cheap | instantiate fix | not hardware | trace replay (`trace_check.py`) isolates hw.py from the front end |

Grey areas (no probe yet; mechanism not understood well enough): hardware-prefetcher distance/throttling under bandwidth contention; write-combining and NT-store drain under mixed traffic; replacement policy under dirty-line pressure; interaction of the host (VM) cache with the guest-visible hierarchy; vector-port sharing between loads and stores. Each needs a literature note (generic sources: Hennessy/Patterson; Drepper; Intel/AMD optimisation manuals read as generic mechanisms), an off-by-default parameter in hw.py, and an isolating probe before a machine may switch it on.


### First results on the Intel machine (icpx -xHost, 2 sessions, cores 8 and 6; real times repeat within ~7%)

Array loops, simulator vs real (run 13 / ns per 1024 el; read kernels agree, store kernels and L1 do not):

| kernel | L1 | L2 | LLC | DRAM |
|---|---|---|---|---|
| sum | -35% | +1% | -10% | +10% |
| dot | -12% | +7% | +7% | +20% |
| axpy | -44% | -25% | -23% | +35% |
| scale | -40% | -30% | -8% | +32% |

Trace replay (DynamoRIO, the real binary) on the L2 rows, sessions 13 / 14: sum +30% / +13%, dot +17% / +3%, axpy -19% / -26%, scale -27% / -31% (LLC and DRAM rows not traced: record cap, fixed afterwards).
`dram_writeback`, `prefetch_stores`, `store_buffer_entries` were all selected OFF on this machine (store streams: mean |err| 22% best), so no inter-level dirty traffic is charged: that matches the L2/LLC under-prediction for axpy/scale.

New hypotheses (H = seen only in composites):
| # | Components | Observation | Status / probe |
|---|---|---|---|
| 8 | Core ports x L1 | all L1-resident rows too fast (sum -35%, axpy -44%, scale -40%): vector load/store port throughput is not what the scalar `ports` probe measures | H; `ports vload/vstore`, LoopIteration vector loads/stores (same as #4) |
| 9 | DRAM read vs write bandwidth | on this machine the NT store stream reaches 41.5 GB/s, above the read stream (28 GB/s) and the calibrated peak (26.5): the "peak" is the single-core read rate (MLP x latency, 24 fill buffers), not a controller limit; one floor for reads and write-backs makes stores at DRAM +32..35% too slow | H; calibrate a separate write rate from the NT-store stream (already measured), parameter equal to the read rate by default |
| 10 | Store path x RFO | full-line stores may not need the RFO read (Intel invalidate-to-modify for full-line writes); pure store stream 16.3 GB/s is between the RFO+write-back bound (13 GB/s) and write-only (26 GB/s) | H; probe: store stream of 64 B vs 32 B vector stores |
| 11 | Inter-level write-back (L1->L2->LLC) | dirty victims occupy the next level's channel (implemented, gated by `dram_writeback`: wrong gate, it is a different mechanism) | to be split into its own off-by-default parameter selected on an L2-span store stream |
