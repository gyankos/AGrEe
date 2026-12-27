# Cross-validation of the generic machine simulation (logds/AGREE)

**One command:** `./run_all.sh [--quick] [--core N|auto] [--shield] [--governor] [--build DIR]` runs the three steps below with one core selection and writes `machine_constants.json`, `machine_composed.txt`, `validation_report.json`, `validation.log` in the current directory.

Needs: Linux, Python 3.8+, the project's CMake build (the probes are the target `probe_machine` of the main CMakeLists.txt, SIMD through Highway with run-time dispatch, so no `-march` assumptions and the compiler is the build's: configure once with the compiler you want, e.g. `cmake -S <repo> -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx ...` as in scripts/exp3/INTEL_BUILD.md; `--build DIR` or `$LOGDS_BUILD` points to it and is REQUIRED (no default, so the compiler is never chosen silently); the scripts build the target if it is missing). The constants and the report record the compiler, its version and the flags; do not compare results of different builds. Run on an idle machine (core selection, SMT-sibling handling and the optional shield are the project's `bench_cores.py` (fastest physical core by a measured spin loop, cpu 0 avoided, isolated cores preferred; `--core auto` default, `--core N` to fix it, `--shield` / `SHIELD=1` to isolate it with sudo, `--governor` / `GOVERNOR=1` for the performance governor on it and its siblings, restored at the end: the same switches as scripts/exp3/run_table.sh); every probe also verifies its own affinity and the cpu it ran on and the run aborts otherwise).

Calibration also measures, each by its own probe (never from the validation rows): the second-level TLB set index (TLBleed's linear-hypothesis test: linear or XOR fold), the miss-handling entries, the page-walker count (`tlbchase`: independent pointer chains that miss every TLB but stay cached, so only the walkers limit their overlap; the walk time of one chain over the saturated time per load), and the DRAM addressing (DRAMA method: bank XOR functions, row boundary, bank occupancy) with the first-touch frame contiguity. The DRAM probe needs physical addresses from `/proc/self/pagemap`, so it runs through `sudo -n` (run_all.sh asks for sudo up front); without root, or inside a VM (guest-physical addresses), it is skipped or rejected with a note and the DRAM bank model stays off. run_all.sh also runs `perf_check.py` twice when Linux perf can read the core PMU: after the calibration at the calibration span with `--apply` (walks in flight and the one-set L1 fill-buffer occupancy become candidate `pwc_walkers` / `l1_fills_per_set`, each kept only if it beats the calibrated value on calibration data), and after the validation at the validation span (diagnostic only: fill buffers full, occupancy, walk duration and concurrency for random vs 4096-byte-stride rows on both page sizes). Without perf both steps are skipped and the machine keeps its calibrated values. `validate_machine.py --replay validation_report.json [--set name=value ...]` re-scores the simulator against an earlier report's real times without running probes.

```
cd machine_sim/portable
python3 calibrate_machine.py --out machine_constants.json        # 1) measure the constants of THIS machine (about 1 minute)
python3 build_machine.py --constants machine_constants.json --code           #    the composed architecture as an explicit constructor expression
python3 validate_machine.py --constants machine_constants.json --out validation_report.json     # 2) real time vs simulated time (about 3 minutes; --quick for a short run)
```

Please send back `machine_constants.json` and `validation_report.json` (and the printed summary).

* `calibrate_machine.py` writes every constant with its provenance (os = sysfs/sysconf, measured = a probe, derived) and the method. Not measured, and therefore generic defaults of
  the simulator: prefetcher geometry, page-walk cache size, nested-walk factor (and associativities where sysfs is silent).
* `validate_machine.py` times access patterns on the real machine (`probes.cpp`, one process per case, median of `--reps` = 3, with the spread printed; `NOISY` = spread above 25 %) and replays the
  same patterns in the simulator. `calibration` rows are patterns the constants were derived from (a consistency check, not evidence); `heldout` rows are patterns used for no constant
  (parallelism, 4 KiB vs huge pages, TLB reach, set conflicts, runs under compute, strides). Error = simulated / real - 1.
* To test a structural hypothesis without touching the code: `--set pwc.walkers=8`, `--set pwc.pte_index=FOLDED`, `--set pwc.starts_at=L1`, `--set mmu.virtualization=NESTED`,
  `--set mshrs.hits_consume_entry=true`, `--set l2_assoc=8`, `--set prefetcher.max_stride_bytes=64` (names: `build_machine.py ... --code`, component.attribute).
* Self-checks of the simulator mechanisms (no machine needed): `python3 ../../check_machine_sim.py`.


## Core side, store path, software prefetch (new probes)

`probes.cpp` gained `op`, `iop`, `issue`, `ports`, `branch`, `stream`, `sbuf`, `swpf`, `fault`; `core_calibration.py` (called by `calibrate_machine.py`) measures the direct parameters
(per-class operation throughput and latency, allocation width, load / store ports, mispredict penalty, minor-fault cost) and chooses the rule flags by model selection on calibration tables
(store buffer, write-back, store prefetch, non-temporal stores, software-prefetch level); the plain model is the fallback of each. `core_sim.py` replays the same loops for the selection and for
the validation families `execution ports`, `branch misprediction`, `first touch`, `store streams`, `software prefetch`. See `../COVERAGE.md` for the census-trait map and the known gaps.

## Trace protocol (hw.py correctness, independent of the probe-call front end)

`trace_check.py --probe <build>/probe_machine --constants machine_constants.json [--core N] [--shield] [--governor]` (the same pinning as run_all.sh: the core of the constants, `pinning.pinned`, `Machine.run`; all timings first, traces afterwards) times the array probes (sum, dot, axpy, scale at 1/2 L2, 1/2 effective LLC and 4 x effective LLC),
records the ORDERED memory trace of the same probe with `valgrind --tool=lackey --trace-mem=yes` (true addresses, order, issuing instruction) and replays it through hw.py (`trace_replay.py`).
Both runs use the AVX2 variant (`LOGDS_PROBE_NO_AVX512=1`: valgrind has no AVX-512). Needs valgrind and binutils; `trace_check.json` (and `trace_check_diag.txt`, the loop-finder diagnostic) is the result to send back; the kernel loop is found from the trace itself (no symbols). A disagreement here is hw.py plus the
constants, not the walker or `probecalls.instantiate`. `llc_effective_bytes` (core_calibration) is the knee of the sequential-read bandwidth: a VM's host cache can be larger than the one it reports.

The trace protocol needs a probe binary valgrind can start: a build compiled for the host (icpx `-xHost`, `-march=native`) aborts at start-up under valgrind (it checks CPUID for ADX / AVX-512 and valgrind's virtual CPU lacks them). Use a separate GCC build (`-DCMAKE_CXX_COMPILER=g++ -DLOGDS_MARCH_NATIVE=OFF`) and pass its `probe_machine` as `--probe`; timings and traces then come from that same binary.

Tracer choice: `trace_check.py --tracer dynamorio --drrun <DynamoRIO>/bin64/drrun` (default when a drrun is found: `--drrun`, `$DYNAMORIO_HOME`, PATH) records the ordered trace with DynamoRIO's drmemtrace (`drcachesim -offline`, read back with `-simulator_type view`):
it executes the REAL binary (icpx `-xHost`, AVX-512, no valgrind CPUID limits), so the traced and the timed runs are the same binary at the same vector width. `--tracer valgrind` is the fallback (AVX2 variant of a non-host build).
DynamoRIO: release tarball from https://github.com/DynamoRIO/dynamorio/releases (unpack, no build). The replay of a given trace is deterministic and independent of the tool (sum at L2: 46.4 ns/1024 el from lackey and from drmemtrace).
`perf -e intel_pt` records control flow only (no data addresses), so it cannot give the access order; VTune / perf counters give event totals (a counter check, not a trace).
