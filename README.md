# logds::AGrEe

This project provides some improvements over state-of-the-art Artificial Intelligence computation engines by ensuring proper support of sparse data for CPU computations.

## Authors 

 * Giacomo Bergami, PhD (2026-)

## Set up

You can download the current repository by invoking the following command:

```bash
git clone --recurse-submodules -j8 https://github.com/gyankos/AGrEe
cd AGrEe
```

This project supports [mise-en-place](https://mise.jdx.dev/) for managing all the dependencies across C++, Python, and Node.js. 

 ```bash
 mise install                  # Installing the node.js and python versions
 mise bootstrap packages apply # This installs the main C++ compiler (MacOS, mainly, or fallback for non-Intel Windows/Linux)
 mise run setup:oneapi         # Installing the Intel compiler for Linux and Windows
 mise run setup:mkl-pip        # Optional: Installing MKL if the Intel compiler is not supported
 mise bootstrap packages apply # Should print 'oneapi' on Linux and Windows
 mise run build                # Installing Python's dependencies and compiling the C++ project
 mise run bindings             # Optionally installing the AGrEe Python module
 ```

If the intel compiler is not supported in your environment, you can replace the build passage with the following

```bash
export LOGDS_TOOLCHAIN=generic   # uses g++-16
```

The browser GUI can be run as follows:

```bash
mise run gui                     # demo model
mise run gui model.agree         # or your own .agree / .yaml file
PORT=9000 mise run gui           # another port
CPU=3 mise run gui               # choose the timing core
SHIELD=1 GOVERNOR=1 mise run gui # quieter timings, needs sudo
```

The hardware fitting experiments (Linux on x86-64) run as one task, which builds its own `BUILD-hw`, runs the probes, validates the simulator, times every probed kernel against its prediction, checks the simulator's cache and TLB misses against [drcachesim](https://dynamorio.org/sec_drcachesim_tools.html) and runs the adaptation loop. Kernels are traced with DynamoRIO, built once from `submodules/dynamorio` into `BUILD-dynamorio`: the real binary at its own vector width, AVX-512 and oneAPI builds included. The adaptation runs in up to four ways and writes `converge/tracer_comparison_*.md` with the errors side by side: with no tracer at all (rules and constants judged by predicted against measured time), with valgrind on the AVX2 kernels, with DynamoRIO on the same ones, and with DynamoRIO at the native width. `HW_TRACERS=none` (or a list) runs some only; each takes 20 to 35 minutes on a 2-core VM.

```bash
mise bootstrap packages apply            # binutils, llvm (llvm-mca), valgrind (second tracer, compared with DynamoRIO)
mise run hw                              # long: leave the computer otherwise idle
HW_QUICK=1 mise run hw                   # shorter, only to check the set-up (about 40 minutes on a 2-core VM, builds excluded)
mise run hw cachecheck converge          # single stages, continuing the newest run
mise run build:dynamorio                 # the tracer alone (mise run hw does it)
CPU=3 SHIELD=1 GOVERNOR=1 mise run hw    # choose and isolate the timing core (sudo)
LOGDS_TOOLCHAIN=generic mise run hw      # GCC even when oneAPI is installed
CC=clang CXX=clang++ LOGDS_TOOLCHAIN=generic mise run hw
```

The `routes` stage (`mise run hw routes` alone) needs no table written by hand. `probegen/record.py` builds a counting copy of the kernels (`probegen/instrument.py` adds a counter to every function, loop and branch arm, in a shadow tree; the sources are not touched), runs every algorithm of `algorithm_entries()` and every planner strategy on its witness grown from 32 KB to 8 MB, and writes `routes/kernel_calls.json` and `routes/route_kernels.json` (algorithm → kernels). The ordinary `tune_routes sized` then times the cases, up to 512 MB where the memory found at the start allows, into `routes/timed.csv`. Code outside the `kernels/` directory is not seen. The audit scripts read the newest `route_kernels.json`, or the one named by `LOGDS_ROUTE_KERNELS`.

After `pair`, the `adapt` stage fits the simulator to the computer on the results already measured, without running or timing anything: it changes the simulator's structure (cache replacement, inclusion of the last level, prefetchers, walkers, queueing ...) and the constants calibration had only fitted, until no change lowers the error; measured constants stay as measured. It then predicts every kernel again: `adapt/first_and_second_run.txt`. The configuration it chose is the `structure` entry of `adapt/machine_constants_refined_*.json`; no source file changes. `mise run adapt` does only this, on the newest results, without `sudo`.

The first stage that times picks one core (`CPU=N`, else the fastest free one), and every later stage and every re-run in the same result folder uses that core (`timing_cpu` in `environment.txt`). What the simulator takes from architecture theory and what each experiment determines is written in [machine_sim/THEORY.md](python/logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/THEORY.md).

`mise run hw` and `mise run gui` always time with the core isolated (`SHIELD=1`) and at the `performance` governor (`GOVERNOR=1`): they ask for the `sudo` password once, at the start, and keep the ticket alive (as `scripts/exp3/run_table.sh`). This needs `sudo` and systemd with cgroup v2 (or the `cpuset` package). To time without them, remove the two variables from the task in `mise.toml`: setting them in the shell has no effect. If a run is killed hard and the system stays confined to fewer cores, `mise run unshield` gives the machine back (a reboot does too).

The probe and the simulator measure the same thing. `ProbeProtocol` in `machine_sim/hw.py` says how a case is timed (two warm-up calls, the fastest of nine trials): `probe_kernel_cost` receives it through `LOGDS_PROBE_*`, and every prediction starts from the caches that warm-up leaves. `pair` reads loop counts, branch outcomes and called functions off a counted run of each case (`probe_counts.py`); the layout of the probe's data still comes from `pair_hw.random_runs`. `converge.py` also tries the source-derived rules `pair_hw.RULES`, keeps those that do not worsen held-out predictions, and names the kernels that stay mispredicted.

It ends by printing the archive to report: `hw_results/hw_<processor>_<date>-<time>.tar.gz`.

The tests can be run as follows:

```bash
mise run test                    # Python tests
mise run test:cpp                # C++ tests
```

