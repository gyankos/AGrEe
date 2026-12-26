# The AGrEe editor

A local page over the C++ engine: a program and its graph side by side, the tensors, the compiled graph, runs with a dashboard, the probed machine, the route decision model.

**What to install, for each feature, in C++ and in Python: [DEPENDENCIES.md](DEPENDENCIES.md).**

    cmake --build BUILD --target agree_service probe_machine tune_routes
    scripts/run_gui.sh BUILD model.agree          # or model.yaml, or nothing for the demo; then open http://127.0.0.1:8765

The page is committed built (`web/dist/app.js`). The server is Python's standard library and listens on this computer only. Training the decision model also needs a Python with numpy, pandas, scikit-learn and torch: `PYTHON=/path/python scripts/run_gui.sh …`.

## Which core runs what

The kernels are single-threaded, and a time is only comparable with another one taken on the same quiet core. So the editor times as the experiments do: **one core, one timed job at a time, nothing else on it.**

| What | Where | Threads |
|---|---|---|
| A run (Run button: training or testing) | the timing core | 1 |
| Hardware probes, *Measure the fit* | the timing core | 1 |
| Timing the routes for the decision model (and the gate) | the timing core | 1 |
| Fitting the decision model | the training core, only between measurements | 1 |
| Server, program checks, compiled view, simulator | the remaining cores | – |
| SMT sibling of the timing core | kept idle | – |

**Choosing the core.** `cores.py` calls the project's own selection (`train_models/cost_model/kernel_descriptors/timing_core.py`, which calls `experiments/commons/bench_cores.py`), as `run_pipeline.sh` does. The first that applies:

1. `CPU=n` or `--core n`
2. `$LOGDS_TIMING_CPU`
3. the core chosen last time on this computer (`~/.local/state/agree_editor/timing_core`), so that runs of different days stay comparable
4. the fastest **physical** core, by a spin loop measured on each one; cpu 0 is avoided when there are others, and cores the kernel isolates are preferred

`--core auto` measures again. The choice is exported in `$LOGDS_TIMING_CPU`, so the probes and the training use the same core. The training core is cpu 1, or the first one that is neither the timing core nor its sibling.

**Pinning.** The server moves itself to the remaining cores before it starts anything. A timed job is started with `taskset -c CORE` and `OMP_NUM_THREADS=MKL_NUM_THREADS=1`. The run then reports the cpus it is really allowed on, and the log shows them (`runs on core 3`).

**One at a time.** While a job is timed, another one is refused with the name of the first. Compilers, linkers and other jobs that would disturb a time (the list of `scripts/_busy.sh`) are reported in the log, not refused.

**Quieter still.** `SHIELD=1` isolates the core and its sibling (systemd or cset, needs sudo) and `GOVERNOR=1` sets the performance governor. Both are put in place when a timed job starts and undone when it ends, so the computer is not partitioned while the editor waits.

**Few cores.** With two cores, the browser and the server share the other one. With one, the editor shares it with the runs and says that times are not reliable.

`python cores.py show` prints the choice; `python cores.py run COMMAND …` runs any command the same way, for instance a script that uses the Python module below.

**The route decision is on.** Runs of the editor and of the Python module use the decision model (`engine auto`). The library's own default is `legacy`, which multiplies a sparse input as a dense one; `LOGDS_EINSUM=legacy` or `auto` in the environment overrides both, also for `main --config`.

**Times shown.** After a run, the header and the log give the median time of a step, without the first one (it also compiles the graph and decides the routes) and without what the page asks for between steps.

## Hardware tab: from the probes to the routes

1. *Run the probes* measures this computer's constants, *Measure the fit* compares the simulated machine with access patterns the probes did not use, *Refine* changes a constant and compares again.
2. *In the route decision* shows which values of these constants the C++ decision reads, next to those of its own file (`config/machine.conf`), and what each one decides. *Runs use these values* writes a **copy** of that file with the ticked ones and gives it to the runs (`$LOGDS_MACHINE`). `config/machine.conf` is never changed.
3. After the next run, the log and the Compiled graph tab list the routes, and mark those that changed since the run before.

A route depends on one of these constants only, the size of the last-level cache: `llc_cells` (planner, and an input of the cost models) and `plan.l3_bytes` (plan search; absent from a file, it keeps the 16 MiB its coefficients were fitted with). The other values are copied but no route reads them. The shipped models were fitted with the cache size the system reports, so a refined value is proposed, a merely probed one is not; with a different value, train the decision model again.

Outside the page: `python route_machine.py machine_constants.json --out refined.conf`, then `LOGDS_MACHINE=refined.conf`.

### Kernels: predicted against measured

Below the fit, *Time the kernels* runs the cases of `probe_kernel_cost` (a target of the CMake build), derives a probe program of each kernel from its C++ source (`extract.py`, `lowering.py`) and
prices it twice: on the simulated machine (`hw.py`) and from the probe tables alone (`pricer.py`). Nothing is fitted to the timings. *quick* takes three cases of each kernel instead of all 152.
*Predict again* and *Open timings…* keep the measured times and redo only the predictions, so that a refined constant, or a change to the model, is judged on the same measurements.
*Save log / JSON / CSV* export every case: measured and predicted times, the cycles of every loop, the constants used and what the program of the kernel leaves out. The same without the page:

    python -I train_models/cost_model/kernel_descriptors/pair_hw.py --probe BUILD/probe_kernel_cost --constants machine_constants.json --out DIR [--quick] [--measured DIR/pairing.json]

Compare on this computer's constants (*Run the probes* first): the example constants are of another one. The Python that runs it needs `tree_sitter` and `tree_sitter_cpp` (`--python`).

### Adapt until converged

*Adapt until converged* (needs valgrind and binutils) adapts the two sides of that prediction against the memory trace of the real kernel, so that one cannot hide the other's error:

| Side | What may change | Judged by | Never by |
|---|---|---|---|
| extraction | general lowering rules: registers held in local arrays are not memory; non-innermost loops count; rows picked through an index array start at random | load bytes, store bytes and floating-point instructions of the program against the trace's (the third rule, which moves no count, by the program against the replayed trace) | measured time |
| machine | constants of the simulator, each within a third to three times its probed value | the trace replayed in `hw.py` against the measured time, on half of the cases | the probe programs |

Both sides only accept a strict improvement, so it ends. The selected rules are used by later predictions only if the program's error against the measured times does not rise (held-out cases and all cases). Two guards reject the moved constants: a rise of the error on the other half of the cases, and a rise of the error on the microbenchmark patterns of *Measure the fit*.
Traces, timings and constants are AVX2, the widest valgrind executes: the loop calibrates the computer for AVX2 first when the constants are of another width. Only cases with at most 2 MiB of arrays are traced, so
main-memory behaviour is **not** adapted. It takes tens of minutes. *Use the adapted constants* loads the result into the tab, and later predictions use the selected rules when they were adopted. Without the page:

    python -I train_models/cost_model/kernel_descriptors/converge.py --probe BUILD/probe_kernel_cost --out DIR [--constants machine_constants.json] [--quick]

**How a trace is replayed.** The whole previous call first leaves its lines in the simulated caches and TLBs, in order of last use. Then windows spread over the whole call are timed (every instruction of
short calls). A dependence chain ends when its register is written afresh, and the lanes valgrind reports for one vector operand are one load.

**What one full run gave** (`kernel_descriptors/results/converge_*avx2_20261226-021809`, a 2-core AVX-512 virtual machine, 30 cases of 8 kernels, 22 minutes):

* With the probed constants and nothing adapted, the replayed traces take a median 0.93 x the measured time; median error 17%, 29 of 30 cases within 2 x.
* Adapting the constants brought the held-out replay error (mean |log|) from 0.24 to 0.13 but raised the error on the microbenchmark patterns from 9% to 26%: rejected.
* The extraction rules agree better with the traces' counts and predict worse (median error 35% to 42%): not adopted.

So the simulator follows a kernel's real trace fairly well; the larger error is in how the probe programs describe the kernels. (An earlier run, `..._20261226-002412`, had a faulty replay: see its `INVALID.md`.)

## The layout the machine starts from

`machine_sim/portable/layout.py` (run by the calibration, stored under `layout` in the constants file) records what the OS says (caches, which CPUs share them, SMT, NUMA, whether a hypervisor is underneath) and,
when `llvm-mca` is installed, which execution ports LLVM's model of this CPU gives each operation class. `hw.py` then makes classes that name the same port wait for each other. **Probes overrule both**: a measured
cache size replaces the reported one (the virtual machine above reports a 260 MiB last-level cache; 11 MiB behaves as one), and a class whose ports would make it slower than measured is left out (FMA at
AVX-512 there: the table allows 1.0 cycles per operation, the probe measured 0.61). The port limits changed none of the 152 predictions of the baseline pairing: the existing per-class limits were already tighter.
Scalar integer and branch instructions are not in the port model. To add a layout to older constants: `python -I machine_sim/portable/layout.py --constants FILE`.

Every export (constants, validation report, pairing and adaptation logs) is named `<what>_<processor>_<vector width>_<date>-<time the run started>.<ext>`; the duration of a run is written inside.

## Decision model tab: training it

*Train* runs `train_models/agree_pipeline.py`, the project's checkpointed pipeline:

1. measures the machine constants, draws the queries and times every applicable route on each, one process per query (skipped with a route table measured earlier, a CSV of `tune_routes`);
2. holds out a quarter of the queries, by base case, fits every model on the rest and scores it on them: the table under the steps;
3. fits the models again on the whole table: cost models, experts, forward and backward students, gateways, and with *also the gate* the gate.

| Size | Queries | Settings |
|---|---|---|
| small | about 100, small tensors | 2 repetitions, native bindings; about 6 minutes of measuring on a 2-core virtual machine |
| medium | about 350 | 3 repetitions, native bindings |
| full | about 780 | the pipeline's defaults: 5 repetitions, every binding; hours |

A small table shows that the pipeline works; it is not enough for a model to rely on. The scores tell: compare *Student, then experts*, which is what runs use, with *Always the same route* on the same cases.

The training goes on when the page is closed, and is there when it is opened again. It stops with the server or with *Stop*. The same training started again continues where it was. Everything is in `~/.local/state/agree_editor/decision/NAME/`: `log.txt`, `c_data/table.csv`, `h_heldout/metrics.json`, and `d_train/` with the models and `deploy.env`.

When it ends, the tab shows the fitted model and the runs use it; *Runs use* goes back to the built-in one. Elsewhere: `source d_train/deploy.env`.

## Program editor

`a / b` is drawn as a fraction, and cells written in the program (`gradless C [1,h] := [0, 2.5, 0]`, rows separated by `;`) as a matrix; the text appears when the cursor is on it. LaTeX is accepted as input: `\frac{a}{b}`, `\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}` and names such as `\sum` become the notation of the language, which is described in `language/NOTATION.md`.

## Models from Python and from C++

One model is used the same way in both languages (`python/logds/AGREE/pipeline/model.py` binds `include/logds/AGREE/pipeline/model.hpp`):

```python
from logds import AGREE as agree
m = agree.load("model.agree", checkpoint_folder="run1", lr=0.05)    # hyperparameters; h=4 only for a size no tensor has
agree.ide_on_browser(m, ip="127.0.0.1", port=8765).url              # optional: the dashboard, live
m.hyperparameters["AdamW"]["lr"] = 0.01                             # optimizers by name, "training", "loop", losses
trained = m.fit(X=x, target=y)                                      # continues from run1 when it holds a checkpoint
trained.save_weights("weights.yaml")
trained = m.load_weights("weights.yaml")                            # checked against the model
w = trained.weights["W"]
y = trained(X=x)["y"]
```

```cpp
#include "logds/AGREE/pipeline/model.hpp"      // link logds_lang
namespace pl = logds::AGREE::pipeline;
auto m = pl::load("model.agree", {.checkpoint_folder = "run1"});
auto ide = pl::ide_on_browser(m, "127.0.0.1", 8765);
m.hyperparameters["AdamW"]["lr"] = 0.01;
auto trained = m.fit({{"X", pl::dense({32, 4}, cells)}, {"target", pl::load_tensor("y.npy")}});
trained.save_weights("weights.yaml");
auto again = m.load_weights("weights.yaml");
const auto& w = trained.weights["W"];
auto y = trained({{"X", pl::sparse({32, 4}, coords, values)}})["y"];
```

- **Tensors** are the std backend's `Tensor<NdVec>`, dense or sparse; a sparse one is not made dense on the way in. In Python a NumPy array, a SciPy sparse matrix or a .npy / .csv path is accepted too.
- **Named sizes** (`h` in `X [N,h]` and `W [h,1]`) are bound from the loaded tensors by the engine's compliance rule.
- **Live view**: the server ends with the process that started it (`ide.wait()` keeps it). Browsers refuse ports 6665-6669 and a few others, so these are rejected. From another machine (`ip="0.0.0.0"`) only the dashboard is served.
- **Ctrl-C** during `fit` ends the training in order, with the checkpoint written.

**Sparse tensors** stay sparse wherever they are given: inputs, sequences, initial states, targets, parameters, weights files and checkpoints hold them as COO. A dense copy is made only by an operator that cannot read a COO. A parameter given as a sparse tensor has a fixed mask: its stored cells are trained, the others stay zero.

**How it runs** is chosen at load, `agree.load(path, engine='auto' | 'legacy', jit=True | False)` in Python and `load(path, {.engine = "auto", .jit = true})` in C++, and can be changed later in `hyperparameters['training']`. `auto` is the learned route decision; an operation's own `engine` parameter wins.

## Files

`server.py` page and jobs · `cores.py` the timing core · `training.py` training of the decision model · `route_machine.py` constants → route decision · `machine_service.py`, `export_machine.py` the simulated machine · `export_decision.py` the decision model as a graph · `web/` the page (`build.sh` bundles it) · `language/` grammar and notation. The C++ side is `src/language/`.

Tests: `python web/test_app.py BUILD/agree_service`, `node web/test_maths.mjs`, `node web/test_completion.mjs catalog.json`, `python -m logds.AGREE.tests.test_model`.
