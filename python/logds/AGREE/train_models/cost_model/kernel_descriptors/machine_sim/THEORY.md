# What the simulator assumes, and which experiment measures each unknown

The mechanisms come from architecture theory and hold for any out-of-order core with write-back caches and paged memory. What differs between processors is a
number or a capacity, and each one is read from an experiment in which that resource is the only thing that limits. Kernel times are never used to choose a
mechanism or to set a number that such an experiment can measure.

Reading: Hennessy and Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed. (HP); González, Latorre and Magklis, *Processor
Microarchitecture: An Implementation Perspective* (GLM); Drepper, *What Every Programmer Should Know About Memory* (UD); Nagarajan, Sorin, Hill and Wood,
*A Primer on Memory Consistency and Cache Coherence*, 2nd ed. (NSHW).

## 0. The object that is measured

A time is a property of code **and** data placement. The probe must place its data as the library does (64-byte aligned, huge pages under the same switch), run on
one core chosen once per campaign, and follow one timing protocol (`ProbeProtocol`). Otherwise the simulator is fitted to costs the library never pays.

## 1. Accesses and cache lines (UD 6, HP app. A)

The cache moves whole lines. An access of `s` bytes at address `a` with line size `ℓ` touches `n = ⌊(a mod ℓ + s − 1)/ℓ⌋ + 1` lines. With `n = 2` (a split
access) it needs two tag lookups and two port slots, and may miss twice. **Model:** an access occupies `n` slots of its load or store port and makes `n` line
requests. No parameter.

## 2. Stores (HP app. B and 2.3, UD 3.3, NSHW ch. 2 and 6)

In a write-back, write-allocate cache a store that misses first reads the line (with ownership), and the dirty line is written one level down when it is
evicted. A stream that only writes therefore moves each line **twice** across every boundary below the level that holds it. **Model:** always on, at every
boundary, through the same bandwidth as fills. It was a flag fitted on DRAM streams; a fit can switch off an architectural fact when something else absorbs the
error.

**Unknown:** bytes per cycle each level delivers (measured). **Open:** some cores skip the read when a whole line is overwritten. The experiment that would
decide it is write bandwidth against read bandwidth at each level; it is not written yet.

## 3. Branches (HP 3.3 and 3.9, GLM 3)

A wrong prediction is found when the branch's inputs arrive; the front end then restarts. Cost per branch = `rate × penalty`.

* **Penalty:** measured, as the time of a loop on random bits minus the same loop on sorted bits, divided by the 0.5 mispredictions per element. Each arm of the
  probe's branch must be code the compiler cannot turn into a conditional move, or the result is zero.
* **Rate:** a property of the data, taken from the case. A test true for a share `p` of independent elements is mispredicted about `min(p, 1 − p)` of the time.
* **Open:** the exit of a short loop is mispredicted when its trip count exceeds what the predictor's history can count (HP 3.3, loop predictors). Not modelled:
  the programs carry total trips, not trips per entry. Experiment: sweep the trip count and find where the time per entry jumps.

## 4. Address translation (HP app. B and L, UD 4)

A TLB miss starts a hardware page walk, a chain of memory reads. A core has `W` walkers, so at most `W` walks proceed together, and a load cannot start before
its translation is known.

**Unknown:** `W`. **Experiment:** `k` independent pointer chains that read one line per page over many more pages than the TLB holds, while the lines
themselves stay in cache, so that walking is the only slow step. With one chain a step costs `d + w` (data latency `d`, measured by the same chains on packed
lines, plus walk `w`). As `k` grows the time per step falls until the walkers are all busy, at `w / W`. Hence `W = w / t_min`.

Fitting `W` to chains that also miss to DRAM does not identify it: fill-buffer and DRAM limits produce the same curve, and the fitted value moved between runs.

## 5. Work around the inner loop (GLM 6 and 7)

The statements of an outer loop (horizontal sums, result stores, offset loads) execute once per row and are part of the program whenever they do work. Local
arrays of vectors indexed by constants live in registers and make no memory traffic. Both follow from the source, so neither is a rule to be selected by a fit.

## 6. Outstanding misses (GLM 2.3, HP 2.3)

A non-blocking cache keeps a miss in an MSHR until its line returns. With `M` entries, at most `M` misses overlap. **Unknown:** `M` (chains that miss on huge
pages, so that walks do not interfere).

## 7. What one call finds in the cache

After the warm-up calls, the lines one call touches are resident at the smallest level that holds them all. This is computed from the access patterns, with a
0.9 capacity margin for conflicts. The margin is an assumption, not a measurement.

## Not covered

Instruction fetch and the decoded-instruction cache, frequency changes under wide vector instructions, replacement behaviour near a level's capacity, and
sharing between cores.
