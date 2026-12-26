# Do not use this run's verdict on the machine constants

The trace replay it fitted them against had four faults (only the end of the previous call warmed the caches; a rewritten register did not end a dependence chain; vector operands were replayed lane by
lane; only the start of each call was timed). They made replays about 4 x slower than the kernels. Fixed in converge.py; the run of 20261226-021809 replaces this one.
