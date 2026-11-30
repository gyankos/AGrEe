#!/usr/bin/env bash
# _busy.sh - sourced by the timing scripts: prints the processes that must not run during a timed session (build, linker, valgrind, a second fit / simulation job) and returns 1 if there are any.
# Matches the process NAME (comm) or a python script name, never the whole command line (a shell that merely mentions "make" is not a build).
timing_busy() {
    local self=$$ out
    out=$(ps -eo pid=,comm=,args= | awk -v self="$self" '
        $2 ~ /^(make|gmake|ninja|cmake|cc1plus|cc1|ld|ld\.bfd|ld\.lld|ld\.gold|collect2|valgrind|callgrind|memcheck|g\+\+|c\+\+|clang|clang\+\+)$/ {print substr($0,1,160)}
        $2 ~ /^python/ && $0 ~ /(fit_|train_|probegen|calibrate|hw\.py|trace_check|bench_cores)/ && $0 !~ /fit_plan_coeffs\.py/ {print substr($0,1,160)}')
    [ -z "$out" ] && return 0
    echo "$out"; return 1
}
