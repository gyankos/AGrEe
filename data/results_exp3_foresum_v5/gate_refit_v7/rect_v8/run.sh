#!/usr/bin/env bash
export LD_LIBRARY_PATH=/tmp/pt_env/lib; TR=/tmp/cfg_avx2/tune_routes; N=/home/claude/exp/rect
taskset -c 0 $TR measure /tmp/wl_rect $N/rect_new.csv --backward 1 --bind native --stream 1 --threads 1 --isolate 1 --mem-limit-gb 6 --case-timeout 600 --reps 3 > $N/rect.log 2>&1 || echo "rect failed"
echo RECT_DONE
