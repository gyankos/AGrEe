#!/bin/bash
mkdir run13 && cd run13
PY=/home/gyankos/AGREE/pyenv/bin/python SHIELD=1 GOVERNOR=1  ../run_all.sh --build /home/gyankos/AGREE/build_intel2
mkdir ../run14 && cd ../run14
PY=/home/gyankos/AGREE/pyenv/bin/python SHIELD=1 GOVERNOR=1  ../run_all.sh --build /home/gyankos/AGREE/build_intel2
cd ..
for s in run13 run14; do
  python -I ~/AGREE/python/logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/portable/trace_check.py --probe /home/gyankos/AGREE/build_intel2/probe_machine \
      --constants $s/machine_constants.json --shield --governor \
      --kernels 0,1,2,4 --sizes l2,llc,dram --out $s/trace_check.json 2>&1 | tee $s/trace_check.log
done
