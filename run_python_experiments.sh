#!/usr/bin/env bash
export OMP_NUM_THREADS=1 
export MKL_NUM_THREADS=1 
export OPENBLAS_NUM_THREADS=1 
source pyenv/bin/activate
python scripts/gen_experiments.py --out experiments --suite all
ENGINES=("--engine legacy"
         "--engine auto --cold"
         "--engine auto"
         "--engine auto --sparse-inputs"
         "--engine auto --sparse-inputs --open-gate")

# Evita che il ciclo parta se non ci sono file .yaml (restituendo la stringa letterale "./*.yaml")
shopt -s nullglob

for file in experiments/*.yaml; do
    # Verifica che sia effettivamente un file regolare e non una cartella
    if [ -f "$file" ]; then
        echo "Sto elaborando il file: $file"
        while IFS= read -r linea; do
            nome_file="${file##*/}" 
            solo_nome="${nome_file%.yaml}" # Rimuove l'estensione -> config
	    extra=""; [ "$solo_nome" = einsum ] && extra="--hand --variants none"
	    echo "python python/examples/bench_yaml.py --config $file --case $linea $extra --csv data/newexp/py_${solo_nome}.csv 2>>error.log"
	    taskset -c 0 python python/examples/bench_yaml.py --config $file --case $linea $extra --csv data/newexp/py_${solo_nome}.csv 2>>error.log
	done < <(python python/examples/bench_yaml.py --config $file --list)
    fi
done

# Opzionale: disabilita nullglob per ripristinare il comportamento predefinito
shopt -u nullglob
