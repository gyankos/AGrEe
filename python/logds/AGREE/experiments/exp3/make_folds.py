#!/usr/bin/env python3
"""K disjoint folds of a route table BY BASE CASE (prefix before '@' / ':', the rule of tune.cpp base_case: a forward case and all its gradients stay together), so that a model is always scored on cases it never saw.
usage: make_folds.py <table.csv> <out_dir> [--k 4] [--seed 7]
writes <out_dir>/fold_<i>_train.csv, fold_<i>_test.csv (same columns as the table) and fold_<i>_cases.txt (the held-out base cases = the yaml case ids of experiment 3, one per line)."""
import argparse, os, random
import pandas as pd

def base(c): return c.split(':')[0].split('@')[0]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('out'); ap.add_argument('--k', type=int, default=4); ap.add_argument('--seed', type=int, default=7); a = ap.parse_args()
    T = pd.read_csv(a.table, low_memory=False); T['_b'] = T['case'].map(base); B = sorted(T._b.unique()); random.Random(a.seed).shuffle(B); os.makedirs(a.out, exist_ok=True)
    for i in range(a.k):
        te = set(B[i::a.k]); m = T._b.isin(te)
        T[~m].drop(columns='_b').to_csv(f'{a.out}/fold_{i}_train.csv', index=False); T[m].drop(columns='_b').to_csv(f'{a.out}/fold_{i}_test.csv', index=False); open(f'{a.out}/fold_{i}_cases.txt', 'w').write('\n'.join(sorted(te)) + '\n')
        print(f'fold {i}: {len(te)} held-out base cases, {m.sum()} test rows, {(~m).sum()} train rows')

if __name__ == '__main__': main()
