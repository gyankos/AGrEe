#!/usr/bin/env python3
"""Command list for the structural route dataset: every applicable route is timed on each query (tune_routes add-eq, one process per query).

The query is fully described by its case name  "eq|<equation>|<spec>;<spec>..."  (spec = S:<dims>:<density> or D:<dims>), so the learner can derive every structural
feature (ranks, extents padded to 8, per-operand density, exact FLOP / nnz / byte counts) from the name alone - no predicted time is ever an input.

Two sources:
  exp    the equations of the three experiments (forward AND the gradient einsums autodiff generates) over a grid of sizes / densities that goes beyond the experiments
  rand   random binary / ternary equations of rank up to 8: random label roles (batch / row / contracted / column), operand order, sparse side, transposed forms

usage: gen_structural_dataset.py OUT.sh TABLE.csv [--seed S] [--n-rand N] [--n-exp N] [--cap-flops F] [--cap-cells C] [--core CPU]
"""
import argparse, math, random, itertools

def numel(dims): return math.prod(dims)

def spec(kind, dims, dens=None):
    d = "x".join(str(x) for x in dims)
    return f"{kind}:{d}" + (f":{dens:.6g}" if kind == "S" else "")

def query(eq, ops):
    """ops = list of (kind, dims, density)"""
    return eq, [spec(k, d, r) for k, d, r in ops]

def flops_of(eq, ops):
    ins, out = eq.split("->"); ins = ins.split(",")
    ext = {}
    for s, (k, d, r) in zip(ins, ops):
        for c, x in zip(s, d): ext[c] = x
    return float(math.prod(ext.values())), ext

def ok(eq, ops, cap_flops, cap_cells=3.0e7, cap_dense=4.0e10):
    f, ext = flops_of(eq, ops)
    out = eq.split("->")[1]
    if math.prod(ext[c] for c in out) > cap_cells: return False
    if any(numel(d) > 3.0e7 for k, d, r in ops): return False
    # sparse-aware work bound: the dense flops scaled by the product of the sparse densities, at least one pass over the operands
    w = f
    for k, d, r in ops:
        if k == "S": w *= max(r, 1e-9)
    return w <= cap_flops and f <= cap_dense

def experiment_queries(rng):
    Q = []
    ns = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    ds = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    B = 8
    for n in ns:
        for d in ds:
            # spmm layer  y[b,h] = x[b,i] W[i,h]   (X sparse input; W dense parameter)
            I, H, Bb = n, 128, 64
            Q.append(query("bi,ih->bh", [("S", (Bb, I), d), ("D", (I, H), None)]))
            Q.append(query("bh,bi->ih", [("D", (Bb, H), None), ("S", (Bb, I), d)]))          # dW = X^T g
            # chain3
            Q.append(query("bi,ih,hk->bk", [("S", (Bb, n), d), ("D", (n, 64), None), ("D", (64, 32), None)]))
            Q.append(query("bk,bi,hk->ih", [("D", (Bb, 32), None), ("S", (Bb, n), d), ("D", (64, 32), None)]))
            # batched sparse x dense and its transposed gradient
            Q.append(query("bik,bkj->bij", [("S", (B, n, 128), d), ("D", (B, 128, 32), None)]))
            Q.append(query("bij,bik->bkj", [("D", (B, n, 32), None), ("S", (B, n, 128), d)]))
    for n in [64, 512, 4096, 16384]:
        for d in [0.01, 0.1, 0.3]:
            Q.append(query("sbx,sby,sbz->s", [("S", (n, 8, 16), d), ("S", (n, 8, 16), d), ("S", (n, 8, 16), d)]))
            Q.append(query("s,sby,sbz,x->sbx", [("D", (n,), None), ("S", (n, 8, 16), d), ("S", (n, 8, 16), d), ("D", (16,), None)]))   # the ones operand of the summed-out label
    # memory block: gate bk (dense or sparse) x prototype P[k,h] (sparse, K prototypes)
    for K in [256, 1024, 4096, 16384, 65536, 131072]:
        for dens in [0.001, 0.01, 0.05]:
            Bb, H = 32, 128
            Q.append(query("bh,kh->bk", [("D", (Bb, H), None), ("S", (K, H), dens)]))
            Q.append(query("bk,kh->bh", [("D", (Bb, K), None), ("S", (K, H), dens)]))
            Q.append(query("bh,bk->kh", [("D", (Bb, H), None), ("D", (Bb, K), None)]))
    return Q

def random_binary(rng):
    """random sparse x dense / sparse x sparse / dense x sparse equation of total rank <= 8 per operand"""
    letters = list("abcdefghijklmnop"); rng.shuffle(letters)
    nb, nm, nk, nn = rng.choice([0, 0, 1, 1, 2, 3]), rng.choice([1, 1, 1, 2, 2, 3]), rng.choice([1, 1, 2, 2, 3]), rng.choice([1, 1, 2, 2, 3])
    while nb + nm + nk > 8 or nb + nk + nn > 8 or nb + nm + nn > 8:
        nm, nk, nn = max(1, nm - 1), max(1, nk - 1), max(1, nn - 1)
    B, M, K, N = (letters[:nb], letters[nb:nb + nm], letters[nb + nm:nb + nm + nk], letters[nb + nm + nk:nb + nm + nk + nn])
    kind = rng.choice(["fwd", "fwd", "transposed", "transposed", "ss"])
    # level of the sparse operand: [B M K] (forward) or [B K M] (transposed: the contracted label comes before the output rows)
    sp = B + (M + K if kind != "transposed" else K + M)
    de = B + K + N
    out = B + M + N
    if kind == "transposed" and rng.random() < 0.5: out = B + N + M
    if rng.random() < 0.3: rng.shuffle(sp)
    if rng.random() < 0.3: rng.shuffle(de)
    return sp, de, out, kind

def ext_for(labels, rng, big):
    return {c: max(2, int(round(math.exp(rng.uniform(math.log(2), math.log(big)))))) for c in labels}

def random_queries(rng, n):
    Q = []
    tries = 0
    while len(Q) < n and tries < n * 50:
        tries += 1
        sp, de, out, kind = random_binary(rng)
        labels = set(sp) | set(de) | set(out)
        # size regime: small extents when the rank is high, so a dense cell count stays bounded
        big = rng.choice([8, 16, 64, 256, 1024, 4096, 16384]) if len(labels) <= 4 else rng.choice([4, 6, 8, 12, 24, 48])
        ext = ext_for(labels, rng, big)
        dens = math.exp(rng.uniform(math.log(2e-4), math.log(0.4)))
        sd = [ext[c] for c in sp]; dd = [ext[c] for c in de]
        if kind == "ss":
            eq = f"{''.join(sp)},{''.join(de)}->{''.join(out)}"
            ops = [("S", sd, dens), ("S", dd, math.exp(rng.uniform(math.log(2e-4), math.log(0.4))))]
        else:
            sparse_first = rng.random() < 0.5
            if sparse_first:
                eq = f"{''.join(sp)},{''.join(de)}->{''.join(out)}"; ops = [("S", sd, dens), ("D", dd, None)]
            else:
                eq = f"{''.join(de)},{''.join(sp)}->{''.join(out)}"; ops = [("D", dd, None), ("S", sd, dens)]
        if ok(eq, ops, 3.0e8): Q.append(query(eq, ops))
    return Q

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_sh"); ap.add_argument("table")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--n-rand", type=int, default=300)
    ap.add_argument("--cap-flops", type=float, default=6.0e8)
    ap.add_argument("--tune", default="/tmp/cfg_avx2/tune_routes"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--bind", default="native,all:pinned,all:fresh", help="operand bindings per query, comma list: native, dense, coo, all (every S/D assignment), letters per operand (e.g. SDS); suffix :fresh charges the per-call conversion, :pinned (default) does not")
    ap.add_argument("--backward", type=int, default=1, help="1: also time the gradient einsum of every operand (phase bwd; a sparse operand's gradient restricted to its pattern)")
    ap.add_argument("--stream", type=int, default=1, help="1: also time the streamed delivery (route stream.auto)")
    ap.add_argument("--wants", default="dense,coo", help="delivery formats timed besides the native one")
    ap.add_argument("--core", type=int, default=0, help="the logical cpu every query is pinned to (the timing core: commons/bench_cores.py)")
    ap.add_argument("--n-exp", type=int, default=-1, help="only so many of the experiment-style queries, drawn with --seed (-1: all)")
    ap.add_argument("--cap-cells", type=float, default=0, help="leave out queries whose dense operands or output together have more cells than this (0: no such limit): a short table of small queries")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cases = [("exp", q) for q in experiment_queries(rng) if ok(q[0], [(s[0], [int(x) for x in s.split(":")[1].split("x")], None if s[0] == "D" else float(s.split(":")[2])) for s in q[1]], a.cap_flops)]
    if a.cap_cells:
        def cells(q):
            ext = {c: int(x) for s, o in zip(q[0].split("->")[0].split(","), q[1]) for c, x in zip(s, o.split(":")[1].split("x"))}
            return sum(numel([ext[c] for c in s]) for s in q[0].replace("->", ",").split(","))
        cases = [c for c in cases if cells(c[1]) <= a.cap_cells]
    if a.n_exp >= 0: cases = [cases[i] for i in sorted(random.Random(a.seed).sample(range(len(cases)), min(a.n_exp, len(cases))))]
    cases += [("rand", q) for q in random_queries(rng, a.n_rand) if not a.cap_cells or cells(q) <= a.cap_cells]
    with open(a.out_sh, "w") as f:
        f.write(f"#!/bin/bash\n# one process per query, pinned to core {a.core}\n")
        for i, (src, (eq, specs)) in enumerate(cases):
            name = "eq|" + eq.replace(",", "+") + "|" + "&".join(specs)   # no commas: the table is a plain CSV
            f.write(f'taskset -c {a.core} timeout 300 {a.tune} add-eq {a.table} "{eq}" {" ".join(specs)} --group {src} --name "{name}" --reps {a.reps} --wants {a.wants} --bind {a.bind} --backward {a.backward} --stream {a.stream} --seed {i + 1} >/dev/null 2>&1 || echo "skipped {i}"\n')
    print(f"{len(cases)} queries ({sum(1 for s, _ in cases if s == 'exp')} experiment-style, {sum(1 for s, _ in cases if s == 'rand')} random)")

if __name__ == "__main__":
    main()
