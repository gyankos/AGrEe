#!/usr/bin/env python3
"""The remaining workloads of the sweep (the ones of bench_coo, generalised in tensor RANK), written to <dir>/manifest2.csv + operand files:
  batched   A[b..,p,q] B[b..,q,z] -> [b..,p,z]      A sparse rank r=3..7 (r-2 batch labels), B dense           ("bij,bjk->bik" at r=3)
  chain3    A[a..,k] P1[k,y] P2[y,z] -> [a..,z]     A sparse rank r=2..7, two dense factors                   ("bi,ia,ac->bc" at r=2)
  star      X1[s,e..,a] X2[s,e..,b] X3[s,e..,c] -> s   three sparse rank-r tensors, r-2 shared contracted labels ("sa,sb,sc->s" at r=2)
  triangle  A[i,j,e..] B[j,k,e..] C[k,i,e..] -> scalar  three sparse rank-r tensors, r-2 shared labels         ("ij,jk,ki->" at r=2)
  outer2    A[a..] B[c..] -> [a..,c..]              two sparse rank-q tensors (output rank 2q = 2,4,6)        ("ab,cd->abcd" at q=2)
(matmul "bi,ij->bj" is ttm at rank 2 in manifest.csv.) Every manifest row: case, family, eq, rank, n, numel, density, nnz, R, roles (S sparse / D dense per operand), delivery (dense|sparse),
and a sampled double-precision reference <case>.ref.{cells,val,mag}.npy (100 cells; cells = flat output index) shared by the C++ and Python runs.
Usage: gen_workloads.py <dir> [--max-nnz 1e7] [--R 16]"""
import sys, os, csv, zlib, argparse, numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from tqdm import tqdm

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--max-nnz', type=float, default=1e7); ap.add_argument('--R', type=int, default=16); ap.add_argument('--seed', type=int, default=20261103)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
LET = 'abcdefghijklmnop'
DENS = [1e-4,1e-3,1e-2,1e-1,0.2,0.4,0.5]
NUMELS = {'batched': [5,1e1,5e1,1e2,5e2,1e3,5e3,1e4,5e4,1e5,5e5,1e6,5e6,1e7,5e7,1e8], 'chain3': [5,1e1,5e1,1e2,5e2,1e3,5e3,1e4,5e4,1e5,5e5,1e6,5e6,1e7,5e7,1e8], 'star': [5,1e1,5e1,1e2,5e2,1e3,5e3,1e4,5e4,1e5,5e5,1e6,5e6,1e7,5e7,1e8], 'triangle': [5,1e1,5e1,1e2,5e2,1e3,5e3,1e4,5e4,1e5,5e5,1e6,5e6,1e7,5e7,1e8], 'outer2': [5,1e1,5e1,1e2,5e2,1e3,5e3,1e4,5e4,1e5,5e5,1e6,5e6,1e7,5e7,1e8]}
RANKS = {'batched': range(2,8), 'chain3': range(2,8), 'star': range(2,8), 'triangle': range(2,8), 'outer2': range(2,8)}
def sample_keys(rng, numel, nnz):
    if nnz > numel // 3:
        keys = []
        for lo in range(0, numel, 1 << 24):
            hi = min(numel, lo + (1 << 24)); keys.append(np.nonzero(rng.random(hi - lo) < nnz / numel)[0].astype(np.int64) + lo)
        return np.concatenate(keys)
    k = np.unique(rng.integers(0, numel, int(nnz * 1.05) + 16, dtype=np.int64))
    while len(k) < nnz: k = np.unique(np.concatenate([k, rng.integers(0, numel, int(nnz) - len(k) + 16, dtype=np.int64)]))
    rng.shuffle(k); return np.sort(k[:nnz])
def sparse(rng, name, k, dims, d):
    numel = int(np.prod(dims)); nnz = max(8, int(round(d * numel))); keys = sample_keys(rng, numel, nnz); vals = rng.uniform(-1, 1, len(keys)).astype(np.float32)
    p = os.path.join(a.out, f'{name}.o{k}')
    np.save(p + '.dims.npy', np.array(dims, dtype=np.int64)); np.save(p + '.keys.npy', keys); np.save(p + '.vals.npy', vals); return keys, vals
def dense(rng, name, k, dims):
    x = rng.uniform(-1, 1, dims).astype(np.float32); np.save(os.path.join(a.out, f'{name}.o{k}.npy'), x); return x
def save_ref(name, cells, val, mag):
<<<<<<< HEAD
    for nm, x, dt in (('cells', cells, np.int64), ('val', val, np.float64), ('mag', mag, np.float64)):
        np.save(os.path.join(a.out, f'{name}.ref.{nm}.npy'), np.asarray(x, dtype=dt))
rows = []
seen = set()   # several NUMELS targets can round to the same n: one case per name
def add(**r):
    rows.append(r)
    #print(r['case'], r['nnz'], flush=True)


def generate_dataset(fam, r, tn, d, n, numel, nnz, name, rng, R):
    eq = None
    roles = None
    deliv = None
    b = None
    w = None
    if fam == 'batched':
        dims = [n] * r;
        keys, vals = sparse(rng, name, 0, dims, d);
        B = dense(rng, name, 1, dims[:-2] + [n, R]).astype(np.float64)
        bl = LET[:r - 2];
        eq = f"{bl}pq,{bl}qz->{bl}pz";
        roles = 'SD';
        deliv = 'dense';
        per = n * n
        cells, val, mag = [], [], [];
        g = np.random.default_rng(5)
        for s in range(100):
            pre = int(keys[g.integers(len(keys))] // n) if s % 2 == 0 else int(g.integers(numel // n));
            z = int(g.integers(R));
            b = pre // n
            lo, hi = np.searchsorted(keys, pre * n), np.searchsorted(keys, (pre + 1) * n);
            q = keys[lo:hi] - pre * n
            t = vals[lo:hi].astype(np.float64) * B.reshape(-1, n, R)[b, q, z];
            cells.append(pre * R + z);
            val.append(t.sum());
            mag.append(np.abs(t).sum())
    elif fam == 'chain3':
        dims = [n] * r;
        keys, vals = sparse(rng, name, 0, dims, d);
        P1 = dense(rng, name, 1, [n, R]);
        P2 = dense(rng, name, 2, [R, R])
        lab = LET[:r];
        eq = f"{lab},{lab[-1]}y,yz->{lab[:-1]}z";
        roles = 'SDD';
        deliv = 'dense'
        cells, val, mag = [], [], [];
        g = np.random.default_rng(5)
        for s in range(100):
            pre = int(keys[g.integers(len(keys))] // n) if s % 2 == 0 else int(g.integers(numel // n));
            z = int(g.integers(R))
            lo, hi = np.searchsorted(keys, pre * n), np.searchsorted(keys, (pre + 1) * n);
            q = keys[lo:hi] - pre * n
            w = P1.astype(np.float64)[q] @ P2.astype(np.float64)[:, z];
            t = vals[lo:hi].astype(np.float64) * w;
            cells.append(pre * R + z);
            val.append(t.sum());
            mag.append(np.abs(t).sum())
    elif fam == 'star':
        dims = [n] * r;
        ks = [];
        vs = []
        for k in range(3): kk, vv = sparse(rng, name, k, dims, d); ks.append(kk); vs.append(vv)
        E = LET[1:r - 1];
        lab = lambda c: 's' + E + c;
        eq = f"{lab('x')},{lab('y')},{lab('z')}->s";
        roles = 'SSS';
        deliv = 'dense'  # private labels x,y,z can never collide with the shared ones (E)
        per = numel // n;
        cells, val, mag = [], [], [];
        g = np.random.default_rng(5)
        for s in range(100):
            sv = int(ks[0][g.integers(len(ks[0]))] // per) if s % 2 == 0 else int(g.integers(n));
            sums = []
            for k in range(3):
                lo, hi = np.searchsorted(ks[k], sv * per), np.searchsorted(ks[k], (sv + 1) * per);
                e = (ks[k][lo:hi] - sv * per) // n
                sums.append((np.bincount(e, weights=vs[k][lo:hi].astype(np.float64), minlength=per // n),
                             np.bincount(e, weights=np.abs(vs[k][lo:hi]).astype(np.float64), minlength=per // n)))
            t = sums[0][0] * sums[1][0] * sums[2][0];
            m = sums[0][1] * sums[1][1] * sums[2][1];
            cells.append(sv);
            val.append(t.sum());
            mag.append(m.sum())
    elif fam == 'triangle':
        import scipy.sparse as sps
        dims = [n] * r;
        ks = [];
        vs = []
        for k in range(3): kk, vv = sparse(rng, name, k, dims, d); ks.append(kk); vs.append(vv)
        E = LET[2:r];
        eq = f"ij{E},jk{E},ki{E}->";
        roles = 'SSS';
        deliv = 'dense';
        ne = n ** (r - 2)

        def bd(k, tr, absv=False):  # block-diagonal over the shared labels: row = e*n + (i or j...), col likewise
            e = ks[k] % ne;
            ij = ks[k] // ne;
            i = ij // n;
            j = ij % n;
            v = np.abs(vs[k]) if absv else vs[k]
            return sps.csr_matrix((v.astype(np.float64), ((e * n + (j if tr else i)), (e * n + (i if tr else j)))),
                                  shape=(ne * n, ne * n))

        # keys layout is row-major over (i, j, e..): key = (i*n + j) * ne + e
        def tot(absv):
            A_, B_, C_ = bd(0, False, absv), bd(1, False, absv), bd(2, True, absv);
            return float((A_ @ B_).multiply(C_).sum())

        cells, val, mag = [0], [tot(False)], [tot(True)]
    else:  # outer2
        q = r;
        dims = [n] * q;
        nu = n ** q;
        ka, va = sparse(rng, name, 0, dims, d);
        kb, vb = sparse(rng, name, 1, dims, d)
        lab = LET[:q];
        lab2 = LET[q:2 * q];
        eq = f"{lab},{lab2}->{lab}{lab2}";
        roles = 'SS';
        deliv = 'sparse';
        numel = nu
        cells, val, mag = [], [], [];
        g = np.random.default_rng(5)
        for s in range(100):
            if s % 2 == 0:
                i, j = int(g.integers(len(ka))), int(g.integers(len(kb))); c = int(ka[i]) * nu + int(kb[j]); t = float(
                    va[i]) * float(vb[j])
            else:
                x, y = int(g.integers(nu)), int(g.integers(nu)); c = x * nu + y; ia = np.searchsorted(ka,
                                                                                                      x); ib = np.searchsorted(
                    kb, y); t = (float(va[ia]) * float(vb[ib])) if (
                            ia < len(ka) and ka[ia] == x and ib < len(kb) and kb[ib] == y) else 0.0
            cells.append(c);
            val.append(t);
            mag.append(abs(t))
    save_ref(name, cells, val, mag)
    return eq, roles, deliv, b, w


def task(args):
    fam, r, tn, d, n, numel, nnz, name, rng, R = args
    eq, roles, deliv, b, w = generate_dataset(fam, r, tn, d, n, numel, nnz, name, rng, R)
    return {"case": name, "family": fam, "eq": eq, "rank": r, "n": n, "numel": numel, "density": d, "nnz": nnz, "R": R,
            "roles": roles, "delivery": deliv}

tasks = []

=======
    for nm, x, dt in (('cells', cells, np.int64), ('val', val, np.float64), ('mag', mag, np.float64)): np.save(os.path.join(a.out, f'{name}.ref.{nm}.npy'), np.asarray(x, dtype=dt))
rows = []; seen = set()   # several NUMELS targets can round to the same n: one case per name
def add(**r): rows.append(r); print(r['case'], r['nnz'], flush=True)
>>>>>>> 601f1446f74e2a183c633442777f5862b3c0d87d
for fam in RANKS:
    for r in RANKS[fam]:
        for tn in NUMELS[fam]:
            for d in DENS:
                n = max(2, round(tn ** (1.0 / r)))
                numel = n ** r
                nnz = max(8, int(round(d * numel)))
                if nnz > a.max_nnz or nnz > numel: continue
                if fam == 'triangle' and numel > 1e6 and d > 0.01: continue    # the A@B intermediate of the Python reference would not fit
                if fam == 'outer2' and (nnz * nnz > 5e7): continue
                if fam == 'star' and d >= 0.5 and numel > 1e6: continue
                name = f"{fam}_r{r}_n{n}_d{d:g}"
<<<<<<< HEAD
                if name in seen:
                    continue
                seen.add(name)
                rng = np.random.default_rng(a.seed + zlib.crc32(name.encode()) % (1 << 20))
                R = a.R
                tasks.append((fam, r, tn, d, n, numel, nnz, name, rng, R))

if not tasks:
    sys.exit('no case generated: check DENS (densities in (0, 1]), NUMELS, RANKS and --max-nnz')

=======
                if name in seen: continue
                seen.add(name); rng = np.random.default_rng(a.seed + zlib.crc32(name.encode()) % (1 << 20)); R = a.R
                if fam == 'batched':
                    dims = [n] * r; keys, vals = sparse(rng, name, 0, dims, d); B = dense(rng, name, 1, dims[:-2] + [n, R]).astype(np.float64)
                    bl = LET[:r - 2]; eq = f"{bl}pq,{bl}qz->{bl}pz"; roles = 'SD'; deliv = 'dense'; per = n * n
                    cells, val, mag = [], [], []; g = np.random.default_rng(5)
                    for s in range(100):
                        pre = int(keys[g.integers(len(keys))] // n) if s % 2 == 0 else int(g.integers(numel // n)); z = int(g.integers(R)); b = pre // n
                        lo, hi = np.searchsorted(keys, pre * n), np.searchsorted(keys, (pre + 1) * n); q = keys[lo:hi] - pre * n
                        t = vals[lo:hi].astype(np.float64) * B.reshape(-1, n, R)[b, q, z]; cells.append(pre * R + z); val.append(t.sum()); mag.append(np.abs(t).sum())
                elif fam == 'chain3':
                    dims = [n] * r; keys, vals = sparse(rng, name, 0, dims, d); P1 = dense(rng, name, 1, [n, R]); P2 = dense(rng, name, 2, [R, R])
                    lab = LET[:r]; eq = f"{lab},{lab[-1]}y,yz->{lab[:-1]}z"; roles = 'SDD'; deliv = 'dense'
                    cells, val, mag = [], [], []; g = np.random.default_rng(5)
                    for s in range(100):
                        pre = int(keys[g.integers(len(keys))] // n) if s % 2 == 0 else int(g.integers(numel // n)); z = int(g.integers(R))
                        lo, hi = np.searchsorted(keys, pre * n), np.searchsorted(keys, (pre + 1) * n); q = keys[lo:hi] - pre * n
                        w = P1.astype(np.float64)[q] @ P2.astype(np.float64)[:, z]; t = vals[lo:hi].astype(np.float64) * w; cells.append(pre * R + z); val.append(t.sum()); mag.append(np.abs(t).sum())
                elif fam == 'star':
                    dims = [n] * r; ks = []; vs = []
                    for k in range(3): kk, vv = sparse(rng, name, k, dims, d); ks.append(kk); vs.append(vv)
                    E = LET[1:r - 1]; lab = lambda c: 's' + E + c; eq = f"{lab('x')},{lab('y')},{lab('z')}->s"; roles = 'SSS'; deliv = 'dense'   # private labels x,y,z can never collide with the shared ones (E)
                    per = numel // n; cells, val, mag = [], [], []; g = np.random.default_rng(5)
                    for s in range(100):
                        sv = int(ks[0][g.integers(len(ks[0]))] // per) if s % 2 == 0 else int(g.integers(n)); sums = []
                        for k in range(3):
                            lo, hi = np.searchsorted(ks[k], sv * per), np.searchsorted(ks[k], (sv + 1) * per); e = (ks[k][lo:hi] - sv * per) // n
                            sums.append((np.bincount(e, weights=vs[k][lo:hi].astype(np.float64), minlength=per // n), np.bincount(e, weights=np.abs(vs[k][lo:hi]).astype(np.float64), minlength=per // n)))
                        t = sums[0][0] * sums[1][0] * sums[2][0]; m = sums[0][1] * sums[1][1] * sums[2][1]; cells.append(sv); val.append(t.sum()); mag.append(m.sum())
                elif fam == 'triangle':
                    import scipy.sparse as sps
                    dims = [n] * r; ks = []; vs = []
                    for k in range(3): kk, vv = sparse(rng, name, k, dims, d); ks.append(kk); vs.append(vv)
                    E = LET[2:r]; eq = f"ij{E},jk{E},ki{E}->"; roles = 'SSS'; deliv = 'dense'; ne = n ** (r - 2)
                    def bd(k, tr, absv=False):   # block-diagonal over the shared labels: row = e*n + (i or j...), col likewise
                        e = ks[k] % ne; ij = ks[k] // ne; i = ij // n; j = ij % n; v = np.abs(vs[k]) if absv else vs[k]
                        return sps.csr_matrix((v.astype(np.float64), ((e * n + (j if tr else i)), (e * n + (i if tr else j)))), shape=(ne * n, ne * n))
                    # keys layout is row-major over (i, j, e..): key = (i*n + j) * ne + e
                    def tot(absv):
                        A_, B_, C_ = bd(0, False, absv), bd(1, False, absv), bd(2, True, absv); return float((A_ @ B_).multiply(C_).sum())
                    cells, val, mag = [0], [tot(False)], [tot(True)]
                else:   # outer2
                    q = r; dims = [n] * q; nu = n ** q; ka, va = sparse(rng, name, 0, dims, d); kb, vb = sparse(rng, name, 1, dims, d)
                    lab = LET[:q]; lab2 = LET[q:2 * q]; eq = f"{lab},{lab2}->{lab}{lab2}"; roles = 'SS'; deliv = 'sparse'; numel = nu
                    cells, val, mag = [], [], []; g = np.random.default_rng(5)
                    for s in range(100):
                        if s % 2 == 0: i, j = int(g.integers(len(ka))), int(g.integers(len(kb))); c = int(ka[i]) * nu + int(kb[j]); t = float(va[i]) * float(vb[j])
                        else: x, y = int(g.integers(nu)), int(g.integers(nu)); c = x * nu + y; ia = np.searchsorted(ka, x); ib = np.searchsorted(kb, y); t = (float(va[ia]) * float(vb[ib])) if (ia < len(ka) and ka[ia] == x and ib < len(kb) and kb[ib] == y) else 0.0
                        cells.append(c); val.append(t); mag.append(abs(t))
                save_ref(name, cells, val, mag)
                add(case=name, family=fam, eq=eq, rank=r, n=n, numel=numel, density=d, nnz=nnz, R=R, roles=roles, delivery=deliv)
if not rows: sys.exit('no case generated: check DENS (densities in (0, 1]), NUMELS, RANKS and --max-nnz')
>>>>>>> 601f1446f74e2a183c633442777f5862b3c0d87d
with open(os.path.join(a.out, 'manifest2.csv'), 'w', newline='') as f:
    writer = None
    # as_completed permette di scrivere il CSV man mano che i worker finiscono
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(task, t) for t in tasks]
        pbar = tqdm(as_completed(results), total=len(tasks))
        for fut in pbar:
            row = fut.result()
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()), lineterminator='\n')
                writer.writeheader()
            pbar.set_postfix_str(row["case"])
            writer.writerows(rows)
print(len(rows), 'cases')

