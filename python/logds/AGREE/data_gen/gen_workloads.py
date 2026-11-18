#!/usr/bin/env python3
"""The remaining workloads of the sweep (the ones of bench_coo, generalised in tensor RANK), written to <dir>/manifest2.csv + operand files:
  batched   A[b..,p,q] B[b..,q,z] -> [b..,p,z]      A sparse rank r=3..7 (r-2 batch labels), B dense           ("bij,bjk->bik" at r=3)
  chain3    A[a..,k] P1[k,y] P2[y,z] -> [a..,z]     A sparse rank r=2..7, two dense factors                   ("bi,ia,ac->bc" at r=2)
  star      X1[s,e..,a] X2[s,e..,b] X3[s,e..,c] -> s   three sparse rank-r tensors, r-2 shared contracted labels ("sa,sb,sc->s" at r=2)
  triangle  A[i,j,e..] B[j,k,e..] C[k,i,e..] -> scalar  three sparse rank-r tensors, r-2 shared labels         ("ij,jk,ki->" at r=2)
  outer2    A[a..] B[c..] -> [a..,c..]              two sparse rank-q tensors (output rank 2q = 2,4,6)        ("ab,cd->abcd" at q=2)
(matmul "bi,ij->bj" is ttm at rank 2 in manifest.csv.) Every manifest row: case, family, eq, rank, n, numel, density, nnz, R, roles (S sparse / D dense per operand), delivery (dense|sparse),
d<i>.op<k> (extent of mode i of operand k, k = 1..3, i = 0..max operand rank - 1) and d<i>.out (extent of mode i of the output), blank beyond the rank,
and a sampled double-precision reference <case>.ref.{cells,val,mag}.npy (100 cells; cells = flat output index) shared by the C++ and Python runs.
Usage: gen_workloads.py <dir> [--max-nnz 1e7] [--R 16] [--workers N] [--cases FILE]
       gen_workloads.py <dir> --annotate      only (re)write the shape columns of an existing <dir>/manifest2.csv from the operand files"""
import sys, os, csv, zlib, argparse, numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:   # the progress bar is optional
    class tqdm:
        def __init__(self, it=None, **kw): self.it = it
        def __iter__(self): return iter(self.it)
        def set_postfix_str(self, *a, **k): pass
        def update(self, *a, **k): pass
        def close(self): pass

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--rect', action='store_true'); ap.add_argument('--max-nnz', type=float, default=1e7); ap.add_argument('--R', type=int, default=16); ap.add_argument('--seed', type=int, default=20261103); ap.add_argument('--workers', type=int, default=None); ap.add_argument('--annotate', action='store_true'); ap.add_argument('--cases', default=None, help='file with one case name per line: generate only those cases of the grid (the thinned dataset in use; see gen_current_dataset.py)')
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
    for nm, x, dt in (('cells', cells, np.int64), ('val', val, np.float64), ('mag', mag, np.float64)):
        np.save(os.path.join(a.out, f'{name}.ref.{nm}.npy'), np.asarray(x, dtype=dt))

MINR = 7
NOPS = {'batched': 2, 'chain3': 3, 'star': 3, 'triangle': 3, 'outer2': 2}   # operands per family (columns d<i>.op1 .. op<max>)
def operand_dims(out, name, roles):
    """extents of every operand, read from the operand files (sparse: <name>.o<k>.dims.npy; dense: the header of <name>.o<k>.npy)"""
    res = []
    for k, ro in enumerate(roles):
        p = os.path.join(out, f'{name}.o{k}')
        res.append([int(x) for x in np.load(p + '.dims.npy')] if ro == 'S' else [int(x) for x in np.load(p + '.npy', mmap_mode='r').shape])
    return res
def output_dims(eq, od):
    lhs, rhs = eq.split('->'); ext = {}
    for lab, d in zip(lhs.split(','), od):
        for c, e in zip(lab, d): ext[c] = max(ext.get(c, 0), e)
    return [ext[c] for c in rhs]
def dim_columns(out, r, nops, maxr, maxo):
    """the full picture of the shapes: d<i>.op<k> = extent of mode i of operand k (in the order of the equation), d<i>.out = extent of mode i of the output; blank beyond the rank"""
    od = operand_dims(out, r['case'], r['roles']); c = {}
    for k in range(nops):
        for i in range(maxr): c[f'd{i}.op{k + 1}'] = od[k][i] if k < len(od) and i < len(od[k]) else ''
    o = output_dims(r['eq'], od)
    for i in range(maxo): c[f'd{i}.out'] = o[i] if i < len(o) else ''
    # the operand roles as numbers, ready for a model (make_table2.py reads them): SND_k = -1 operand k is stored sparse, 1 stored dense, 0 there is no operand k
    for k in range(nops): c[f'SND_{k + 1}'] = {'S': -1, 'D': 1}.get(r['roles'][k], 0) if k < len(r['roles']) else 0
    return c
def is_dim_column(k):
    return k == 'operand_dims' or k.startswith('SND_') or (k[:1] == 'd' and ('.op' in k or k.endswith('.out') or k[1:].isdigit()))
if a.annotate:
    mp = os.path.join(a.out, 'manifest2.csv'); old = list(csv.DictReader(open(mp)))
    for r in old:
        for k in [k for k in r if is_dim_column(k)]: r.pop(k)
    ods = [operand_dims(a.out, r['case'], r['roles']) for r in old]
    nops = max(len(r['roles']) for r in old); maxr = max(MINR, max(len(d) for od in ods for d in od)); maxo = max(MINR, max(len(output_dims(r['eq'], od)) for r, od in zip(old, ods)))
    for r in old: r.update(dim_columns(a.out, r, nops, maxr, maxo))
    with open(mp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(old[0].keys()), lineterminator='\n'); w.writeheader(); w.writerows(old)
    print(len(old), 'cases annotated'); sys.exit(0)
rows = []
RECT = {}   # name -> (P, Q) of the rectangular cases (--rect)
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
    if fam == 'batched' and name in RECT:
        P, Q = RECT[name]; dims = [P, Q]
        keys, vals = sparse(rng, name, 0, dims, d)
        B = dense(rng, name, 1, [Q, R]).astype(np.float64)
        eq = "pq,qz->pz"; roles = 'SD'; deliv = 'dense'
        cells, val, mag = [], [], []
        g = np.random.default_rng(5)
        for s_ in range(100):
            pre = int(keys[g.integers(len(keys))] // Q) if s_ % 2 == 0 else int(g.integers(P)); z = int(g.integers(R))
            lo, hi = np.searchsorted(keys, pre * Q), np.searchsorted(keys, (pre + 1) * Q); q = keys[lo:hi] - pre * Q
            t = vals[lo:hi].astype(np.float64) * B[q, z]
            cells.append(pre * R + z); val.append(t.sum()); mag.append(np.abs(t).sum())
    elif fam == 'batched':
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
    row = {"case": name, "family": fam, "eq": eq, "rank": r, "n": n, "numel": numel, "density": d, "nnz": nnz, "R": R,
           "roles": roles, "delivery": deliv}
    row.update(dim_columns(a.out, row, MAXOPS, MAXR, MAXO))   # read back from the files just written
    return row

only = set(l.strip() for l in open(a.cases) if l.strip()) if a.cases else None
tasks = []
if a.rect:   # rectangular sparse x dense ("pq,qz->pz", A is P x Q with P != Q, R columns of B): the shapes of an SpMM layer (batch x features x hidden), absent from the square sweep; family stays "batched", rank 2
    for P in (512, 2048, 4096):
        for Q in (1536, 3072, 6144):
            for R in (16, 64, 128):
                for d in (0.002, 0.005, 0.02, 0.05):
                    name = f"batched_r2_rect_p{P}_q{Q}_z{R}_d{d:g}"; RECT[name] = (P, Q)
                    rng = np.random.default_rng(a.seed + zlib.crc32(name.encode()) % (1 << 20))
                    tasks.append(('batched', 2, P * Q, d, Q, P * Q, max(8, int(round(d * P * Q))), name, rng, R))

for fam in (RANKS if not a.rect else ()):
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
                if only is not None and name not in only: continue
                if name in seen:
                    continue
                seen.add(name)
                rng = np.random.default_rng(a.seed + zlib.crc32(name.encode()) % (1 << 20))
                R = a.R
                tasks.append((fam, r, tn, d, n, numel, nnz, name, rng, R))

# the shape columns are fixed before the first row is written (the rows arrive in any order): operand ranks <= r, output rank <= r (2r for outer2)
MAXOPS = max(NOPS[t[0]] for t in tasks) if tasks else 0
MAXR = max([MINR] + [t[1] for t in tasks])
MAXO = max([MINR] + [2 * t[1] if t[0] == 'outer2' else t[1] for t in tasks])
if not tasks:
    sys.exit('no case generated: check DENS (densities in (0, 1]), NUMELS, RANKS and --max-nnz')

with open(os.path.join(a.out, 'manifest2.csv'), 'w', newline='') as f:
    writer = None
    # as_completed: the CSV is written as the workers finish (one line per case; the order of the lines is the order of completion)
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        results = [executor.submit(task, t) for t in tasks]
        pbar = tqdm(as_completed(results), total=len(tasks))
        for fut in pbar:
            row = fut.result()
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()), lineterminator='\n')
                writer.writeheader()
            pbar.set_postfix_str(row["case"])
            writer.writerow(row)   # (writerows(rows) here would write every earlier case again at each completion)
            f.flush()
print(len(rows), 'cases')

