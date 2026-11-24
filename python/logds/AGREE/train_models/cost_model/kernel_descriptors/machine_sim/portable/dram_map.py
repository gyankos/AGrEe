"""DRAM addressing from the `probe_machine dram` output, by the DRAMA method (Pessl et al., USENIX Security 2016) and its GF(2) formulation (Plin et al., 2025):
a bank is selected by XOR functions of physical-address bits, bank(p) = H p over GF(2). A slow flushed pair (a, b) is a row conflict: same bank, different row, so
H (a ^ b) = 0. The bank functions therefore span the null space of the matrix whose rows are the a ^ b of the slow pairs; the sparsest basis of that space is reported.

The result is accepted only if it explains the measurement: the slow pairs must be a small fraction (about 1 / banks), the space must give at least 8 banks, and the
functions must predict slow vs fast for the measured pairs. Otherwise nothing is reported (a VM, for instance, sees guest-physical addresses).

    python -I dram_map.py probe_output.txt        prints the result as JSON
"""
import json, sys


def kmeans2(ts):
    lo, hi = min(ts), max(ts)
    for _ in range(50):
        a = [t for t in ts if t - lo < hi - t]; b = [t for t in ts if t - lo >= hi - t]
        if not a or not b: break
        lo, hi = sum(a) / len(a), sum(b) / len(b)
    return lo, hi, (lo + hi) / 2


def nullspace(rows, lo_bit, hi_bit):
    """basis (bit masks over bits lo_bit..hi_bit) of {h : parity(h & r) = 0 for every r}"""
    nb = hi_bit - lo_bit + 1; piv = {}                                                   # row-reduce: pivot bit -> row
    for r in rows:
        r = (r >> lo_bit) & ((1 << nb) - 1)
        for p in sorted(piv, reverse=True):
            if r >> p & 1: r ^= piv[p]
        if r:
            p = r.bit_length() - 1
            for q in list(piv):
                if piv[q] >> p & 1: piv[q] ^= r
            piv[p] = r
    free = [i for i in range(nb) if i not in piv]; basis = []
    for f in free:                                                                       # h with h_f = 1, other free bits 0, pivot bits solving each row
        h = 1 << f
        for p, r in piv.items():
            if r >> f & 1: h |= 1 << p
        basis.append(h << lo_bit)
    return basis


def sparsest_basis(basis):
    span = [0]
    for b in basis: span += [x ^ b for x in span]
    out, red = [], {}
    for v in sorted((x for x in span if x), key=lambda x: (bin(x).count('1'), x)):
        w = v
        for p in sorted(red, reverse=True):
            if w >> p & 1: w ^= red[p]
        if w: red[w.bit_length() - 1] = w; out.append(v)
        if len(out) == len(basis): break
    return out


def parity(x): return bin(x).count('1') & 1
def bank(p, masks): return tuple(parity(p & m) for m in masks)


def analyse(lines):
    P = [(int(a, 16), int(b, 16), float(t)) for k, a, b, t in (l.strip().split(',') for l in lines if l.startswith('p,')) if int(a, 16) and int(b, 16)]
    Q = {l.split(',')[1]: float(l.split(',')[2]) for l in lines if l.startswith('q,')}
    F = {l.split(',')[1]: float(l.split(',')[2]) for l in lines if l.startswith('f,')}
    out = dict(pairs=len(P), frame_contiguity=F.get('contig'))
    if len(P) < 500: return dict(out, accepted=False, reason='too few pairs (no physical addresses?)')
    ts = sorted(t for _, _, t in P); cut = ts[int(0.998 * (len(ts) - 1))]                 # interrupts and the like: drop the extreme 0.2 % before clustering
    lo, hi, thr = kmeans2([t for t in ts if t <= cut]); P = [p for p in P if p[2] <= cut]; slow = [(a, b) for a, b, t in P if t > thr]; frac = len(slow) / len(P)
    out.update(fast_ns=round(lo, 1), slow_ns=round(hi, 1), slow_fraction=round(frac, 4))
    if not (0.002 < frac < 0.15) or hi - lo < 10: return dict(out, accepted=False, reason=f'no row-conflict cluster (slow fraction {frac:.3f}, gap {hi - lo:.1f} ns)')
    top = max(max(a, b) for a, b, _ in P).bit_length() - 1
    hi_bit = min(top, 33)                                                                # DRAMA: bits 30 and up are row bits only; keep a margin
    # robust null space: a few fast pairs misread as slow (noise) would each remove a dimension. Random subsets of the slow pairs, keep the largest space that
    # at least 95 % of ALL slow pairs satisfy (RANSAC)
    # only bits that vary between the measured addresses can be tested: a function of constant bits (the pool lies in one physical region) satisfies every
    # constraint trivially. Forbid them: unit rows for every bit that no pair difference contains.
    active = 0
    for a, b, _ in P: active |= a ^ b
    fixed = [1 << k for k in range(6, hi_bit + 1) if not active >> k & 1]; out['constant_bits'] = [k for k in range(6, hi_bit + 1) if not active >> k & 1]
    import random; R = random.Random(7); diffs = [a ^ b for a, b in slow]; best_b = []
    for trial in range(200):
        sub = R.sample(diffs, min(len(diffs), 2 * (hi_bit - 6) + 8)); B = nullspace(sub + fixed, 6, hi_bit)        # small subsets: most contain no misread pair
        if not (3 <= len(B) <= 8) or len(B) <= len(best_b): continue
        ok = sum(all(parity(d & h) == 0 for h in B) for d in diffs)
        if ok >= 0.95 * len(diffs): best_b = B
    basis = sparsest_basis(best_b) if best_b else sparsest_basis(nullspace(diffs + fixed, 6, hi_bit))
    if not (3 <= len(basis) <= 8): return dict(out, accepted=False, reason=f'{len(basis)} bank functions: not a bank structure')
    pred = [bank(a, basis) == bank(b, basis) for a, b, _ in P]; obs = [t > thr for _, _, t in P]
    same = [(a, b, o) for (a, b, _), p, o in zip(P, pred, obs) if p]
    # row bits: the shift s for which "same bank and a >> s != b >> s" best predicts slow
    votes = {}                                                                           # single-bit flips that stay in the bank: majority slow = row bit (noise-robust)
    for a, b, o in same:                                                                 # flips of 1 or 2 bits inside a huge page that keep the bank: slow iff the top bit is a row bit
        if bin(a ^ b).count('1') <= 2 and (a ^ b) < (1 << 21): votes.setdefault((a ^ b).bit_length() - 1, []).append(o)
    rows = [k for k, v in votes.items() if len(v) >= 3 and sum(v) > len(v) / 2]; cols = [k for k, v in votes.items() if len(v) >= 3 and sum(v) < len(v) / 2]
    if rows and cols and max(cols) < min(rows): out.update(row_shift_range=[max(cols) + 1, min(rows)])     # the boundary lies between the highest column and the lowest row bit seen
    best = (max(cols) + 1 if cols and max(cols) < min(rows) else min(rows)) if rows else max(range(12, 26), key=lambda s: sum((((a >> s) != (b >> s)) == o) for a, b, o in same))
    pr = [p and ((a >> best) != (b >> best)) for (a, b, _), p in zip(P, pred)]
    acc = sum(x == o for x, o in zip(pr, obs)) / len(P); recall = sum(x and o for x, o in zip(pr, obs)) / max(1, sum(obs))
    out.update(bank_masks=[hex(m) for m in basis], banks=1 << len(basis), row_shift=best, accuracy=round(acc, 4), recall=round(recall, 3))
    if acc < 0.95 or recall < 0.8: return dict(out, accepted=False, reason=f'functions do not explain the pairs (accuracy {acc:.3f}, recall {recall:.3f})')
    if 'same' in Q and 'rand' in Q: out.update(bank_busy_ns=Q['same'], random_access_ns=Q['rand'])
    return dict(out, accepted=True)


if __name__ == '__main__':
    print(json.dumps(analyse(open(sys.argv[1]).read().splitlines()), indent=1))
