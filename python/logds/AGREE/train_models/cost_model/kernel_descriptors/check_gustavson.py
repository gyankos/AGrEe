"""Score the proposed Gustavson closed form (PredictGustavsonMultiplyNs) against results/gustavson_corners_v1.txt + gustavson_heldout_v1.txt measurements (probe_gustavson.cpp output lines)."""
import math, re, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cost_terms as ct
m = ct.read_machine(sys.argv[1]); L1 = 32768; vec = m['op_VRmwUnaligned']; setup = 6.5
serial = lambda s: ct.interp(m['lat'], s); prmw = lambda s: ct.interp(m['latp4k'], s)
def predict(M, N, nA, fl, nC, sA, sB, sC):
    fpr = fl / M; mrC = nC / M; bitmap = N / 64 < 8 * fpr
    core = fl * 1.35 * vec; ws = N * 4 + ((N + 63) // 64) * 8 if bitmap else N * 8
    lines = max(1, N * 4 / 64); cp = min(1, mrC / lines) if ws <= L1 else 0
    coll = fl * cp * 1.20; srt = nC * math.log2(mrC) * 3.2 if (not bitmap and mrC > 1) else 0
    tc = core + coll + srt + M * setup
    lat = 0.9 * serial(sB); mrB = fl / nA; rb = max(64, int(mrB * 8)); tB = nA * max(lat, mrB * 8 / ct.bw2(m, False, sB, rb))
    A = nA * 8; tA = A / ct.bw2(m, False, sA, int(A)); rc = max(64, int(mrC * 8)); tC = nC * 8 / ct.bw2(m, True, sC, rc)
    tw = fl * (1 - L1 / ws) * 2.15 * prmw(ws) if ws > L1 else 0
    return math.hypot(tc, tA + tC) + tB + tw, bitmap
rows = []
for f in sys.argv[2:]:
    for l in open(f):
        g = re.match(r'M=(\d+) K=(\d+) N=(\d+) ra=(\d+) rb=(\d+) \| nnzA=(\d+) nnzB=(\d+) flops=(\d+) nnzC=(\d+) \| numeric (\d+) ns', l)
        if not g: continue
        M, K, N, ra, rb, nA, nB, fl, nC, ns = map(int, g.groups())
        p, bm = predict(M, N, nA, fl, nC, nA * 8 + 4 * M, nB * 8 + 4 * K, nC * 8 + 4 * M); rows.append((M, K, N, ra, rb, 'bitmap' if bm else 'list', ns, p, p / ns))
        print(f'M={M:6d} K={K:8d} N={N:8d} ra={ra:2d} rb={rb:2d} {rows[-1][5]:6s} meas {ns:10d} pred {p:10.0f} ratio {p / ns:5.2f}')
import statistics as st
r = [x[8] for x in rows]; e = [abs(x - 1) for x in r]
print(f'{len(rows)} cases: median |err| {100 * st.median(e):.0f}%, pred/meas {min(r):.2f}..{max(r):.2f}, within 0.8..1.25: {sum(0.8 <= x <= 1.25 for x in r)}')
