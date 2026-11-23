"""Caller/callee graph over the descriptors. Nodes are numeric ids; edges carry the call site. Reverse-topological order (callees first) by Tarjan SCC (recursion = one component)."""
import json
FNV_OFF, FNV_PRIME, MASK52 = 0xcbf29ce484222325, 0x100000001b3, (1 << 52) - 1


def fid(key):
    h = FNV_OFF
    for b in key.encode(): h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h & MASK52


class Graph:
    def __init__(self, desc, sites):
        self.node = {}; self.by_short = {}; self.name = {}
        for d in desc:
            key = f"{d['file']}::{d['function']}"; i = fid(key) if d['index'] == 0 else fid(f"{key}#{d['index']}")
            self.node[i] = d; self.name[i] = key; self.by_short.setdefault(d['function'].split('::')[-1], []).append(i)
        self.edges = {i: [] for i in self.node}       # caller id -> [(callee id, site)]
        for (f, fn, k), ss in sites.items():
            ci = fid(f"{f}::{fn}") if k == 0 else fid(f"{f}::{fn}#{k}")
            for s in ss:
                t = self.resolve(s['short'], f)
                if t is not None and ci in self.edges: self.edges[ci].append((t, s))

    def resolve(self, short, file):
        c = self.by_short.get(short)
        if not c: return None
        same = [i for i in c if self.node[i]['file'] == file]
        return (same or c)[0] if len(same or c) == 1 else None      # ambiguous overloads stay unresolved (reported, not guessed)

    def reverse_topo(self):
        idx, low, on, st, comps, n = {}, {}, set(), [], [], [0]

        def sc(v):
            idx[v] = low[v] = n[0]; n[0] += 1; st.append(v); on.add(v)
            for w, _ in self.edges[v]:
                if w not in idx: sc(w); low[v] = min(low[v], low[w])
                elif w in on: low[v] = min(low[v], idx[w])
            if low[v] == idx[v]:
                c = []
                while True:
                    w = st.pop(); on.discard(w); c.append(w)
                    if w == v: break
                comps.append(c)
        for v in self.node:
            if v not in idx: sc(v)
        return comps          # Tarjan emits a component after everything it reaches: callees first
