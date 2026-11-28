"""experts_io.py - the CART experts file in both of its formats, and the converter between them.

  text    "experts 1" / "features ..." / per expert "expert <algo|bwd> <rows>" ... (cart_experts.write_experts; human readable, diffable, parsed by C++ with istream: ~50 ms for 3 MB)
  binary  fixed-width little-endian arrays the C++ loader reads with one buffered read per vector (experts.hpp documents the layout next to kBinaryMagic; ~1 ms for 3 MB, nothing is parsed).
          Variable-size collections are  count, prefix sums, coalesced elements:
            features   u64 offset[nf+1], names coalesced
            experts    u64 key[n] (numeric id = (FNV-1a-52(algorithm) << 1) | bwd, ascending), u64 rows[n], f64 const_time[n], f64 okconst[n], u8 flags[n]
            directory  u64 byte_offset[2n+1]  (prefix sums of the forest blob sizes: forest 2i = time of expert i, 2i+1 = ok)
            forests    per forest u32 ntrees, u32 nnodes, i32 root[ntrees] (prefix sums of the tree sizes), i16 feat[], f64 thr[], f64 val[], i32 left[], i32 right[]   (child indices are forest-global, leaves -1)
C++ reads either (Model::load looks at the first 8 bytes), so the choice is only about speed and readability.

  python -m logds.AGREE.models.expert_stack.trees.cart.experts_io pack   experts.txt experts.bin [--check]    old text -> binary
  python -m logds.AGREE.models.expert_stack.trees.cart.experts_io unpack experts.bin experts.txt              binary -> text (same 9 significant digits as the trainer's text export)
  python -m logds.AGREE.models.expert_stack.trees.cart.experts_io info   experts.{txt,bin}
Thresholds and leaf values of the text format carry 9 significant digits (%.9g); the loaded model is exactly what the text says, so pack keeps those doubles and a model from either format is bit-identical.
"""
import argparse, os, struct, sys
import numpy as np

MAGIC = b'LGEXPBIN'
BOM, VERSION = 0x01020304, 1
FNV_OFFSET, FNV_PRIME, MASK52 = 14695981039346656037, 1099511628211, (1 << 52) - 1


def id52(name):
    """alg_id of routes: FNV-1a over the bytes, truncated to 52 bits (model_common.hpp id52)."""
    h = FNV_OFFSET
    for c in name.encode():
        h = ((h ^ c) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h & MASK52


def expert_key(name_bwd):
    """'family|bwd' -> the numeric expert key (family id << 1) | bwd; the only identity the C++ side uses."""
    name, _, bwd = name_bwd.rpartition('|')
    if not name: raise ValueError(f'bad expert key {name_bwd!r}')
    return (id52(name) << 1) | (int(bwd) & 1)


class Forest:
    """The trees of one model as the C++ Forest holds them: root = prefix sums of the tree sizes, children forest-global (leaf: feat -1, children -1)."""
    __slots__ = ('root', 'feat', 'thr', 'val', 'left', 'right')

    def __init__(self, root=(), feat=(), thr=(), val=(), left=(), right=()):
        self.root = np.asarray(root, np.int32); self.feat = np.asarray(feat, np.int16); self.thr = np.asarray(thr, np.float64)
        self.val = np.asarray(val, np.float64); self.left = np.asarray(left, np.int32); self.right = np.asarray(right, np.int32)

    @property
    def ntrees(self): return len(self.root)
    @property
    def nnodes(self): return len(self.feat)

    def __eq__(self, o):
        return all(np.array_equal(getattr(self, k), getattr(o, k)) for k in self.__slots__)

    def validate(self, n_features):
        """The invariants the C++ loader enforces (a node's children are later nodes of the same tree), so a file this writes always loads."""
        nt, nn = self.ntrees, self.nnodes
        if (nt == 0) != (nn == 0) or nt > nn: raise ValueError('empty/non-empty forest mismatch')
        if nt and (self.root[0] != 0 or np.any(np.diff(self.root) <= 0) or self.root[-1] >= nn): raise ValueError('roots are not prefix sums of the tree sizes')
        ends = np.append(self.root[1:], nn)
        for b, e in zip(self.root, ends):
            f, l, r = self.feat[b:e], self.left[b:e], self.right[b:e]; idx = np.arange(b, e)
            leaf = f < 0
            if np.any(f[leaf] != -1) or np.any(l[leaf] != -1) or np.any(r[leaf] != -1): raise ValueError('bad leaf')
            inner = ~leaf
            if np.any(f[inner] >= n_features) or np.any(l[inner] <= idx[inner]) or np.any(r[inner] <= idx[inner]) or np.any(l[inner] >= e) or np.any(r[inner] >= e): raise ValueError('bad inner node')

    @staticmethod
    def from_trees(trees, quantize=False):
        """trees: [((feat, thr, left, right), value)] with tree-LOCAL child indices, as cart_experts.fit_experts / write_experts hold them. quantize: round thr / val to 9 significant digits, the precision of the text format."""
        q = (lambda a: np.array([float(f'{x:.9g}') for x in a], np.float64)) if quantize else (lambda a: np.asarray(a, np.float64))
        root, feat, thr, val, left, right, base = [], [], [], [], [], [], 0
        for (fe, th, lc, rc), v in trees:
            fe = np.asarray(fe, np.int64); n = len(fe); leaf = fe < 0
            root.append(base); feat.append(np.where(leaf, -1, fe)); thr.append(np.where(leaf, 0.0, q(th))); val.append(q(v))
            left.append(np.where(leaf, -1, np.asarray(lc, np.int64) + base)); right.append(np.where(leaf, -1, np.asarray(rc, np.int64) + base)); base += n
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        return Forest(root, cat(feat, np.int16), cat(thr, np.float64), cat(val, np.float64), cat(left, np.int32), cat(right, np.int32))


class Expert:
    __slots__ = ('key', 'rows', 'time', 'ok', 'has_const_time', 'const_time', 'has_okconst', 'okconst')

    def __init__(self, key, rows=0, time=None, ok=None, has_const_time=False, const_time=0.0, has_okconst=False, okconst=1.0):
        self.key, self.rows = key, rows; self.time, self.ok = time or Forest(), ok or Forest()
        self.has_const_time, self.const_time, self.has_okconst, self.okconst = has_const_time, const_time, has_okconst, okconst

    def __eq__(self, o):
        return all(getattr(self, k) == getattr(o, k) for k in self.__slots__)


class Experts:
    def __init__(self, features, experts):
        self.features = list(features); self.experts = sorted(experts, key=lambda e: e.key)
        for a, b in zip(self.experts, self.experts[1:]):
            if a.key == b.key: raise ValueError(f'duplicate expert key {a.key}')

    def __eq__(self, o): return self.features == o.features and self.experts == o.experts

    def validate(self):
        for e in self.experts: e.time.validate(len(self.features)); e.ok.validate(len(self.features))

    @staticmethod
    def from_training(experts, feats, quantize=True):
        """cart_experts' dict {'family|bwd': {'rows', 'time': trees|None, 'ok': trees|None, 'const_time'?, 'okconst'?}} -> Experts. quantize=True (default) keeps the 9-significant-digit values of the text export, so both formats give the same model."""
        out = []
        for name, e in experts.items():
            x = Expert(expert_key(name), int(e['rows']))
            if e.get('time') is not None: x.time = Forest.from_trees(e['time'], quantize)
            elif 'const_time' in e: x.has_const_time, x.const_time = True, float(f"{e['const_time']:.9g}")
            if e.get('ok') is not None: x.ok = Forest.from_trees(e['ok'], quantize)
            else: x.has_okconst, x.okconst = True, float(f"{e['okconst']:.0f}")
            out.append(x)
        return Experts(feats, out)


# ---------------------------------------------------------------- text
def read_text(path):
    with open(path) as f:
        lines = f.read().split('\n')
    if not lines or lines[0].split() != ['experts', '1']: raise ValueError('not an experts text file')
    if not lines[1].startswith('features'): raise ValueError('bad feature line')
    feats = lines[1].split()[1:]
    out, i = [], 2

    def forest(n):
        nonlocal i
        trees = []
        for _ in range(n):
            kw, k = lines[i].split(); i += 1
            if kw != 'tree': raise ValueError('expected tree')
            a = np.array([ln.split() for ln in lines[i:i + int(k)]], dtype=np.float64); i += int(k)
            fe = a[:, 0].astype(np.int64)
            trees.append(((fe, a[:, 1], a[:, 2].astype(np.int64), a[:, 3].astype(np.int64)), a[:, 4]))
        return Forest.from_trees(trees)

    while i < len(lines) and lines[i].strip():
        kw, key, rows = lines[i].split(); i += 1
        if kw != 'expert': raise ValueError('expected expert')
        x = Expert(expert_key(key), int(rows)); t = lines[i].split(); i += 1
        if t[0] == 'time': x.time = forest(int(t[1]))
        elif t[0] == 'consttime': x.has_const_time, x.const_time = True, float(t[1])
        elif t[0] != 'notime': raise ValueError('bad time model')
        t = lines[i].split(); i += 1
        if t[0] == 'ok': x.ok = forest(int(t[1]))
        elif t[0] == 'okconst': x.has_okconst, x.okconst = True, float(t[1])
        else: raise ValueError('bad ok model')
        out.append(x)
    return Experts(feats, out)


def write_text(path, model, names):
    """names: {key: 'family|bwd'} (the numeric key carries no name; the converter takes them from the text it read, a trainer from its own dict)."""
    with open(path, 'w') as f:
        f.write('experts 1\nfeatures ' + ' '.join(model.features) + '\n')
        for e in model.experts:
            f.write(f'expert {names[e.key]} {e.rows}\n')
            for kind, fo in (('time', e.time), ('ok', e.ok)):
                if fo.ntrees == 0:
                    if kind == 'time': f.write(f'consttime {e.const_time:.9g}\n' if e.has_const_time else 'notime\n')
                    else: f.write(f'okconst {e.okconst:.0f}\n')
                    continue
                f.write(f'{kind} {fo.ntrees}\n'); ends = list(fo.root[1:]) + [fo.nnodes]
                for b, en in zip(fo.root, ends):
                    f.write(f'tree {en - b}\n')
                    for j in range(b, en):
                        f.write(f'{fo.feat[j]} {fo.thr[j]:.9g} {fo.left[j] - b} {fo.right[j] - b} {fo.val[j]:.9g}\n' if fo.feat[j] >= 0 else f'-1 0 -1 -1 {fo.val[j]:.9g}\n')


# ---------------------------------------------------------------- binary
def _pad(b): return b + b'\0' * (-len(b) % 8)


def _arr(a, dt): return _pad(np.ascontiguousarray(a, dtype=np.dtype(dt).newbyteorder('<')).tobytes())


def _forest_blob(fo):
    return b''.join([struct.pack('<II', fo.ntrees, fo.nnodes).ljust(8, b'\0')[:8], _arr(fo.root, 'i4'), _arr(fo.feat, 'i2'), _arr(fo.thr, 'f8'), _arr(fo.val, 'f8'), _arr(fo.left, 'i4'), _arr(fo.right, 'i4')])


def write_binary(path, model):
    model.validate()
    enc = [n.encode() for n in model.features]; off = np.concatenate([[0], np.cumsum([len(b) for b in enc])]).astype(np.uint64)
    feats = _arr(off, 'u8') + _pad(b''.join(enc))
    ex = model.experts; n = len(ex)
    flags = np.array([(1 if e.has_const_time else 0) | (2 if e.has_okconst else 0) for e in ex], np.uint8)
    exs = b''.join([_arr([e.key for e in ex], 'u8'), _arr([e.rows for e in ex], 'u8'), _arr([e.const_time for e in ex], 'f8'), _arr([e.okconst for e in ex], 'f8'), _arr(flags, 'u1')])
    blobs = [_forest_blob(fo) for e in ex for fo in (e.time, e.ok)]
    d = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.uint64)
    body = feats + exs + _arr(d, 'u8') + b''.join(blobs)
    nodes = sum(fo.nnodes for e in ex for fo in (e.time, e.ok)); trees = sum(fo.ntrees for e in ex for fo in (e.time, e.ok))
    head = MAGIC + struct.pack('<IIQQQQQQ', BOM, VERSION, 64 + len(body), len(model.features), n, nodes, trees, 0)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f: f.write(head + body)
    os.replace(tmp, path)   # atomic: a killed run never leaves a half file
    return 64 + len(body)


def read_binary(path):
    """Reference reader (the C++ loader is the one that matters); used by pack --check and the tests."""
    buf = open(path, 'rb').read()
    if buf[:8] != MAGIC: raise ValueError('not a binary experts file')
    bom, ver, nbytes, nf, n, nodes, trees, _ = struct.unpack_from('<IIQQQQQQ', buf, 8)
    if bom != BOM or ver != VERSION or nbytes != len(buf): raise ValueError('bad header')
    pos = 64

    def take(dt, cnt):
        nonlocal pos
        a = np.frombuffer(buf, dtype=np.dtype(dt).newbyteorder('<'), count=cnt, offset=pos).copy(); pos += (a.nbytes + 7) & ~7; return a
    off = take('u8', nf + 1); chars = buf[pos:pos + int(off[-1])]; pos += (int(off[-1]) + 7) & ~7
    feats = [chars[off[i]:off[i + 1]].decode() for i in range(nf)]
    key, rows, ct, okc, fl = take('u8', n), take('u8', n), take('f8', n), take('f8', n), take('u1', n)
    d = take('u8', 2 * n + 1); base = pos; out = []

    def forest(k):
        nonlocal pos
        pos = base + int(d[k]); nt, nn = struct.unpack_from('<II', buf, pos); pos += 8
        root = take('i4', nt); feat = take('i2', nn); thr = take('f8', nn); val = take('f8', nn); left = take('i4', nn); right = take('i4', nn)
        if pos != base + int(d[k + 1]): raise ValueError('forest size disagrees with the directory')
        return Forest(root, feat, thr, val, left, right)
    for i in range(n):
        out.append(Expert(int(key[i]), int(rows[i]), forest(2 * i), forest(2 * i + 1), bool(fl[i] & 1), float(ct[i]), bool(fl[i] & 2), float(okc[i])))
    m = Experts(feats, out); m.validate(); return m


def read_any(path):
    with open(path, 'rb') as f: magic = f.read(8)
    return read_binary(path) if magic == MAGIC else read_text(path)


def pack(src, dst, check=False):
    model = read_text(src); n = write_binary(dst, model)
    if check:
        back = read_binary(dst)
        if not (back == model): raise SystemExit('pack --check: the binary file does not read back to the text model')
    return n, model


def _names_of(text_path):
    """key -> 'family|bwd' as spelled in a text file (for unpack)."""
    names = {}
    with open(text_path) as f:
        for ln in f:
            if ln.startswith('expert '): names[expert_key(ln.split()[1])] = ln.split()[1]
    return names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack'); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--check', action='store_true', help='read the binary back and compare it with the parsed text')
    u = sub.add_parser('unpack'); u.add_argument('src'); u.add_argument('dst'); u.add_argument('--names', help='a text experts file that spells the "family|bwd" names (the binary carries only numeric ids)')
    i = sub.add_parser('info'); i.add_argument('src')
    a = ap.parse_args(argv)
    if a.cmd == 'pack':
        n, m = pack(a.src, a.dst, a.check); print(f'{a.src} ({os.path.getsize(a.src) / 1e6:.2f} MB text) -> {a.dst} ({n / 1e6:.2f} MB binary): {len(m.experts)} experts, {sum(f.nnodes for e in m.experts for f in (e.time, e.ok))} nodes' + (', read back identical' if a.check else ''))
    elif a.cmd == 'unpack':
        m = read_binary(a.src)
        if not a.names: raise SystemExit('unpack needs --names <text experts file>: the binary stores numeric ids, not algorithm names')
        names = _names_of(a.names)
        missing = [e.key for e in m.experts if e.key not in names]
        if missing: raise SystemExit(f'{len(missing)} expert keys have no name in {a.names}')
        write_text(a.dst, m, names); print(f'{a.src} -> {a.dst}')
    else:
        m = read_any(a.src); print(f'{a.src}: {len(m.features)} features, {len(m.experts)} experts, {sum(f.nnodes for e in m.experts for f in (e.time, e.ok))} nodes in {sum(f.ntrees for e in m.experts for f in (e.time, e.ok))} trees')


if __name__ == '__main__':
    main()
