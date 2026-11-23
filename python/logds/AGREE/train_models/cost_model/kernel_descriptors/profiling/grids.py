"""Grid measurements: a probe command swept over axes, one process per case, each value stored as a profile parameter named <prefix>_<axis values>.
New probes are subclasses with `cases(ctx)` (the grid, derived from the machine's own measured tiers, nothing architecture-specific) and `parse` — the pipeline, decorators and fingerprint bookkeeping are untouched."""
import math
from .core import Stage, Timed, Median, register


def tier_spans(ctx, n_dram=1):
    """one span below / inside each measured cache tier and one far beyond the last: from the profile (l1/l2/l3 bytes), rounded to powers of two, so the grid follows THIS machine"""
    p = {k: float(v) for k, v in ctx.params().items() if k in ('l1_bytes', 'l2_bytes', 'l3_bytes')}
    pts = [p.get('l1_bytes', 32768) / 2, p.get('l2_bytes', 1 << 20) / 2, p.get('l3_bytes', 1 << 24) / 2, min(p.get('l3_bytes', 1 << 24) * 16, 1 << 29)]
    return sorted({max(12, round(math.log2(x))) for x in pts})


class ProbeGrid(Stage):
    prefix = ''
    def cases(self, ctx):
        """iterable of (key suffix, probe argv)"""
        raise NotImplementedError
    def parse(self, line):
        """the probe's stdout line -> value (ns)"""
        return float(line.strip().split(',')[-1])
    def run(self, ctx):
        out = {}
        for key, argv in self.cases(ctx): out[f'{self.prefix}_{key}'] = '%.5g' % self.parse(ctx.run_probe(*argv).strip().splitlines()[-1])
        return out


class RunWalk(ProbeGrid):
    """memory-level parallelism under compute (mode 0), constant-stride prefetch (mode 1), set conflicts (mode 2) — see runwalk_ns in csf_simd.cpp"""
    prefix = 'rw'; requires = ('probe_profile',)
    def cases(self, ctx):
        sp = tier_spans(ctx)
        for s in sp:
            for run in (64, 256, 1024):
                for f in (1, 2, 4, 8, 16): yield f'mlpc_{s}_{run}_{f}', ['runwalk', 0, 1 << s, run, 0, f]
        far = 1 << sp[-1]
        for run in (64, 256):
            yield f'pf_{run}_0', ['runwalk', 0, far, run, 0, 1]
            for st in (256, 1024, 4096, 16384, 65536, 1 << 20): yield f'pf_{run}_{st}', ['runwalk', 1, far, run, st, 1]
        for k in (64, 256):
            for st in (512, 2048, 4096, 8192, 16384, 65536, 1 << 18, 1 << 20): yield f'conf_{k}_{st}', ['runwalk', 2, k * st, 64, st, 1]


class VGatherWindow(ProbeGrid):
    """ns per vector gather with strided lanes: span x window (row) — the cost curve of the cell-vectorised gathers, window sizes swept, not assumed"""
    prefix = 'vg'; requires = ('probe_profile',)
    def parse(self, line): return float(line.strip().split(',')[-1])
    def cases(self, ctx):
        for s in tier_spans(ctx):
            for w in sorted({max(12, s - d) for d in (0, 2, 4, 6, 8, 10)}):
                if w <= s: yield f'{s}_{w}', ['vgather_span', 1 << s, 1 << w, 1 << (s - w), 'x']


register('runwalk', ('probe_profile',))(lambda: Timed(Median(RunWalk(), 3)))
register('vgather', ('probe_profile',))(lambda: Timed(Median(VGatherWindow(), 3)))
