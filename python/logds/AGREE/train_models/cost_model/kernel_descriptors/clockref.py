"""Clock-state reference for timing sessions. The VM alternates between core-speed states ~1.3x apart (switching within seconds); a case that stays in L1 / L2 scales with it exactly (time / reference identical across states to <1%), a case that streams from L3 / DRAM only partly.
Every timed process is bracketed by `probe_kernel_cost clock_ref` (ns per vector FMA, the profile's own op_VFmaTp measurement); a cache-resident timing is rescaled to the state the profile was measured in: t * op_VFmaTp(profile) / clock.  Larger working sets are left as measured.
LOGDS_NO_CLOCK_NORM=1 disables the rescaling (the raw time is always kept in `raw_ns`)."""
import os, subprocess
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import timing_core as tc

def clock(probe, core=None):
    r = subprocess.run([*tc.prefix(core), probe, 'clock_ref', 'x', 'x', 'x'], capture_output=True, text=True)
    for l in r.stdout.splitlines():
        if l.startswith('clock_ref '): return float(l.split()[1])
    return float('nan')

def stable(c0, c1, tol=0.03):
    """the state did not change while the case ran (both brackets agree)"""
    return c0 == c0 and c1 == c1 and abs(c0 / c1 - 1.0) <= tol

def scale(m, c, ws_bytes):
    if os.environ.get('LOGDS_NO_CLOCK_NORM') == '1' or not (c == c and c > 0) or not m.get('op_VFmaTp'): return 1.0
    return m['op_VFmaTp'] / c if ws_bytes <= m.get('l2_bytes', 2.0 ** 20) else 1.0
