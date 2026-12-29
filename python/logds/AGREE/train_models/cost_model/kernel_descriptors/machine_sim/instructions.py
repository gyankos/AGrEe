"""The front end: a core cannot finish a kernel faster than it can issue its instructions.

The kernel descriptions hold the loads, stores and arithmetic of a loop, not its address arithmetic, moves, spills and branches. In a loop that stays in cache those decide the time. So the
instructions the COMPILED kernel executes are counted (Callgrind, one call, only the kernel's own code) and give a floor under every prediction: instructions / (issue width x clock).
Valgrind runs no AVX-512, so nothing is counted when the machine was calibrated with 64-byte vectors: the floor is then absent and the hypothesis stays untested."""
import bisect, concurrent.futures, os, shutil, subprocess, tempfile


def count(probe, argv, spans, timeout=1800):
    """instructions of the kernel's own code in ONE call of `probe argv`; spans = (sorted starts, ends) of the kernel functions, relative to the executable (converge.kernel_code). None if it fails"""
    starts, ends = spans; name = os.path.basename(os.path.realpath(probe))
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'callgrind.out')
        try:
            subprocess.run(['valgrind', '--tool=callgrind', '--dump-instr=yes', '--compress-pos=no', '--compress-strings=no', f'--callgrind-out-file={out}', probe, *argv],
                           env={**os.environ, 'LOGDS_PROBE_CALLS': '1', 'LOGDS_PROBE_NO_AVX512': '1'}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=timeout)
            total = 0; ours = called = False
            with open(out) as f:
                for line in f:
                    if line.startswith('ob='): ours = os.path.basename(line[3:].strip()) == name
                    elif line.startswith('calls='): called = True               # the next cost line is the callee's inclusive cost: not an instruction of this function
                    elif line.startswith('0x'):
                        if called: called = False; continue
                        p = line.split()
                        if not ours or len(p) < 3: continue
                        a = int(p[0], 16); k = bisect.bisect_right(starts, a) - 1
                        if k >= 0 and a < ends[k]: total += int(p[2])
        except (OSError, subprocess.SubprocessError, ValueError): return None
    return total or None


def count_all(probe, argvs, spans, jobs=1):
    """[instructions or None] for several calls; None everywhere when Valgrind is not installed"""
    if not shutil.which('valgrind'): return [None] * len(argvs)
    with concurrent.futures.ThreadPoolExecutor(max(1, jobs)) as pool: return list(pool.map(lambda v: count(probe, v, spans), argvs))


def floor_ns(instructions, constants, platform):
    """the least time the instructions can take; 0 when unknown. constants: {name: value}"""
    width = float(getattr(platform.core, 'issue_width', 0) or 0); ghz = float(constants.get('clock_ghz') or 0)
    return instructions / (width * ghz) if instructions and width > 0 and ghz > 0 else 0.0
