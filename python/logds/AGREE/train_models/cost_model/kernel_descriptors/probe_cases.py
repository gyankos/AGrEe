"""The timed cases of probe_kernel_cost, in one place: cases() (validate_costs.py: dot_rows, csc, axpy) and GRIDS (probegen/batch1.py: dot_blocked, dot_cells, outer, star_bwd, chain_tile).
Each case is (kernel name of this module, argument list); BASE maps a case name to the probe_kernel_cost sub-command."""
WS = [32 << 10, 512 << 10, 8 << 20, 128 << 20]          # working-set targets: L1 / L2 / inside the L3 window / DRAM
BASE = {'dot_rows': 'dot_rows', 'dot_rows_rand': 'dot_rows', 'csc': 'csc', 'csc_shuf': 'csc', 'axpy': 'axpy'}

def cases():
    out = []
    for n in (16, 64, 256, 1024):
        for ws in WS: out.append(('dot_rows', [20000, n, max(8, ws // (2 * n * 4))]))
    for n in (16, 64):
        for ws in WS: out.append(('dot_rows_rand', [20000, n, max(8, ws // (2 * n * 4)), 1]))
    for N in (64, 256, 1024):
        for rn in (4, 32):
            for ws in WS: out.append(('csc', [2000, rn, N, max(8, ws // (N * 4))]))
    for N in (64, 256):
        for rn in (4, 32):
            for ws in WS: out.append(('csc_shuf', [2000, rn, N, max(8, ws // (N * 4)), 1]))
    for N in (64, 256, 1024, 4096):
        for ws in (16 << 10, 256 << 10, 4 << 20): out.append(('axpy', [65536, N, max(4, ws // (2 * N * 4))]))
    # beyond the last-level cache: the grids above reach it for neither kernel (axpy's arrays stop at 4 MiB; with n <= 64 dot_rows_rand's 20000 pairs touch at most 10 MiB)
    out.append(('axpy', [8192, 1024, 8192]))
    out.append(('dot_rows_rand', [20000, 256, 65536, 1]))
    return out


GRIDS = {'1': [('dot_blocked', [20000, n, rows, sh]) for n in (16, 64, 256) for rows in (256, 8192, 65536) for sh in (1, 4)] + \
       [('dot_cells', [20000, n, W, r]) for n in (16, 64, 256) for W in (1024, 32768, 262144) for r in (0, 1)] + \
       [('outer', [a, b]) for a, b in ((64, 64), (256, 1024), (1024, 1024), (4096, 1024), (1024, 16384), (256, 65536), (2048, 4096), (16384, 256), (8, 262144), (65536, 16))],
         '2': [('star_bwd', [m, S, B, ny]) for m in (1, 3) for S, B in ((64, 64), (256, 256), (1024, 1024)) for ny in (16, 64, 256) if S * B * ny * 4 <= 400 << 20] +
              [('chain_tile', [A, B, C, D, z]) for A, B, C, D in ((64, 128, 128, 64), (256, 256, 256, 64), (1024, 64, 256, 256), (64, 1024, 1024, 128), (4096, 32, 64, 32), (256, 512, 64, 512), (16, 256, 1024, 16)) for z in (0, 50)] + \
              [('chain_tile', [131072, 32, 8, 32, 0])]}      # 32 MiB of X and Y at little arithmetic: beyond the last-level cache
GRIDS['2'].append(('star_bwd', [1, 512, 512, 32]))      # 32 MiB of output, likewise


# Sets of ALTERNATIVE algorithms on identical operands (order_check.py): {set name: (probe sub-command, variants, shapes)}; a case is  <sub-command> <variant> <shape...>.
# They are not part of the fitting grids above: the order they are ranked in is a test of the fitted simulator.
SETS = {'sddmm': ('sdd', ('dot', 'blocked', 'colsorted', 'cells'),
                  [(20000, n, rows) for n in (16, 64, 256, 1024) for rows in (64, 1024, 16384)] + [(20000, 256, 65536)])}
