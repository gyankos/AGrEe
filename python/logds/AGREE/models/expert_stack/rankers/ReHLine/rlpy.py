import numpy as np, scipy.sparse as sp, subprocess, os, tempfile
EXE = '/home/claude/exp/rl/rl_fit'
def fit(X, U, V, S, T, Tau, A=None, b=None, maxit=3000, tol=1e-4):
    """Solve  min sum ReLU(U x.beta + V) + sum ReHU_Tau(S x.beta + T) + 0.5|beta|^2  s.t. A beta + b >= 0  with the real rehline.h."""
    n, d = X.shape; X = sp.coo_matrix(X); L = U.shape[0]; H = S.shape[0]
    if A is None: A = np.zeros((1, d)); b = np.ones(1)
    with tempfile.TemporaryDirectory() as td:
        P = os.path.join(td, 'p')
        open(P + '.meta', 'w').write('%d %d %d %d %d %d %d %g' % (n, d, L, H, A.shape[0], X.nnz, maxit, tol))
        np.column_stack([X.row, X.col, X.data]).astype('<f8').tofile(P + '.X')
        for nm, M in ((".U", U), (".V", V), (".S", S), (".T", T), (".Tau", Tau)):
            if M.size: np.ascontiguousarray(M, dtype='<f8').tofile(P + nm)
        np.ascontiguousarray(A, dtype='<f8').tofile(P + '.A'); np.ascontiguousarray(b, dtype='<f8').tofile(P + '.b')
        r = subprocess.run([EXE, P], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr)
        return np.fromfile(P + '.beta', dtype='<f8'), int(r.stdout.split()[0])
def huber(X, y, C=1.0, kappa=1.0, **kw):
    n = len(y); s = np.sqrt(C)
    S = np.vstack([-s * np.ones(n), s * np.ones(n)]); T = np.vstack([s * y, -s * y]); Tau = s * kappa * np.ones((2, n))
    return fit(X, np.zeros((0, n)), np.zeros((0, n)), S, T, Tau, **kw)
def hinge(X, lab, C=1.0, **kw):   # lab in {-1,+1}: ReLU(1 - lab x.beta) * C
    n = len(lab); return fit(X, (-C * lab)[None, :], C * np.ones((1, n)), np.zeros((0, n)), np.zeros((0, n)), np.zeros((0, n)), **kw)
