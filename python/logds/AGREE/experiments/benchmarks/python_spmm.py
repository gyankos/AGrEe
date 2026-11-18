"""Python/PyTorch/SciPy timings of the bench_mkl cases (same shapes and densities, 1 thread): C[M,N] = A[M,K] @ B[K,N], A sparse.
Routes: torch.sparse.mm (CSR), torch dense matmul, scipy.sparse CSR @ dense (scipy's own C++ loop), and the sparse x sparse case of hd6_x_sparse
(scipy CSR @ CSR, torch.sparse.mm COO). Medians of warm runs. Usage: python_spmm.py [csv]"""
import sys, time, csv, numpy as np, torch
import scipy.sparse as sp
torch.set_num_threads(1)
def med(f, reps=21):
    f(); t=[]
    for _ in range(reps):
        a=time.perf_counter(); f(); t.append((time.perf_counter()-a)*1e3)
    t.sort(); return t[len(t)//2]
rows=[]
cases=[(4096,256,32,0.01),(4096,256,32,0.1),(4096,256,32,0.5),(16384,512,8,0.02),(16384,512,64,0.02),(1024,1024,128,0.05),(65536,64,16,0.1),(2048,2048,4,0.01)]
for M,K,N,d in cases:
    rng=np.random.default_rng(5)
    A=sp.random(M,K,density=d,format='csr',dtype=np.float32,random_state=5)
    A.data=rng.uniform(-1,1,A.nnz).astype(np.float32)
    B=rng.uniform(-1,1,(K,N)).astype(np.float32)
    tA=torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)),torch.from_numpy(A.indices.astype(np.int64)),torch.from_numpy(A.data),size=(M,K))
    tB=torch.from_numpy(B); tD=torch.from_numpy(A.toarray())
    r=dict(M=M,K=K,N=N,density=d,nnz=A.nnz)
    r['torch_sparse_csr_mm_ms']=med(lambda: torch.sparse.mm(tA,tB))
    r['torch_dense_mm_ms']=med(lambda: tD@tB)
    r['scipy_csr_dense_ms']=med(lambda: A@B)
    ref=A.astype(np.float64)@B.astype(np.float64)
    out=(A@B); r['scipy_max_rel_err']=float(np.max(np.abs(out-ref)/(1+np.abs(ref))))
    rows.append(r); print(r, flush=True)
# sparse x sparse (hd6_x_sparse, scipy CSR@CSR and torch COO@COO) is timed by python/logds/AGREE/experiments/benchmarks/python_spmm_ss.py
if len(sys.argv)>1:
    keys=sorted({k for r in rows for k in r}); 
    with open(sys.argv[1],'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
