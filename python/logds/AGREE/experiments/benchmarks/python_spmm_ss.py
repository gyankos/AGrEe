import time, numpy as np, scipy.sparse as sp, torch
torch.set_num_threads(1)
M,K,N=50**5,50,2500
def randsp(m,n,nnz,seed):
    g=np.random.default_rng(seed); idx=np.unique(g.integers(0,m*n,int(nnz*1.02),dtype=np.int64))[:nnz]
    return sp.csr_matrix((g.uniform(-1,1,len(idx)).astype(np.float32),(idx//n,idx%n)),shape=(m,n))
A=randsp(M,K,200000,1); B=randsp(K,N,2000,2)
t=time.perf_counter(); C=A@B; print('scipy csr@csr ms',(time.perf_counter()-t)*1e3,'out nnz',C.nnz,flush=True)
t=time.perf_counter(); C=A@B; print('scipy warm ms',(time.perf_counter()-t)*1e3,flush=True)
tA=torch.sparse_coo_tensor(np.vstack(A.nonzero()),A.data,size=A.shape).coalesce(); tB=torch.sparse_coo_tensor(np.vstack(B.nonzero()),B.data,size=B.shape).coalesce()
t=time.perf_counter(); C=torch.sparse.mm(tA,tB); print('torch coo@coo ms',(time.perf_counter()-t)*1e3,'out nnz',C._nnz(),flush=True)
