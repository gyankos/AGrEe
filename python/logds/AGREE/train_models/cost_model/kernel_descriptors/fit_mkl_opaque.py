"""Residual trees for the opaque MKL calls. T_base = algorithmic floor / peak (peak = best observed rate, calibrated per machine);
tree learns y=log(T_meas/T_base) from raw dims, nnz, mean_row_nnz. Scored by 5-fold CV (grouped by shape). Output: us."""
import numpy as np, sys
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold
G=[];S=[]
for l in open('results/mkl_grid_v1.txt'):
    h,t=l.split('|'); h=h.split(); v=[float(x) for x in t.split()]
    if h[0]=='gemm': G.append([float(x) for x in h[1:4]]+v)
    else: S.append([float(x) for x in h[1:7]]+v)
G=np.array(G);S=np.array(S)
def study(name,X,flops,T,groups,feat):
    peak=np.max(flops/T)                       # flop/ns, calibrated best rate
    base=flops/peak; y=np.log(T/base)
    best=None
    for leaf in (2,4,8):
        pred=np.zeros_like(y)
        for tr,te in GroupKFold(5).split(X,y,groups):
            m=DecisionTreeRegressor(min_samples_leaf=leaf,max_depth=8).fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
        e=np.abs(np.exp(pred)-np.exp(y))/np.exp(y); r=np.exp(np.abs(pred-y))
        print(f'{name} leaf{leaf}: n={len(y)} median rel err {np.median(e)*100:.0f}%  within 1.25x {np.mean(r<=1.25)*100:.0f}%  within 2x {np.mean(r<=2)*100:.0f}%  max {r.max():.1f}x')
    base_only=np.exp(np.abs(y-np.median(y)))
    print(f'  floor+constant efficiency: median err {np.median(np.abs(np.exp(np.median(y))/np.exp(y)-1))*100:.0f}%  peak {peak:.1f} flop/ns')
    return y
# GEMM
M,N,K=G[:,0],G[:,1],G[:,2]; T=G[:,3]
study('gemm',np.c_[M,N,K,M*N*K,np.minimum(np.minimum(M,N),K)],2*M*N*K,T,(M*1e6+N*1e3+K),'mnk')
# SpMM mm
R,Kc,Nn,p,sk,nnz=S[:,:6].T; cre,mm,des,opt,mm2=S[:,6:].T
X=np.c_[R,Kc,Nn,nnz,nnz/R,nnz/(R*Kc),sk]; grp=R*1e9+Kc*1e3+Nn*10+sk
study('spmm mm',X,2*nnz*Nn,mm,grp,'')
# inspector / setup: create+destroy, and optimize, vs nnz,R
study('create',np.c_[R,Kc,nnz],nnz+R,cre,grp,'')
study('optimize',np.c_[R,Kc,nnz,Nn],nnz+R,opt,grp,'')
print('optimize+mm2 vs mm: median ratio',np.median((opt+mm2)/mm),' mm2/mm',np.median(mm2/mm))
