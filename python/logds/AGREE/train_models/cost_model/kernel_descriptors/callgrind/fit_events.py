import json, re, numpy as np
from scipy.optimize import nnls
rows=[]
for o in json.load(open('/tmp/cg/dot_blocked.json')): rows.append(dict(kernel='dot_blocked',params=o['params'],y=o['y'],ev=o['ev'],calls=12))
for o in json.load(open('/tmp/cg/others.json')): rows.append(dict(kernel=o['kernel'],params=o['params'],y=o['y'],ev=o['ev'],calls=o['calls'] or 12))
mp={}
for l in open('/tmp/cg/model_preds.txt'):
    m=re.match(r'(\S+)\s+(.*?)\s+meas\s+(\d+)\s+pred\s+(\d+)',l)
    if m: mp[(m.group(1),' '.join(m.group(2).split()))]=float(m.group(4))
def feat(r):
    e=r['ev']; n=r['calls']; return [e['Ir']/n,e['D1mr']/n,e.get('DLmr',0)/n,e.get('D1mw',0)/n,e.get('DLmw',0)/n,1.0]
for r in rows: r['x']=np.array(feat(r)); r['model']=mp.get((r['kernel'],' '.join(r['params'].split())))
def fit(S):
    A=np.array([r['x'] for r in S]); y=np.array([r['y'] for r in S]); w=1/y; return nnls(A*w[:,None],y*w)[0]
def err(S,c): return np.array([abs(r['x']@c/r['y']-1) for r in S])
ks=sorted({r['kernel'] for r in rows}); print('cases',len(rows),{k:sum(r['kernel']==k for r in rows) for k in ks})
def rep(n,e): print('  %-34s median %5.1f%%  max %6.1f%%  >25%%: %d of %d'%(n,100*np.median(e),100*e.max(),(e>.25).sum(),len(e)))
em=np.array([abs(r['model']/r['y']-1) for r in rows if r['model']]); print('current model (same cases)'); rep('model terms',em)
c=fit(rows); print('pooled fit  (ns/Ir, ns/L1m, ns/LLm) =',np.round(c,4)); rep('pooled, in-sample',err(rows,c))
print('per-kernel fits (separate constants)'); allE=[]
for k in ks:
    S=[r for r in rows if r['kernel']==k]; ck=fit(S); e=err(S,ck); allE+=list(e); loo=[]
    for i in range(len(S)):
        T=S[:i]+S[i+1:]; loo.append(err([S[i]],fit(T))[0])
    print('  %-12s coef %s  in-sample %4.1f%%/%5.1f%%  LOO %4.1f%%/%5.1f%%   pooled-coef %4.1f%%/%5.1f%%   model %4.1f%%/%5.1f%%'%(k,np.round(ck,4),100*np.median(e),100*e.max(),100*np.median(loo),100*max(loo),100*np.median(err(S,c)),100*err(S,c).max(),100*np.median([abs(r['model']/r['y']-1) for r in S if r['model']]),100*max(abs(r['model']/r['y']-1) for r in S if r['model'])))
rep('per-kernel in-sample (all)',np.array(allE))
print('leave-one-KERNEL-out (pooled fit on the others)'); 
for k in ks:
    T=[r for r in rows if r['kernel']!=k]; S=[r for r in rows if r['kernel']==k]; e=err(S,fit(T)); print('  held-out %-12s median %5.1f%% max %6.1f%%'%(k,100*np.median(e),100*e.max()))
