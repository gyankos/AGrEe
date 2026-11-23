import json, re, sys, numpy as np
from scipy.optimize import nnls
CG={'dot_blocked':'callgrind/dot_blocked.json','others':'callgrind/others.json'}
ev={}
for o in json.load(open(CG['dot_blocked'])): ev[('dot_blocked',' '.join(o['params'].split()))]=(o['ev'],12,o['y'])
for o in json.load(open(CG['others'])): ev[(o['kernel'],' '.join(o['params'].split()))]=(o['ev'],o['calls'] or 12,o['y'])
cls={}
for f in ('callgrind/rec3_b1.json','callgrind/rec3_b2.json'):
    cur={}
    for r in json.load(open(f)):
        key=(r['case'][1],' '.join(r['case'][2].split()))
        if r['case'][0]=='derived': cur.setdefault(key,{'calls':[], 'cls':{}, 'pred':0.0}); cur[key]['pred']+=r['pred']; [cur[key]['cls'].__setitem__(k,cur[key]['cls'].get(k,0)+v) for k,v in r['cls'].items()]
        elif r['case'][0]=='final' and key in cur: cur[key]['final']=r['final']
    for k,v in cur.items():
        if 'final' in v: sc=v['final']/v['pred'] if v['pred']>0 else 1.0; cls[k]={a:b*sc for a,b in v['cls'].items()}; cls[k]['_model']=v['final']
FEATS=sys.argv[1] if len(sys.argv)>1 else 'full'
def feat(k):
    e,n,y=ev[k]; c=cls[k]; ir=e['Ir']/n
    mem=[e['D1mr']/n,e.get('DLmr',0)/n,e.get('D1mw',0)/n,e.get('DLmw',0)/n]
    grp=[c['arith'],c['load']+c['sload'],c['store']+c['sstore'],c['gather']+c['scatter'],c['reduce'],c['div']+c['sqrt']]
    t1=t2=0.0
    if k[0]=='dot_cells':
        import subprocess; a=k[1].split(); o=subprocess.run(['callgrind/tlb_dot_cells',a[0],a[1],a[2],a[3]],capture_output=True,text=True).stdout.split(); t1,t2=float(o[1]),float(o[2])
    gk=(k[0]=='dot_cells')
    mem_s=[0.0 if gk else x for x in mem]+[x if gk else 0.0 for x in mem[:2]]
    if FEATS=='gsplit': return grp+mem_s+[t1,t2,1.0]
    if FEATS=='tlbsim': return grp+mem+[t1,t2,1.0]
    if FEATS=='ir': return [ir]+mem+[1.0]
    if FEATS=='cls': return grp+mem+[1.0]
    return [ir]+grp+mem+[1.0]
keys=[k for k in ev if k in cls]; rows=[dict(k=k,kernel=k[0],y=ev[k][2],x=np.array(feat(k)),model=cls[k]['_model']) for k in keys]
def fit(S):
    A=np.array([r['x'] for r in S]); y=np.array([r['y'] for r in S]); w=1/y; return nnls(A*w[:,None],y*w)[0]
def err(S,c): return np.array([abs(r['x']@c/r['y']-1) for r in S])
ks=sorted({r['kernel'] for r in rows}); print('features:',FEATS,' cases',len(rows))
c=fit(rows); e=err(rows,c); print('pooled in-sample: median %.1f%% max %.0f%% >25%%:%d'%(100*np.median(e),100*e.max(),(e>.25).sum())); print(' coef',np.round(c,4))
print('model:', 'median %.1f%%'%(100*np.median([abs(r['model']/r['y']-1) for r in rows])))
for k in ks:
    S=[r for r in rows if r['kernel']==k]; T=[r for r in rows if r['kernel']!=k]; eh=err(S,fit(T)); ep=err(S,c); ek=err(S,fit(S))
    loo=[err([S[i]],fit(S[:i]+S[i+1:]))[0] for i in range(len(S))]
    em=[abs(r['model']/r['y']-1) for r in S]
    print('  %-12s held-out-kernel %5.1f%%/%6.1f%%   pooled %5.1f%%/%5.1f%%   own-fit LOO %5.1f%%/%6.1f%%   model %5.1f%%/%5.1f%%'%(k,100*np.median(eh),100*eh.max(),100*np.median(ep),100*ep.max(),100*np.median(loo),100*max(loo),100*np.median(em),100*max(em)))
print('dot_cells cases (pooled fit): params meas pred err | gathers, D1mr, DLmr per call')
for r in rows:
    if r['kernel']=='dot_cells':
        e,n,y=ev[r['k']]; print('  %-22s %9.0f %9.0f %+5.0f%%  g=%7.0f D1m=%8.0f LLm=%8.0f'%(r['k'][1],r['y'],r['x']@c,100*(r['x']@c/r['y']-1),cls[r['k']]['gather'],e['D1mr']/n,e.get('DLmr',0)/n))
