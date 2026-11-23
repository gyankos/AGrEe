import csv, math, numpy as np
from scipy.optimize import least_squares
G={}
for l in open('results/vgather_span_window_grid_host2.csv'):
    p=l.strip().split(',');
    if len(p)==4: G[(round(math.log2(int(p[1]))),round(math.log2(int(p[2]))))]=float(p[3])
def probe(span,win):
    ls=math.log2(span); lw=min(math.log2(win),ls)
    ss=sorted({k[0] for k in G}); i=max(0,min(len(ss)-2,sum(s<=ls for s in ss)-1)); s0,s1=ss[i],ss[i+1]; t=(ls-s0)/(s1-s0)
    def at(s,w):
        ws=sorted(k[1] for k in G if k[0]==s); w=max(ws[0],min(ws[-1],lw)); j=max(0,min(len(ws)-2,sum(x<=w for x in ws)-1)); a,b=ws[j],ws[j+1]; u=(w-a)/(b-a); return G[(s,a)]*(1-u)+G[(s,b)]*u
    return math.exp((1-t)*math.log(at(s0,lw))+t*math.log(at(s1,lw)))
rows=[]
for f in ('probegen_batch1_host2_h1.csv','probegen_batch1_host2_h2.csv'):
    for r in csv.DictReader(open('results/'+f)):
        if r['kernel']!='dot_cells': continue
        nnz,n,W,ar=[int(x) for x in r['params'].split()]; span=n*W*4.0
        if span<2**20: continue
        ng=(nnz/16)*n*(1+(1 if ar else 0.125))      # vector gathers: B always random, A random (arand) or one line per 8 lanes
        rows.append(dict(f=f,p=r['params'],y=float(r['measured_ns']),x=ng*probe(span,W*4.0),ls=math.log2(span)))
print(len(rows),'cases with span >= 1 MiB')
e0=[abs(r['x']/r['y']-1) for r in rows]; print('probe as is: median %.0f%% max %.0f%%'%(100*np.median(e0),100*max(e0)))
# learned size-gated multiplier: alpha(ls)=a_lo+(a_hi-a_lo)*sigmoid((ls-k)/w); k,a fitted; leave-one-case-out over distinct params
def pred(th,r): a0,a1,k=th; g=1/(1+math.exp(-(r['ls']-k)/0.7)); return r['x']*(a0+(a1-a0)*g)
def fit(S): 
    res=lambda th:[math.log(pred(th,r)/r['y']) for r in S]+[0.05*(th[0]-1),0.05*(th[1]-1)]
    return least_squares(res,[1,1,24],bounds=([0.1,0.1,20],[3,3,28]),loss='soft_l1',f_scale=0.3).x
th=fit(rows); e=[abs(pred(th,r)/r['y']-1) for r in rows]; print('gated alpha (lo %.2f, hi %.2f, knee 2^%.1f): in-sample median %.0f%% max %.0f%%'%(th[0],th[1],th[2],100*np.median(e),100*max(e)))
ps=sorted({r['p'] for r in rows}); le=[]
for p in ps:
    tr=[r for r in rows if r['p']!=p]; t=fit(tr); le+=[abs(pred(t,r)/r['y']-1) for r in rows if r['p']==p]
print('leave-one-shape-out: median %.0f%% max %.0f%%'%(100*np.median(le),100*max(le)))
