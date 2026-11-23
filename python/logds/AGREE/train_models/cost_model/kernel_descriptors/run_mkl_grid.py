"""Synthetic sweep for the opaque MKL kernels (core 0, 1 thread, one process per point, 2 processes -> min of medians).
Writes results/mkl_grid_v1.txt lines exactly as probe_mkl_opaque prints them."""
import subprocess, itertools, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import timing_core as tc
P='/tmp/pc/pmo'; out=open('results/mkl_grid_v1.txt','w')
env=dict(os.environ, MKL_NUM_THREADS='1')
def run(args):
    best=None
    for _ in range(2):
        r=subprocess.run([*tc.prefix(),P]+[str(x) for x in args],capture_output=True,text=True,env=env,timeout=300).stdout.strip()
        if r: 
            v=[float(x) for x in r.split('|')[1].split()]
            if best is None or v[1 if args[0]=='spmm' else 0]<best[1][1 if args[0]=='spmm' else 0]: best=(r,v)
    return best[0] if best else None
pts=[]
for M,N,K in itertools.product([1,8,64,512,2048],[8,32,128,512,2048],[8,32,128,512,2048]):
    if 2*M*N*K<=2e10 and M*K<=2e7: pts.append(('gemm',M,N,K))
for R,K,N,p,s in itertools.product([1024,16384,262144],[64,1024,16384,262144],[1,4,16,64,256],[1,4,16,64],[0,1]):
    if p>K//2 or R*p>6e6 or 2*R*p*N>3e9 or K*N>4e7 or R*N>4e7: continue
    pts.append(('spmm',R,K,N,p,s))
print(len(pts),'points',flush=True)
for i,a in enumerate(pts):
    r=run(a)
    if r: out.write(r+'\n'); out.flush()
    if i%50==0: print(i,flush=True)
