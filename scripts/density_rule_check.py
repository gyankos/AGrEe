import csv, math, collections
def load(f):
    d=collections.defaultdict(dict)
    for r in csv.DictReader(open(f)):
        if r["median_ms"] in("","unsupported"): continue
        d[(r["workload"],float(r["density"]))][(r["engine"],r["variant"],r["phase"])]=float(r["median_ms"])
    return d
O=load("/tmp/cold6.csv"); P=load("/tmp/p6.csv")
pts=[]
for k in sorted(O):
    o=O[k]; p=P.get(k,{})
    try:
        S=o[("std","auto_join_cold","total")]
        Dx=o[("std","auto_dense_exec","dense_full")] if ("std","auto_dense_exec","dense_full") in o else o[("std","auto_dense_exec","dense_tiled")]
        Dx+=o.get(("std","auto_dense_stage","analysis"),0)
        td=p[("torch","dense_einsum","total")]; tde=p[("torch","densify_einsum","total")]
    except KeyError: continue
    M=p.get(("torch","sparse_mm","total"))
    A=o[("std","auto_cold","total")]
    D=min(Dx,td,tde)
    pts.append(dict(k=k,S=S,D=D,M=M,A=A,orc=min(x for x in (S,D,M) if x)))
g=lambda v: math.exp(sum(map(math.log,v))/len(v))
def eval_rule(pick):
    r=[p[pick(p)]/p["orc"] if pick(p)!="A" else p["A"]/p["orc"] for p in pts]
    return g(r),max(r),sum(x>1.1 for x in r)
def pick_thr(th,sm_th=None):
    def f(p):
        if p["M"] and sm_th is not None and p["k"][1]<=sm_th: return "M"
        return "S" if p["k"][1]<th else "D"
    return f
dens=sorted({p["k"][1] for p in pts})
best=min(((eval_rule(pick_thr(t))[0],t) for t in dens+[1.01]))
print("points",len(pts))
print("oracle among {ours join, best dense (ours/torch), torch sparse_mm}: 1.000")
print("cost-model auto (cold)            : geo %.3f worst %.2f >1.10: %d"%eval_rule(lambda p:"A"))
print("ONE global density threshold %.3f : geo %.3f worst %.2f >1.10: %d"%((best[1],)+eval_rule(pick_thr(best[1]))))
# per workload threshold (in-sample) and leave-one-density-out is not meaningful with 7 densities, so report in-sample
ws=sorted({p["k"][0] for p in pts}); tot=[]; wl=[]
for w in ws:
    sub=[p for p in pts if p["k"][0]==w]
    cands=sorted({p["k"][1] for p in sub})+[1.01]
    bt=min(cands,key=lambda t:g([ (p["S"] if p["k"][1]<t else p["D"])/p["orc"] for p in sub]))
    r=[(p["S"] if p["k"][1]<bt else p["D"])/p["orc"] for p in sub]; tot+=r
    print("  %-9s best threshold %.3f -> geo %.3f worst %.2f"%(w,bt,g(r),max(r)))
print("per-workload threshold (in-sample)  : geo %.3f worst %.2f >1.10: %d"%(g(tot),max(tot),sum(x>1.1 for x in tot)))
# with torch sparse_mm available, density rule for it
mm=[p for p in pts if p["M"]]
print("sparse_mm available at %d points; wins (is the oracle) at %d"%(len(mm),sum(p["M"]==p["orc"] for p in mm)))
print("   its winning densities:",sorted(p["k"][1] for p in mm if p["M"]==p["orc"]))
