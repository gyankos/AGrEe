import csv, math, collections
scales=[0.25,0.5,1,2]
sc=lambda v,s: max(2,int(round(v*s)))
def numel(w,s):
    if w=="matmul": return sc(2048,s)*sc(512,s)            # sparse operand bi
    if w=="batched": return sc(32,s)*64*64
    if w=="chain3": return sc(1024,s)*sc(512,s)
    if w=="star": return sc(4096,s)*64
    if w=="triangle": return sc(500,s)**2
    if w=="mttkrp": return sc(128,s)**3
    if w=="ttm": return sc(96,s)**3
    if w=="outer2": return sc(48,s)**2
def load(pref,s,eng):
    d={}
    try:
        for r in csv.DictReader(open("/tmp/sc_%s_%s.csv"%(pref,s))):
            if r["median_ms"] in("","unsupported"): continue
            d[(r["workload"],float(r["density"]),r["variant"],r["phase"])]=float(r["median_ms"])
    except FileNotFoundError: pass
    return d
O={s:load("ours",s,"std") for s in scales}; T={s:load("torch",s,"torch") for s in scales}
routes=[("join(warm)","O",("csf_join","total")),("join cold","O",("auto_join_cold","total")),("dense_own","O",("dense_own","total")),("ours dense exec","O",("auto_dense_exec","dense_full")),("torch dense","T",("dense_einsum","total")),("torch sparse_mm","T",("sparse_mm","total"))]
def slope(xs,ys):
    n=len(xs);mx=sum(map(math.log,xs))/n;my=sum(map(math.log,ys))/n
    return sum((math.log(x)-mx)*(math.log(y)-my) for x,y in zip(xs,ys))/sum((math.log(x)-mx)**2 for x in xs)
print("log-log slope of time vs size of the sparse operand (numel); 1.0 = linear in tensor size. Columns: density 0.1 | 0.01")
print("%-9s"%"work"+"".join(" %-24s"%r[0] for r in routes))
for w in ["matmul","batched","chain3","star","triangle","mttkrp","ttm","outer2"]:
    line="%-9s"%w
    for name,src,(v,ph) in routes:
        cell=[]
        for d in (0.1,0.01):
            xs=[];ys=[]
            for s in scales:
                t=(O if src=="O" else T)[s].get((w,d,v,ph))
                if t: xs.append(numel(w,s)); ys.append(t)
            cell.append("%.2f"%slope(xs,ys) if len(xs)>=3 else "  - ")
        line+=" %-24s"%(" | ".join(cell))
    print(line)
print("\njoin(warm) / dense_own ratio by scale (is the break-even size-invariant?)  density 0.1 | 0.01")
for w in ["matmul","batched","chain3","star","triangle","mttkrp","ttm","outer2"]:
    line="%-9s"%w
    for d in (0.1,0.01):
        cells=[]
        for s in scales:
            a=O[s].get((w,d,"csf_join","total")); b=O[s].get((w,d,"dense_own","total"))
            cells.append("%.2f"%(a/b) if a and b else " - ")
        line+="  "+" ".join(cells)+"   |"
    print(line)
print("\nauto cold (COO out) vs best of ours/torch  by scale, density 0.01:")
for w in ["matmul","batched","chain3","star","triangle","mttkrp","ttm","outer2"]:
    line="%-9s"%w
    for s in scales:
        a=O[s].get((w,0.01,"auto_cold","total")); 
        c=[x for x in (T[s].get((w,0.01,"dense_einsum","total")),T[s].get((w,0.01,"densify_einsum","total")),T[s].get((w,0.01,"sparse_mm","total"))) if x]
        line+="  s=%-4g %s"%(s,"%.2fx"%(min(c)/a) if a and c else " - ")
    print(line)
