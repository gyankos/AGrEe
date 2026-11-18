import csv, collections
names=("f_mac","f_copy","f_scan","f_node_sparse","f_node_dense","f_inner","f_seek","f_term","f_row")
C=dict(mac=0.003847,copy=0.544,scan=0.0,node_sparse=0,node_dense=18.24,inner=0,seek=0.5718,term=2.107,row=0)   # warm: no conversion; cold-fit constants
OC=3.81
scales=[0.25,0.5,1,2]
def pred(s):
    out={}
    for r in csv.DictReader(open("/tmp/feat_s%s.csv"%s)):
        k=(r["workload"],float(r["density"])); f=[float(r[n]) for n in names]
        if r["kind"]=="sparse" and f[2]>=0: out.setdefault(k,{})["j"]=sum(C[n[2:]]*v for n,v in zip(names,f) if n[2:] in C and n not in("f_mac","f_copy"))+OC*float(r["out_cells"])
        if r["kind"]=="dense": out.setdefault(k,{})["d"]=C["mac"]*f[0]+C["copy"]*f[1]
    return out
def meas(s):
    d={}
    for r in csv.DictReader(open("/tmp/sc_ours_%s.csv"%s)):
        if r["engine"]=="std" and r["phase"]=="total" and r["median_ms"] not in("","unsupported"): d[(r["workload"],float(r["density"]),r["variant"])]=float(r["median_ms"])
    return d
P={s:pred(s) for s in scales}; M={s:meas(s) for s in scales}
print("join/dense ratio: measured (csf_join warm / dense_own) vs predicted (join excl. conversion / dense GEMM plan)  [per scale 0.25 0.5 1 2]")
for d in (0.1,0.01):
    print("density",d)
    for w in ["matmul","batched","chain3","star","triangle","mttkrp","ttm","outer2"]:
        m=[];p=[]
        for s in scales:
            a=M[s].get((w,d,"csf_join"));b=M[s].get((w,d,"dense_own")); m.append("%6.2f"%(a/b) if a and b else "   -  ")
            q=P[s].get((w,d),{}); p.append("%6.2f"%(q["j"]/q["d"]) if "j" in q and "d" in q and q["d"]>0 else "   -  ")
        print("  %-9s measured %s   predicted %s"%(w," ".join(m)," ".join(p)))
