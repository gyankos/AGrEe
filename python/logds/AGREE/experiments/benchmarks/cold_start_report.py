import csv, math, collections, sys
f=sys.argv[1]
T=collections.defaultdict(dict)
for r in csv.DictReader(open(f)):
    if r["engine"]!="std" or r["median_ms"] in("","unsupported"): continue
    T[(r["workload"],float(r["density"]))][(r["variant"],r["phase"])]=float(r["median_ms"])
g=lambda v: math.exp(sum(map(math.log,v))/len(v))
rows=[];reg=[];rj=[];rd=[]
print("%-9s %-6s | %8s %8s | %8s %8s | %8s %8s | %6s %6s | %-6s %-6s %s"%("work","dens","pred_sp","meas_sp","pred_dn","meas_dn","auto_c","best_c","p/m sp","p/m dn","order","picked","regret"))
wrong=0;n=0
for k in sorted(T):
    t=T[k]
    try:
        ps=t[("auto_pred","sparse")]; pdn=t[("auto_pred","dense")]; ms=t[("auto_join_cold","total")]; md=t[("auto_dense_exec","dense_full")] if ("auto_dense_exec","dense_full") in t else t[("auto_dense_exec","dense_tiled")]; md+=t.get(("auto_dense_stage","analysis"),0)+t.get(("auto_dense_stage","prereduce"),0); ac=t[("auto_cold","total")]
    except KeyError: continue
    best=min(ms,md); 
    pred_pick="sparse" if ps<pdn else "dense"; true_pick="sparse" if ms<md else "dense"
    n+=1; wrong+= pred_pick!=true_pick
    rj.append(ps/ms if ps>0 else float('nan')); rd.append(pdn/md); reg.append(ac/best)
    print("%-9s %-6g | %8.3f %8.3f | %8.3f %8.3f | %8.3f %8.3f | %6.2f %6.2f | %-6s %-6s %6.2f"%(k[0],k[1],ps,ms,pdn,md,ac,best,ps/ms if ms else 0,pdn/md,true_pick,pred_pick,ac/best))
ok=[x for x in rj if x==x]
print("\npoints %d  model picks the faster route in %d (wrong %d)"%(n,n-wrong,wrong))
print("cold auto vs best cold route: geo-mean x%.3f, worst x%.2f, >1.10: %d, >1.5: %d"%(g(reg),max(reg),sum(x>1.1 for x in reg),sum(x>1.5 for x in reg)))
print("prediction/measurement  sparse: geo-mean %.2f  rms-log x%.2f   dense: geo-mean %.2f rms-log x%.2f"%(g(ok),math.exp(math.sqrt(sum(math.log(x)**2 for x in ok)/len(ok))),g(rd),math.exp(math.sqrt(sum(math.log(x)**2 for x in rd)/len(rd)))))
