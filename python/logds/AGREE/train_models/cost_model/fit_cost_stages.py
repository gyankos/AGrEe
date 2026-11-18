import csv, math, collections, sys, numpy as np
from scipy.optimize import nnls
feat, data = sys.argv[1], sys.argv[2]; hold=set(sys.argv[3].split(",")) if len(sys.argv)>3 else set()
EX_SCAN, EX_NNZ = 0.85, 11.4
names=("f_mac","f_copy","f_scan","f_node_sparse","f_node_dense","f_inner","f_seek","f_term","f_row")
F=collections.defaultdict(dict); CNT={}
for r in csv.DictReader(open(feat)):
    k=(r["workload"],float(r["density"])); F[k][r["kind"]]=[float(r[n]) for n in names]; CNT[k]={x:float(r[x]) for x in ("out_cells","out_elems","sparse_numel","sparse_nnz")}
T=collections.defaultdict(dict)
for r in csv.DictReader(open(data)):
    if r["engine"]=="std" and r["median_ms"] not in("","unsupported"): T[(r["workload"],float(r["density"]))][(r["variant"],r["phase"])]=float(r["median_ms"])*1e6
def get(k,v):
    for (a,b),t in T[k].items():
        if a==v: return t
keys=[k for k in sorted(T) if k in F and get(k,"auto_join_exec") and get(k,"auto_dense_exec")]
def ex(k): return EX_SCAN*CNT[k]["out_elems"]+EX_NNZ*min(CNT[k]["out_cells"],CNT[k]["out_elems"])
EXC=None
train=[k for k in keys if k[0] not in hold and k[0]!="star"]
def wfit(A,y):
    A=np.array(A,float);y=np.array(y,float);w=1/y;return nnls(A*w[:,None],y*w)[0]
cd=wfit([[F[k]["dense"][0],F[k]["dense"][1],CNT[k]["sparse_numel"],CNT[k]["sparse_nnz"],CNT[k]["out_elems"],min(CNT[k]["out_cells"],CNT[k]["out_elems"])] for k in train],[get(k,"auto_dense_exec") for k in train])
EX_SCAN,EX_NNZ=cd[4],cd[5]
idx=[2,3,4,5,6,7,8]
ts=[k for k in train if F[k]["sparse"][0]>=0]
cs=wfit([[F[k]["sparse"][i] for i in idx]+[CNT[k]["out_cells"]] for k in ts],[get(k,"auto_join_exec") for k in ts])
const=dict(mac=cd[0],copy=cd[1],zero=cd[2],scatter=cd[3],extract_scan=cd[4],extract_nnz=cd[5],**{names[i][2:]:v for i,v in zip(idx,cs[:-1])},out_cell=cs[-1])
print("constants:",", ".join("%s=%.4g"%(a,b) for a,b in const.items()))
def ps(k):
    f=F[k]["sparse"]; return sum(const[names[i][2:]]*f[i] for i in idx)+const["out_cell"]*CNT[k]["out_cells"]
def pd(k):
    f=F[k]["dense"]; return const["mac"]*f[0]+const["copy"]*f[1]+const["zero"]*CNT[k]["sparse_numel"]+const["scatter"]*CNT[k]["sparse_nnz"]+ex(k)
g=lambda v: math.exp(sum(map(math.log,v))/len(v)); rms=lambda v: math.exp(math.sqrt(sum(math.log(x)**2 for x in v)/len(v)))
for label,ks in (("train (all but star%s)"%("".join(","+h for h in hold)),train),("hold-out",[k for k in keys if k[0] in hold])):
    ks=[k for k in ks if F[k]["sparse"][0]>=0]
    if not ks: continue
    rs=[ps(k)/get(k,"auto_join_exec") for k in ks]; rd=[pd(k)/get(k,"auto_dense_exec") for k in ks]
    wrong=0;reg=[]
    for k in ks:
        a,b=get(k,"auto_join_exec"),get(k,"auto_dense_exec"); pick_s=ps(k)<pd(k); wrong+=pick_s!=(a<b); reg.append((a if pick_s else b)/min(a,b))
    print("%-28s join rms x%.2f  dense rms x%.2f  wrong picks %d/%d  regret geo %.3f worst %.2f"%(label,rms(rs),rms(rd),wrong,len(ks),g(reg),max(reg)))
by=collections.defaultdict(list)
for k in keys:
    if F[k]["sparse"][0]<0: continue
    by[k[0]].append((k[1],ps(k)/get(k,"auto_join_exec"),pd(k)/get(k,"auto_dense_exec")))
for w,l in sorted(by.items()): print("  %-9s sparse "%w+" ".join("%g:%.2f"%(d,a) for d,a,b in sorted(l,reverse=True))+"   dense "+" ".join("%.2f"%b for d,a,b in sorted(l,reverse=True)))
print("\nDEBUG dense exec (ms) vs components @ mac=.0058 copy=.1:")
for k in keys:
    if k[1] in (0.5,0.05,0.003) and k[0] in ("matmul","triangle","mttkrp","ttm","chain3"):
        f=F[k]["dense"]; print("%-9s %-6g exec=%8.3f extract=%7.3f gemm~%7.3f copy~%7.3f numel=%.3g nnz=%.3g out_elems=%.3g cells=%.3g"%(k[0],k[1],get(k,"auto_dense_exec")/1e6,ex(k)/1e6,0.0058*f[0]/1e6,0.1*f[1]/1e6,CNT[k]["sparse_numel"],CNT[k]["sparse_nnz"],CNT[k]["out_elems"],CNT[k]["out_cells"]))
