import csv,math,sys,collections,statistics as st
from logds.AGREE.experiments.commons.bench_common import verdict
py={r['case']:r for r in csv.DictReader(open('py3_mad.csv'))}
base={r['case']:r for r in csv.DictReader(open('thr/base_all.csv'))}
dfl={}
for r in csv.DictReader(open('table_thin_v3.csv')):
    try: dfl.setdefault(r['case'],float(r['dflops']))
    except: pass
def fam(c): return c.split('_')[0]
def cases(path): return {r['case'] for r in csv.DictReader(open(path))}
def load(d,v,s):
    o={}
    for r in csv.DictReader(open(f'{d}/ab_{v}_{s}.csv')):
        try: o[r['case']]=(float(r['auto_ms']),float(r['auto_mad_ms']),float(r['best_ms']))
        except: pass
    return o
tests={s:cases(f'splitsB/abl_test_{s}.csv') for s in (7,8,9)}
trains={s:cases(f'splitsB/abl_train_{s}.csv') for s in (7,8,9)}
nocut={s:load('abl1c_B2','studentok_nocut',s) for s in (7,8,9)}
on={s:load('abl1c_B','studentok',s) for s in (7,8,9)}
tier={s:load('abl1c_B','studentok_notier',s) for s in (7,8,9)}
def tv(c):
    q=py[c]; return float(q['einsum_tot']),math.hypot(float(q['dens_mad']),float(q['einsum_mad']))
def ok(x): return x=='A' or x.startswith('comparable')
res=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0,0]))   # config -> family -> [A, ok, n]
thr_out={}
for S in (7,8,9):
    # per-family overhead of the decision path (cold call - table best) from the OTHER splits, excluding S's test cases
    ov=collections.defaultdict(list)
    for s2 in (7,8,9):
        if s2==S: continue
        for c,(m,md,b) in nocut[s2].items():
            if c in tests[S] or b<=0: continue
            ov[fam(c)].append(m-b)
    ovf={f:st.median(v) for f,v in ov.items()}
    thr={}
    for f in {fam(c) for c in trains[S]}:
        tr=[c for c in trains[S] if fam(c)==f and c in base and c in dfl and float(base[c]['best_ms'])>0]
        cand=sorted({dfl[c] for c in tr})+[float('inf')]; cand=[0.0]+cand
        def cost(t): return sum((float(base[c]['auto_ms']) if dfl[c]<t else float(base[c]['best_ms'])+ovf.get(f,0.01)) for c in tr)
        thr[f]=min(cand,key=cost)
    thr_out[S]=thr
    for c in tests[S]:
        if c not in base or c not in nocut[S] or c not in py or c not in tier[S] or c not in on[S] or c not in dfl: continue
        try: t,tm=tv(c)
        except: continue
        f=fam(c); bm,bmd=float(base[c]['auto_ms']),float(base[c]['auto_mad_ms']); dm,dmd,_=nocut[S][c]
        cfgs={'fitted per-family threshold':(dm,dmd) if dfl[c]>=thr[f] else (bm,bmd),
              'cut-offs as reported':(on[S][c][0],on[S][c][1]),'dflops tier off':(tier[S][c][0],tier[S][c][1]),'always decide':(dm,dmd),'always default':(bm,bmd),
              'oracle per case (upper bound)':min([(dm,dmd),(bm,bmd)])}
        for k,(m,md) in cfgs.items():
            v=verdict(m,md,t,tm)
            for ff in (f,'ALL'):
                r=res[k][ff]; r[0]+= v=='A'; r[1]+= ok(v); r[2]+=1
fams=['batched','chain3','outer2','star','triangle','ALL']
print('faster% / faster-or-comparable% vs torch.einsum on held-out (split,case) pairs')
print(f"{'config':32s}"+''.join(f"{f:>12s}" for f in fams))
for k in res: print(f"{k:32s}"+''.join(f"{100*res[k][f][0]/res[k][f][2]:5.0f}/{100*res[k][f][1]/res[k][f][2]:<5.0f} " for f in fams), 'n=',res[k]['ALL'][2])
for S in (7,8,9): print('thresholds split',S,{f:(f'{v:.3g}') for f,v in sorted(thr_out[S].items())})

# ---- thresholds for deployment: fitted on ALL cases; and per-split thresholds exported for the real run
import json, sys
ovall=collections.defaultdict(list)
for s2 in (7,8,9):
    for c,(m,md,b) in nocut[s2].items():
        if b>0: ovall[fam(c)].append(m-b)
ovf={f:st.median(v) for f,v in ovall.items()}
allc=set().union(*trains.values())|set().union(*tests.values())
deploy={}
for f in ('batched','chain3','outer2','star','triangle'):
    tr=[c for c in allc if fam(c)==f and c in base and c in dfl and float(base[c]['best_ms'])>0]
    cand=[0.0]+sorted({dfl[c] for c in tr})+[float('inf')]
    cost=lambda t: sum((float(base[c]['auto_ms']) if dfl[c]<t else float(base[c]['best_ms'])+ovf.get(f,0.01)) for c in tr)
    deploy[f]=min(cand,key=cost)
print('deployment thresholds (all cases):',{f:f'{v:.3g}' for f,v in deploy.items()},'overhead us:',{f:round(v*1e3,1) for f,v in ovf.items() if f in deploy})
json.dump({'deploy':{f:(v if v!=float('inf') else sys.float_info.max) for f,v in deploy.items()},'split':{S:{f:(v if v!=float('inf') else sys.float_info.max) for f,v in thr_out[S].items() if f in deploy} for S in thr_out}},open('thr/thresholds.json','w'),indent=1)
