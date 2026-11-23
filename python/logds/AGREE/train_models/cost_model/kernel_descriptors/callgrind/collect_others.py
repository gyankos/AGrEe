import subprocess, re, csv, sys, json, os
D='/home/claude/agree/python/logds/AGREE/train_models/cost_model/kernel_descriptors/results/'
TOG=dict(dot_cells='*DotCellsVec*',outer='*OuterRows*',star_bwd='*StarBwdRS*',chain_tile='*ChainTile*')
out=[]
for fn in ('probegen_batch1_host2_h1.csv','probegen_batch2_host2_h1.csv'):
    for r in csv.DictReader(open(D+fn)):
        k=r['kernel']
        if k not in TOG: continue
        a=r['params'].split(); f='/tmp/cg/o.%s.%s'%(k,'_'.join(a))
        cmd=['taskset','-c','1','valgrind','--tool=callgrind','--cache-sim=yes','--I1=32768,8,64','--D1=49152,12,64','--LL=2097152,16,64','--toggle-collect='+TOG[k],'--callgrind-out-file='+f,'/tmp/cfg_new/probe_kernel_cost',k]+a+(['x'] if k=='outer' else [])
        try: subprocess.run(cmd,capture_output=True,text=True,timeout=900)
        except subprocess.TimeoutExpired: print('TIMEOUT',k,a,flush=True); continue
        if not os.path.exists(f): continue
        t=open(f).read(); m=re.search(r'^summary: (.*)$',t,re.M)
        if not m: continue
        ev=re.search(r'^events: (.*)$',t,re.M).group(1).split(); d=dict(zip(ev,[int(x) for x in m.group(1).split()]))
        pat=TOG[k].strip('*'); ids={x.group(1) for x in re.finditer(r'^c?fn=\((\d+)\) [^\n]*'+pat,t,re.M)}
        calls=sum(int(x.group(2)) for x in re.finditer(r'^cfn=\((\d+)\)[^\n]*\ncalls=(\d+)',t,re.M) if x.group(1) in ids)
        out.append(dict(kernel=k,params=r['params'],y=float(r['measured_ns']),ev=d,calls=calls)); print(k,r['params'],d.get('Ir'),calls,flush=True)
        json.dump(out,open('/tmp/cg/others.json','w'))
