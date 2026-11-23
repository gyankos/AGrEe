import subprocess, re, csv, sys, json
rows=list(csv.DictReader(open('/home/claude/agree/python/logds/AGREE/train_models/cost_model/kernel_descriptors/results/probegen_batch1_host2_h1.csv')))
out=[]
for r in rows:
    if r['kernel']!='dot_blocked': continue
    a=r['params'].split(); f='/tmp/cg/o.%s'%'_'.join(a)
    cmd=['taskset','-c','1','valgrind','--tool=callgrind','--cache-sim=yes','--I1=32768,8,64','--D1=49152,12,64','--LL=2097152,16,64','--toggle-collect=*DotRowsBlocked*','--callgrind-out-file='+f,'/tmp/cfg_new/probe_kernel_cost','dot_blocked']+a
    subprocess.run(cmd,capture_output=True,text=True,timeout=3000)
    t=open(f).read()
    ev=re.search(r'^events: (.*)$',t,re.M).group(1).split(); s=[int(x) for x in re.search(r'^summary: (.*)$',t,re.M).group(1).split()]
    d=dict(zip(ev,s))
    calls=sum(int(m.group(1)) for m in re.finditer(r'^cfn=\(\d+\)[^\n]*DotRowsBlocked[^\n]*\ncalls=(\d+)',t,re.M))
    out.append(dict(params=r['params'],y=float(r['measured_ns']),ev=d,calls=calls)); print(r['params'],d,calls,flush=True)
json.dump(out,open('/tmp/cg/dot_blocked.json','w'))
