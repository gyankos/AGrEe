#!/usr/bin/env python3
"""The initial layout of THIS machine, before any probe: what the operating system says about the hierarchy, and which execution ports LLVM's scheduling model of this CPU (llvm-mca) gives to each
operation class. Every item carries where it came from. Probes overrule both: a cache size the probes measured replaces the one the OS reports (a hypervisor can report anything), and a port set that
would make a class slower than the probes measured it is left out. usage: layout.py [--constants machine_constants.json] [--mcpu native]   (with --constants: stored there under "layout")"""
import argparse, glob, json, os, shutil, subprocess

# one representative instruction per class of hw.OpClass that the port model covers; {r} = xmm / ymm / zmm
SNIPPETS = dict(FMA='vfmadd231ps %{r}1, %{r}2, %{r}3', FP_ADD='vaddps %{r}1, %{r}2, %{r}3', VEC_ALU='vpaddd %{r}1, %{r}2, %{r}3', SHUFFLE='vshufps $0, %{r}1, %{r}2, %{r}3',
                FP_DIV='vdivps %{r}1, %{r}2, %{r}3', FP_SQRT='vsqrtps %{r}1, %{r}3', LOAD='vmovups (%rax), %{r}0', STORE='vmovups %{r}0, (%rax)')
SLACK = 1.15          # a table bound may exceed the measured cost per operation by this much before the class is left out


def read(path):
    try:
        with open(path) as f: return f.read().strip()
    except OSError: return None


def os_layout():
    """caches, the cores that share them, SMT and NUMA from sysfs; `virtualized` when the CPU says a hypervisor is under it (then sizes are the hypervisor's claim)"""
    caches = []
    for d in sorted(glob.glob('/sys/devices/system/cpu/cpu0/cache/index*')):
        size = read(f'{d}/size')
        if not size: continue
        mult = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}.get(size[-1], 1)
        num = lambda f: int(v) if (v := read(f'{d}/{f}')) else None
        caches.append(dict(level=num('level'), type=read(f'{d}/type'), bytes=int(size.rstrip('KMG')) * mult, ways=num('ways_of_associativity'), sets=num('number_of_sets'), line=num('coherency_line_size'),
                           shared_cpus=read(f'{d}/shared_cpu_list')))
    nodes = {os.path.basename(d): dict(cpus=read(f'{d}/cpulist'), distance=read(f'{d}/distance')) for d in sorted(glob.glob('/sys/devices/system/node/node[0-9]*'))}
    cpuinfo = read('/proc/cpuinfo') or ''
    return dict(source='os: /sys/devices/system/{cpu,node}, /proc/cpuinfo', cpus=os.cpu_count(), smt_siblings=read('/sys/devices/system/cpu/cpu0/topology/thread_siblings_list'), caches=caches, numa=nodes,
                virtualized=' hypervisor' in cpuinfo)


def llvm_ports(vector_bytes, mcpu='native', tool='llvm-mca'):
    """class -> {ports, uops}: the ports llvm-mca's model lets one instruction of the class use, and the micro-operations it puts on them. None when llvm-mca is absent or does not know the CPU."""
    exe = shutil.which(tool)
    if not exe: return None
    reg = {16: 'xmm', 32: 'ymm', 64: 'zmm'}[vector_bytes]; out = {}; cpu = None
    for cls, text in SNIPPETS.items():
        r = subprocess.run([exe, f'-mcpu={mcpu}', '--instruction-tables', '--json'], input=text.replace('{r}', reg) + '\n', capture_output=True, text=True, timeout=60)
        if r.returncode: continue
        doc = json.loads(r.stdout[r.stdout.index('{'):]); names = doc['TargetInfo']['Resources']; cpu = doc['TargetInfo'].get('CPUName', cpu); region = doc['CodeRegions'][0]
        use = {names[u['ResourceIndex']]: u['ResourceUsage'] for u in region['ResourcePressureView']['ResourcePressureInfo'] if u['InstructionIndex'] == 0 and u['ResourceUsage'] > 0}
        if use: out[cls] = dict(ports=sorted(use), uops=round(sum(use.values()), 3))
    version = subprocess.run([exe, '--version'], capture_output=True, text=True).stdout
    version = next((l.strip() for l in version.splitlines() if 'version' in l), 'llvm-mca')
    return dict(source=f'table: {version}, scheduling model of {cpu or mcpu}', classes=out) if out else None


def measured_cost(constants, cls):
    """cycles per operation of the class as the probes measured it, or None"""
    c = {k: v['value'] for k, v in constants.items() if v['value'] is not None}; clock = c.get('clock_ghz')
    if cls in ('LOAD', 'STORE'):
        v = c.get(f'{cls.lower()}_ports_per_cycle'); return 1.0 / v if v else None
    v = c.get(f'op_tp_ns_{cls}'); return v * clock if v and clock else None


def reconcile(ports, constants):
    """the table's classes that do not contradict the probes: {class: {ports, uops}} and {class: why it was left out}"""
    kept, left = {}, {}
    for cls, e in ports.items():
        table, meas = e['uops'] / len(e['ports']), measured_cost(constants, cls)
        if meas is not None and table > SLACK * meas: left[cls] = f'the table gives at best {table:.2f} cycles per operation, the probe measured {meas:.2f}'
        else: kept[cls] = e
    return kept, left


def layout(constants, mcpu='native'):
    """the "layout" entry of a machine_constants.json"""
    out = dict(os=os_layout()); c = {k: v['value'] for k, v in constants.items()}
    checks = []
    for level, key in ((1, 'l1_size_bytes'), (2, 'l2_size_bytes'), (3, 'llc_size_bytes')):
        said = next((x['bytes'] for x in out['os']['caches'] if x['level'] == level and x['type'] != 'Instruction'), None)
        used = c.get(key)
        if said and used and abs(said / used - 1) > 0.25: checks.append(f'L{level}: the OS reports {said >> 10} KiB, {used >> 10} KiB is used (probe)')
    out['disagreements'] = checks
    ports = llvm_ports(int(c.get('vector_bytes') or 32), mcpu)
    if ports:
        kept, left = reconcile(ports['classes'], constants); out['ports'] = dict(source=ports['source'], classes=kept, left_out=left)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--constants'); ap.add_argument('--mcpu', default='native'); a = ap.parse_args()
    if not a.constants:
        print(json.dumps(dict(os=os_layout(), ports=llvm_ports(32, a.mcpu)), indent=1))
    else:
        with open(a.constants) as f: doc = json.load(f)
        doc['layout'] = layout(doc['constants'], a.mcpu)
        with open(a.constants, 'w') as f: json.dump(doc, f, indent=1)
        print(json.dumps({k: v for k, v in doc['layout'].items() if k != 'os'}, indent=1))
