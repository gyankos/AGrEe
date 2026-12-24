"""the GUI exports: the machine graph (hw.py parameters, provenance, probe per parameter, live frames) and the decision-model graph."""
import json, os, subprocess, sys, tempfile
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..')); GUI = os.path.join(ROOT, 'python/logds/AGREE/gui')
CONST = os.path.join(ROOT, 'python/logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/portable/example_output/dev_vm_machine_constants.json')

def run(*a): return subprocess.run([sys.executable, '-I', *a], capture_output=True, text=True, check=True).stdout

def test_machine_snapshot_uses_hw_parameters():
    j = json.loads(run(os.path.join(GUI, 'export_machine.py'), 'snapshot', '--constants', CONST))
    keys = {p['key']: p for p in j['parameters']}
    assert keys['mem.l1_data.size_bytes']['provenance'] != 'default' and keys['mem.l1_data.size_bytes']['constants'] == ['l1_size_bytes']
    assert keys['mem.l1_data.size_bytes']['probes'] and keys['core.rob_entries']['default'] is not None
    assert keys['core.clock_ghz']['constants'] == ['clock_ghz']          # the cycle conversion does not make l1_ns a source of the clock
    assert j['summary']['default'] > 0 and any(c['id'] == 'L1 Data' for c in j['components'])

def test_machine_live_frames_follow_the_constants():
    C = json.load(open(CONST))['constants']
    with tempfile.TemporaryDirectory() as d:
        ev = os.path.join(d, 'ev.jsonl')
        with open(ev, 'w') as f:
            for i, (k, v) in enumerate(C.items()): f.write(json.dumps(dict(seq=i + 1, t=0, name=k, value=v['value'], prov=v['prov'], method=v['method'])) + '\n')
        fr = json.loads(run(os.path.join(GUI, 'export_machine.py'), 'replay', '--events', ev))
    assert len(fr) == len(C) and not [x for x in fr if 'error' in x]
    l1 = [c for x in fr for c in x['changed'] if c['key'] == 'mem.l1_data.size_bytes']
    assert len(l1) == 1 and l1[0]['new'] == int(C['l1_size_bytes']['value'])      # one frame sets it, from the generic default to the measured value

def test_decision_graph():
    student = os.path.join(ROOT, 'python/logds/AGREE/parities/student_parity.txt')            # the parity fixture (versioned); the trained models live outside the repo
    j = json.loads(run(os.path.join(GUI, 'export_decision.py'), '--student', student))
    ids = {n['id'] for n in j['nodes']}; assert {'Gate', 'Gateway', 'Standardise', 'Experts', 'Pick', 'Route'} <= ids
    assert all(e['from'] in ids and e['to'] in ids for e in j['edges'])
    last = [n for n in j['nodes'] if n['id'].startswith('Layer')][-1]
    tau = [float(l.split()[1]) for l in open(student) if l.startswith('tau')][0]
    assert last['params']['tau'] == tau and last['params']['routes'] == last['params']['out']
