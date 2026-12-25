"""The tools behind the editor that need neither a page nor the engine: the timing core, the constants in the route decision's machine file, the training's folder. python -m pytest python/logds/AGREE/tests/test_gui_tools.py -q"""
import json, os, subprocess, sys
import pytest

GUI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'gui'); sys.path.insert(0, GUI)
import cores, route_machine as rm, training


@pytest.fixture
def one(tmp_path, monkeypatch):
    for k in ('LOGDS_TIMING_CPU', 'SHIELD', 'GOVERNOR'): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cores.tc.bench_cores(), 'rank', lambda n, *a, **k: ([max(cores.tc.bench_cores().online_cpus())], [])); return lambda core=None: cores.Cores(core, state=tmp_path)


def test_core_is_chosen_once_and_remembered(one, monkeypatch):
    c = one(); assert c.core == max(c.online) and 'measured' in c.how and os.environ['LOGDS_TIMING_CPU'] == str(c.core)
    monkeypatch.delenv('LOGDS_TIMING_CPU'); monkeypatch.setattr(cores.tc.bench_cores(), 'rank', lambda *a, **k: pytest.fail('measured again')); again = one(); assert again.core == c.core and 'earlier' in again.how
    assert one(min(c.online)).how == 'given'
    assert c.train not in c.siblings or not c.rest


def test_one_timed_job_at_a_time_on_that_core(one):
    c = one()
    with c.timed('a') as job:
        assert c.describe()['doing'] == 'a' and job.env['OMP_NUM_THREADS'] == '1'
        out = subprocess.run(job.command(['grep', 'Cpus_allowed_list', '/proc/self/status']), capture_output=True, text=True, env=job.env).stdout; assert out.split()[-1] == str(c.core)
        with pytest.raises(cores.Busy, match='timing a'):
            with c.timed('b'): pass
    with c.timed('b'): pass
    with pytest.raises(ZeroDivisionError):
        with c.timed('c'): 1 // 0
    assert c.doing is None and not c.lock.locked()


def test_constants_in_the_machine_file(tmp_path):
    base = tmp_path / 'machine.conf'; base.write_text('# note\nparam llc_cells 6.8e+07\nparam hp4_us 1.4   # touch\nparam l1_bytes 32768\n'); k = {'llc_size_bytes': {'value': 8 << 20, 'prov': 'measured'}, 'l1_size_bytes': {'value': 32768, 'prov': 'os'}}
    rows = {r['param']: r for r in rm.compare(k, base)}; assert 'l1_bytes' not in rows and rows['llc_cells']['new'] == 2 << 20 and not rows['llc_cells']['chosen'] and rows['plan.l3_bytes']['old'] == 16 << 20        # probed only: shown, not proposed
    k['llc_size_bytes']['prov'] = 'refined'; out = tmp_path / 'out.conf'; rm.write(k, out, base=base); v = rm.read(out); assert v['llc_cells'] == 2 << 20 and v['plan.l3_bytes'] == 8 << 20 and v['hp4_us'] == 1.4 and out.read_text().count('param llc_cells') == 1
    rm.write(k, out, params=['plan.l3_bytes'], base=base); assert rm.read(out)['llc_cells'] == 6.8e7 and '6.8e+07' in base.read_text()


def test_a_training_refuses_what_is_not_a_table(one, tmp_path):
    t = training.Training(one(), str(tmp_path), sys.executable); f = tmp_path / 'x.csv'; f.write_text('a,b\n1,2\n')
    with pytest.raises(ValueError, match='not a route table'): t.start({'table': str(f)})
    with pytest.raises(ValueError, match='unknown size'): t.start({'size': 'huge'})
    assert t.state == 'idle' and t.since(0)['events'] == []
