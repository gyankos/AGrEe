"""Checkpoint logic of the pipeline (with harmless shell commands) and evaluate_real on mock CSVs. Run from the repo root: python -m pytest python/logds/AGREE/tests/test_pipeline.py -q"""
import json, os, sys, types
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); 
from logds.AGREE.train_models import agree_pipeline as ap


def mk(tmp, **kw):
    a = types.SimpleNamespace(work=str(tmp), force=kw.get('force'), dry_run=kw.get('dry_run', False), no_taskset=True, mkl_root='/nonexistent'); return ap.Pipeline(a)


def test_step_is_skipped_when_done_and_redone_when_input_or_command_changes(tmp_path):
    inp = tmp_path / 'in.txt'; inp.write_text('1'); out = tmp_path / 'out.txt'; cmd = ['bash', '-c', f'cat {inp} > {out}; echo x >> {tmp_path}/count']
    P = mk(tmp_path); assert P.step('s', cmd, [str(inp)], [str(out)]) is True
    P = mk(tmp_path); assert P.step('s', cmd, [str(inp)], [str(out)]) is False                     # checkpointed
    inp.write_text('2'); P = mk(tmp_path); assert P.step('s', cmd, [str(inp)], [str(out)]) is True and out.read_text() == '2'   # input changed
    P = mk(tmp_path); assert P.step('s', cmd + ['#'], [str(inp)], [str(out)]) is True                # command (arguments) changed
    out.unlink(); P = mk(tmp_path); assert P.step('s', cmd + ['#'], [str(inp)], [str(out)]) is True    # output missing
    assert len(open(tmp_path / 'count').read().split()) == 4


def test_downstream_steps_rerun_after_an_upstream_rerun_and_force(tmp_path):
    a = tmp_path / 'a'; b = tmp_path / 'b'
    def run(P): return P.step('A', ['bash', '-c', f'echo 1 > {a}'], [], [str(a)]), P.step('B', ['bash', '-c', f'cp {a} {b}'], [str(a)], [str(b)])
    assert run(mk(tmp_path)) == (True, True); assert run(mk(tmp_path)) == (False, False)
    assert run(mk(tmp_path, force='A')) == (True, True)                                              # forcing A recomputes what follows


def test_failed_step_leaves_no_stamp_and_reports(tmp_path):
    P = mk(tmp_path)
    with pytest.raises(SystemExit): P.step('bad', ['bash', '-c', 'exit 3'], [], [])
    assert not os.path.exists(tmp_path / '.stamps' / 'bad.json')


def test_line_loop_resumes_after_interruption(tmp_path):
    log = tmp_path / 'log'; lines = [f'echo {i} >> {log}' for i in range(5)]
    P = mk(tmp_path); (tmp_path / '.stamps' / 'm.done').write_text('0\n1\n2\n')                         # three lines were finished before the interruption
    assert P.lines('m', lines, None) is True and log.read_text().split() == ['3', '4']
    assert mk(tmp_path).lines('m', lines, None) is False


def test_dry_run_runs_nothing(tmp_path):
    P = mk(tmp_path, dry_run=True); out = tmp_path / 'o'; assert P.step('s', ['bash', '-c', f'touch {out}'], [], [str(out)]) is True and not out.exists() and not (tmp_path / '.stamps' / 's.json').exists()


def test_cli_dry_run_lists_every_stage(tmp_path, capsys):
    ap.main(['--work', str(tmp_path), '--dry-run', '--expert', 'both', '--no-taskset']); t = capsys.readouterr().out
    for s in ('a1_machine_constants', 'b1_cover', 'b2_fit_complexity', 'c1_generate_exp_1a', 'c1_generate_exp_1bc', 'c1_generate_exp_1d', 'c4_measure_routes' if False else 'c3_query_list', 'd1_cost_models', 'd3a_experts_cart', 'd3b_experts_dualhead', 'd4_student_fwd', 'd5_gateway_bwd', 'd6_gate_labels_train'): assert s in t, s


def test_merge_csv_drops_repeated_headers(tmp_path):
    (tmp_path / '1.csv').write_text('a,b\n1,2\n'); (tmp_path / '2.csv').write_text('a,b\n3,4\n'); ap.merge_csv([str(tmp_path / '1.csv'), str(tmp_path / '2.csv'), str(tmp_path / 'none.csv')], str(tmp_path / 'm.csv'))
    assert (tmp_path / 'm.csv').read_text() == 'a,b\n1,2\n3,4\n'


def test_evaluate_real_on_mock_files(tmp_path):
    from logds.AGREE.experiments.commons import evaluate_real as ev
    from logds.AGREE.train_models.expert_stack.teacher.train_eval import main as te
    rng = np.random.default_rng(0); rows = []
    for c in range(40):
        N = int(rng.integers(10, 100))
        for r_i, route in enumerate(('r.a', 'r.b', 'r.c')):
            for rep in range(3): rows.append({'case': f'case{c}', 'route': route, 'algo': route, 'bwd': 0, 'ms': (0.01 * N * (1 + r_i * (0.5 if c % 2 else -0.2))) * (1 + rng.normal(0, .03)), 'status': 'ok', 'N': N, 'k': 3})
    pd.DataFrame(rows).to_csv(tmp_path / 'table.csv', index=False)
    te(['train', '--table', str(tmp_path / 'table.csv'), '--out', str(tmp_path / 'dh'), '--epochs', '15', '--model', 'forest'])
    cpp = [{'suite': 's', 'case': f'case{c}', 'phase': 'fwd', 'median_ms': 0.012 * (10 + c) * (1 + rng.normal(0, .02)), 'engine': 'auto'} for c in range(40) for _ in range(3)]
    pyr = [{'suite': 's', 'case': f'case{c}', 'phase': 'fwd', 'variant': v, 'median_ms': 0.02 * (10 + c) * f} for c in range(40) for v, f in (('dense', 1.0), ('csr', 1.5)) for _ in range(3)]
    pd.DataFrame(cpp).to_csv(tmp_path / 'cpp.csv', index=False); pd.DataFrame(pyr).to_csv(tmp_path / 'py.csv', index=False)
    df, S = ev.main(['--results', str(tmp_path / 'cpp.csv'), '--python', str(tmp_path / 'py.csv'), '--table', str(tmp_path / 'table.csv'), '--dualhead', str(tmp_path / 'dh'), '--out', str(tmp_path / 'o.csv')])
    assert len(df) == 40 and S['rows_in_table'] == 40 and {'model_X_ms', 'train_route_ms', 'py_ms', 'cpp_over_py', 'oracle_ms', 'model_status'} <= set(df.columns)
    assert 0.3 < S['model_over_train_median'] < 3 and S['cpp_over_python_geomean'] < 1.0
