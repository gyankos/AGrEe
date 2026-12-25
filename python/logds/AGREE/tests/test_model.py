"""Programs and YAML models from Python (pipeline/model.py, nanobind module). Needs the built module:
    cmake -S . -B build -DLOGDS_BUILD_PYTHON=ON && cmake --build build --target logds_core
    PYTHONPATH=build/python python -m pytest --pyargs logds.AGREE.tests.test_model -q        (or: python -m logds.AGREE.tests.test_model)"""
import os, tempfile, unittest

import numpy as np

from logds import AGREE as agree

SOURCE = '''program demo:
in: static Xs [N,3] static Y [N,1];
par: rand with seed 1 scale 0.1 W [3,1]
     zero B [1,1];
Hidden := Xs W + B
P := σ(Hidden)
loss := Σ (P - Y)²
out: fit := AdamW(loss){lr=0.05}
     P
training with 200 steps
track: Hidden
'''


def data(n=64):
    x = np.random.default_rng(0).standard_normal((n, 3)).astype(np.float32); return x, (x @ [[2.0], [-1.0], [0.5]] > 0).astype(np.float32)


class ModelTest(unittest.TestCase):
    def setUp(self): self.x, self.y = data(); self.m = agree.compile(SOURCE)

    def test_train_then_test(self):
        seen = []; r = self.m.run({'Xs': self.x, 'Y': self.y}, on_step=seen.append, every=50)
        self.assertEqual([s.step for s in seen], [0, 50, 100, 150, 199]); self.assertEqual(list(seen[0].norms), ['fit'])
        name, = seen[0].losses; self.assertLess(seen[-1].losses[name], 0.5 * seen[0].losses[name]); self.assertEqual(seen[0].tracked['Hidden'].shape, (64, 1))
        P = r.outputs['P']; self.assertGreater(((P > 0.5) == self.y).mean(), 0.95)
        want = 1 / (1 + np.exp(-(self.x @ r.parameters['W'] + r.parameters['B']))); np.testing.assert_allclose(P, want, atol=1e-5)      # the outputs belong to the returned parameters
        again = self.m.run(train=False); np.testing.assert_allclose(again.outputs['P'], P, atol=1e-6)                                    # testing uses them
        np.testing.assert_array_equal(again.parameters['W'], r.parameters['W'])
        fewer = self.m.run({'Xs': self.x[:5]}, train=False).outputs['P']; np.testing.assert_allclose(fewer, P[:5], atol=1e-6)            # another batch size
        self.m.reset(); self.assertNotEqual(self.m.run({'Xs': self.x}, train=False).parameters['W'].tolist(), r.parameters['W'].tolist())

    def test_save_resume_is_one_run(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'm.yaml'); whole = self.m.run({'Xs': self.x, 'Y': self.y}, steps=40).parameters['W']
            a = agree.compile(SOURCE); a.run({'Xs': self.x, 'Y': self.y}, steps=25, save=f)
            b = agree.compile(SOURCE); r = b.run({'Xs': self.x, 'Y': self.y}, steps=15, resume=f); np.testing.assert_allclose(r.parameters['W'], whole, atol=1e-5)

    def test_stop_and_errors_in_the_callback(self):
        n = []; r = self.m.run({'Xs': self.x, 'Y': self.y}, on_step=lambda s: n.append(s.step) or len(n) < 3); self.assertTrue(r.stopped); self.assertEqual(n, [0, 1, 2])
        with self.assertRaises(ZeroDivisionError): self.m.run(on_step=lambda s: 1 // 0)

    def test_sparse_input(self):
        x = self.x * (np.abs(self.x) > 1); c = np.argwhere(x); dense = self.m.run({'Xs': x}, train=False).outputs['P']
        np.testing.assert_allclose(self.m.run({'Xs': (c, x[tuple(c.T)], x.shape)}, train=False).outputs['P'], dense, atol=1e-6)

    def test_the_route_decision_is_reported(self):
        m = agree.compile('program r:\nin: static A [i,j];\npar: rand with seed 1 W [400,8];\nY[i,k] := Σ_j A[i,j] W[j,k]\nloss := Σ Y²\nout: AdamW(loss){lr=0.01}\n     Y\ntraining with 5 steps\n')
        a = np.zeros((300, 400), np.float32); a[np.arange(300), np.arange(300)] = 1; c = np.argwhere(a); r = m.run({'A': (c, a[tuple(c.T)], a.shape)}); self.assertIn('route.fwd', r.routes['Y']); self.assertGreater(r.ms_per_step, 0)
        m.reset(); np.testing.assert_allclose(m.run({'A': a}, engine='legacy').outputs['Y'], r.outputs['Y'], atol=1e-5)
        with self.assertRaises(ValueError): m.run(engine='fast')

    def test_any_tensor_as_output(self): self.m.outputs = ['Hidden', 'W']; r = self.m.run({'Xs': self.x}, train=False); self.assertEqual(sorted(r.outputs), ['Hidden', 'W'])

    def test_diagnostics(self):
        with self.assertRaises(agree.ProgramError) as e: agree.compile(SOURCE.replace('Xs W + B', 'Xs Q + B'))
        self.assertEqual(e.exception.diagnostics[0].line, 5); self.assertIn('Q', str(e.exception))
        with self.assertRaises(KeyError): self.m['Nope'] = np.zeros(3)
        with self.assertRaises(Exception): self.m.run({'Xs': np.zeros((4, 7))}, train=False)

    def test_both_notations(self):
        y = agree.from_yaml(self.m.to_yaml()); self.assertEqual(y.operations, self.m.operations); self.assertEqual(agree.compile(y.to_program()).inputs, self.m.inputs)
        np.testing.assert_array_equal(y.run({'Xs': self.x, 'Y': self.y}, steps=5).parameters['W'], agree.compile(SOURCE).run({'Xs': self.x, 'Y': self.y}, steps=5).parameters['W'])
        self.assertIn('digraph', self.m.graph()[0])


if __name__ == '__main__': unittest.main()
