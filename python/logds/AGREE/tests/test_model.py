"""The model API: load, hyperparameters, fit, weights, call. pytest, or python test_model.py (needs the built _core)."""
import json, os, pathlib, signal, subprocess, sys, tempfile, time, unittest, urllib.request
import numpy as np
from logds import AGREE as agree

LINEAR = '''program linear:
in: static X [N,h] static target [N,1];
par: rand with seed 1 W [h,1]
     zero B [1,1];
y := X W + B
loss := Σ (y - target)²
out: AdamW(loss){lr=0.05}
     y
training with 200 steps
'''


class ModelApi(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.path = self.dir / 'linear.agree'; self.path.write_text(LINEAR, encoding='utf-8')
        g = np.random.default_rng(0)
        self.x = g.standard_normal((32, 4)).astype(np.float32); self.x[g.random((32, 4)) < 0.5] = 0
        self.t = self.x @ np.array([[2.], [-1.], [.5], [0.]], np.float32) + 1

    def test_the_five_steps(self):
        m = agree.load(self.path, checkpoint_folder=self.dir / 'run', lr=0.1)
        self.assertAlmostEqual(m.hyperparameters['AdamW']['lr'], 0.1)
        self.assertEqual(m.hyperparameters['training']['steps'], 200)
        self.assertEqual(m.parameters['W'], ['h', 1])
        m.hyperparameters['training']['steps'] = 300
        trained = m.fit(X=self.x, target=self.t)
        self.assertEqual(trained.step, 300)
        self.assertEqual(trained.weights['W'].shape, (4, 1))                     # h came from X
        y = trained(X=self.x)['y']
        self.assertLess(float(np.abs(y.numpy() - self.t).max()), 0.2)
        self.assertEqual(np.asarray(y).shape, (32, 1))
        trained.save_weights(self.dir / 'w.yaml')
        again = m.load_weights(self.dir / 'w.yaml')
        np.testing.assert_array_equal(again(X=self.x)['y'].numpy(), y.numpy())
        with self.assertRaises(KeyError): trained.weights['nope']
        with self.assertRaises(KeyError): trained(X=self.x)['nope']

    def test_checkpoint_continues(self):
        m = agree.load(self.path, checkpoint_folder=self.dir / 'run', steps=50)
        self.assertEqual(m.fit(X=self.x, target=self.t).step, 50)
        m.hyperparameters['training']['steps'] = 80
        resumed = agree.load(self.path, checkpoint_folder=self.dir / 'run', steps=80).fit(X=self.x, target=self.t)
        self.assertEqual(resumed.step, 80)
        straight = agree.load(self.path, steps=80).fit(X=self.x, target=self.t)
        np.testing.assert_array_equal(resumed.weights['W'].numpy(), straight.weights['W'].numpy())     # bit for bit
        self.assertEqual(m.fit(X=self.x, target=self.t).step, 80)                                      # nothing left to do

    def test_sparse_tensors_stay_sparse(self):
        s = agree.sparse(np.argwhere(self.x), self.x[self.x != 0], self.x.shape)
        self.assertTrue(s.is_sparse)
        np.testing.assert_array_equal(s.numpy(), self.x)
        coords, values = s.coo()
        self.assertEqual(coords.shape, (len(values), 2))
        m = agree.load(self.path, steps=100)
        a, b = m.fit(X=s, target=self.t), m.fit(X=self.x, target=self.t)
        np.testing.assert_allclose(a.weights['W'].numpy(), b.weights['W'].numpy(), rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(a(X=s)['y'].numpy(), a(X=self.x)['y'].numpy(), rtol=1e-4, atol=1e-5)
        np.save(self.dir / 'X.npy', self.x)
        np.testing.assert_array_equal(a(X=str(self.dir / 'X.npy'))['y'].numpy(), a(X=self.x)['y'].numpy())

    def test_sparse_target_and_parameter(self):
        sparse = lambda a: agree.sparse(np.argwhere(a), a[a != 0], a.shape)
        w0 = np.array([[.1], [.2], [-.1], [0.]], np.float32); t = np.where(np.arange(32)[:, None] % 2, 0, self.t).astype(np.float32)
        m = agree.load(self.path, steps=40)
        a = m.fit(X=self.x, target=sparse(t), W=sparse(w0))
        self.assertTrue(a.weights['W'].is_sparse)
        coords, values = a.weights['W'].coo()
        np.testing.assert_array_equal(coords, [[0, 0], [1, 0], [2, 0]])               # the stored cells are the parameter
        b = m.fit(X=self.x, target=t, W=sparse(w0))
        np.testing.assert_allclose(a.weights['W'].numpy(), b.weights['W'].numpy(), rtol=1e-3, atol=1e-4)
        a.save_weights(self.dir / 'w.yaml')
        self.assertTrue(m.load_weights(self.dir / 'w.yaml').weights['W'].is_sparse)

    def test_engine_and_jit_at_load(self):
        for engine in ('auto', 'legacy'):
            for jit in (True, False):
                m = agree.load(self.path, engine=engine, jit=jit, steps=10)
                self.assertEqual((m.hyperparameters['training']['engine'], m.hyperparameters['training']['jit']), (engine, jit))
                self.assertEqual(m.fit(X=self.x, target=self.t).step, 10)
        with self.assertRaises(ValueError): agree.load(self.path, engine='fastest')

    def test_what_is_refused(self):
        m = agree.load(self.path, steps=5)
        with self.assertRaisesRegex(ValueError, 'hyperparameter'): agree.load(self.path, momentun=1)
        m.hyperparameters['AdamW']['lrr'] = 1.0
        with self.assertRaisesRegex(ValueError, 'no hyperparameter AdamW.lrr'): m.fit(X=self.x, target=self.t)
        del m.hyperparameters['AdamW']['lrr']
        with self.assertRaisesRegex(Exception, "'N'"): m.fit(X=self.x, target=self.t[:-1])
        with self.assertRaisesRegex(ValueError, 'not a tensor of the model'): m.fit(Z=self.x)
        trained = m.fit(X=self.x, target=self.t)
        with self.assertRaises(Exception): trained(X=self.x[:, :3])
        trained.save_weights(self.dir / 'w.yaml')
        other = self.dir / 'other.agree'; other.write_text(LINEAR.replace('zero B [1,1];', 'zero B [1,1]\n     zero C [1,1];').replace('X W + B', 'X W + B + C'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, "no weights for the parameter 'C'"): agree.load(other).load_weights(self.dir / 'w.yaml')
        with self.assertRaisesRegex(ValueError, 'the model declares'): agree.load(self.path, h=7).load_weights(self.dir / 'w.yaml')

    def test_a_size_no_tensor_has(self):
        src = 'program two:\nin: static X [N,d] static target [N,1];\npar: rand with seed 1 A [d,k]\n     rand with seed 2 C [k,1];\ny := (X A) C\nloss := Σ (y - target)²\nout: AdamW(loss)\n     y\ntraining with 3 steps\n'
        with self.assertRaisesRegex(ValueError, "'k'"): agree.compile(src).fit(X=self.x, target=self.t)
        self.assertEqual(agree.compile(src, k=3).fit(X=self.x, target=self.t).weights['A'].shape, (4, 3))
        self.assertEqual(agree.compile(src).fit(X=self.x, target=self.t, k=2).weights['C'].shape, (2, 1))

    def test_yaml_with_a_named_parameter_size(self):
        p = self.dir / 'm.yaml'
        p.write_text('name: sym\ninputs:\n  - {name: X, shape: [N, h]}\nparameters:\n  - {name: W, shape: [h, 1], init: {type: randn, seed: 1}}\n'
                     'operations:\n  - {type: EinsteinSum, name: y, inputs: [X, W], params: {equation: "ij,jk->ik"}}\noutputs: [y]\n', encoding='utf-8')
        m = agree.load(p)
        self.assertEqual(m.fit(X=self.x).weights['W'].shape, (4, 1))

    def test_on_step_ends_the_fit(self):
        m = agree.load(self.path); seen = []
        m.on_step = lambda s: seen.append(s.step) or s.step < 4
        self.assertEqual(m.fit(X=self.x, target=self.t).step, 5)
        self.assertEqual(seen, [0, 1, 2, 3, 4])

    @unittest.skipUnless(os.environ.get('AGREE_SERVICE'), 'AGREE_SERVICE=path of agree_service')
    def test_ide_on_browser(self):
        m = agree.load(self.path, steps=40)
        with self.assertRaisesRegex(ValueError, 'browsers refuse'): agree.ide_on_browser(m, port=6666)
        ide = agree.ide_on_browser(m, port=8791, open=False, service=os.environ['AGREE_SERVICE'])
        try:
            m.fit(X=self.x, target=self.t)
            with urllib.request.urlopen(ide.url + '/api/follow', timeout=10) as r:
                events = []
                while not events or events[-1]['event'] != 'done': events.append(json.loads(r.readline()))
            self.assertEqual(events[0]['event'], 'begin'); self.assertIn('h: 4', events[0]['yaml'])
            self.assertEqual(events[-2]['step'], 39)
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(ide.url + '/api/run', data=b'{}'), timeout=10)
        finally:
            ide.stop()


if __name__ == '__main__':
    unittest.main()


def test_cells_by_values_and_sums_written_as_mathematics():
    m = agree.compile('program p:\nin: static h int static B [k,l];\nA := \\begin{bmatrix}\n1 & 2 & 3 \\\\\n4 & 5 & 6\n\\end{bmatrix};\n'
                      'v := [h,0];\nw := [A[v], A[v+1]];\nY := Σ_k A[i,k] Σ_l B[k,l] B[j,l]\nout: w\n     Y\n     A\n')
    B = np.arange(12, dtype=np.float32).reshape(3, 4) / 10
    h = np.float32(0)
    r = m.fit(h=h, B=B)(h=h, B=B)
    a = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    assert r['w'].numpy().tolist() == [1, 5]
    assert r['A'].numpy().tolist() == a.tolist()
    np.testing.assert_allclose(r['Y'].numpy(), a @ B @ B.T, rtol=1e-6)


def test_sizes_that_are_not_given_come_from_the_tensors():
    source = "program s:\nin: static X [b,m];\npar: zero W [m,h]\n     zero P [k,h];\ns := X W\ny[b,k] := Σ_h s[b,h] P[k,h]\nout: y\n"
    m = agree.compile(source, steps=0)                                     # no h, no k: nothing to complain about yet
    assert m.parameters == {'W': ['m', 'h'], 'P': ['k', 'h']}
    rng = np.random.default_rng(0)
    for h, k in ((3, 5), (7, 2)):
        X, W, P = (rng.standard_normal(s).astype(np.float32) for s in ((4, 6), (6, h), (k, h)))
        y = m.fit(X=X, W=W, P=P)(X=X)['y'].numpy()
        np.testing.assert_allclose(y, (X @ W) @ P.T, rtol=1e-5)
