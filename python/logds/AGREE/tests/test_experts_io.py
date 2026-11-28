"""experts_io: the text and binary experts files are the same model; pack / unpack / the trainer's export round-trip; a model that breaks the node invariants is refused at write time."""
import os, tempfile
import numpy as np
import pytest
from logds.AGREE.models.expert_stack.trees.cart import cart_experts as C, experts_io as X

PAR = os.path.join(os.path.dirname(__file__), '..', 'parities')


def _toy(rng, nfeat=4, n=60):
    feats = C.feature_names([f'f{i}' for i in range(nfeat - len(C.EXTRA_FEATS) if nfeat > len(C.EXTRA_FEATS) else 2)])
    import pandas as pd
    rows = []
    for key, mode in (('star.dense|0', 'mixed'), ('spmm.join|1', 'mixed'), ('chain.pairwise|0', 'allok'), ('batched.mkl|0', 'oneok'), ('ndvec|0', 'noneok')):
        for j in range(n):
            x = rng.normal(size=len(feats)).astype(np.float32)
            ok = {'mixed': int(x[0] + rng.normal() * .3 > -.2), 'allok': 1, 'oneok': int(j == 0), 'noneok': 0}[mode]
            rows.append(dict(key=key, ok=ok, ms=float(np.exp(x[1] + 2) * 1e-2), **{f: float(v) for f, v in zip(feats, x)}))
    df = pd.DataFrame(rows)
    return C.fit_experts(df, df.sample(8, random_state=1).copy(), feats, trees=4, leaf=3, max_leaf_nodes=12, seed=3), feats


def test_text_and_binary_are_the_same_model(tmp_path):
    ex, feats = _toy(np.random.default_rng(2))
    t, b = str(tmp_path / 'e.txt'), str(tmp_path / 'e.bin')
    C.export_experts(t, ex, feats); C.export_experts(b, ex, feats)   # the trainer's two exports
    assert X.read_text(t) == X.read_binary(b)
    assert X.read_any(b) == X.read_any(t)


def test_pack_check_and_unpack_roundtrip(tmp_path):
    ex, feats = _toy(np.random.default_rng(4))
    t, b, t2 = str(tmp_path / 'e.txt'), str(tmp_path / 'e.bin'), str(tmp_path / 'e2.txt')
    C.write_experts(t, ex, feats)
    X.pack(t, b, check=True)
    X.write_text(t2, X.read_binary(b), X._names_of(t))
    assert X.read_text(t2) == X.read_text(t)   # (expert order differs: the binary is sorted by numeric key, as C++ sorts it)


def test_fixture_pair_agrees():
    assert X.read_text(os.path.join(PAR, 'experts_mini.txt')) == X.read_binary(os.path.join(PAR, 'experts_mini.bin'))


def test_leaf_marker_and_key():
    ex, feats = _toy(np.random.default_rng(1))
    m = X.Experts.from_training(ex, feats)
    for e in m.experts:
        for f in (e.time, e.ok):
            assert not np.any(f.feat < -1)                         # sklearn's -2 leaf marker is the file's -1
            leaf = f.feat < 0
            assert np.all(f.left[leaf] == -1) and np.all(f.right[leaf] == -1)
    assert X.expert_key('star.dense|0') == (X.id52('star.dense') << 1)
    assert X.expert_key('star.dense|1') == (X.id52('star.dense') << 1) | 1
    assert X.id52('') == 14695981039346656037 & X.MASK52       # FNV-1a offset basis, 52 bits


def test_invalid_model_is_refused(tmp_path):
    f = X.Forest(root=[0], feat=[0, -1, -1], thr=[0., 0., 0.], val=[0., 0., 0.], left=[0, -1, -1], right=[2, -1, -1])   # a node whose child is itself
    m = X.Experts(['a'], [X.Expert(2, 1, time=f)])
    with pytest.raises(ValueError): X.write_binary(str(tmp_path / 'bad.bin'), m)
    g = X.Forest(root=[0], feat=[5, -1, -1], thr=[0., 0., 0.], val=[0., 0., 0.], left=[1, -1, -1], right=[2, -1, -1])      # feature index outside the feature list
    with pytest.raises(ValueError): X.write_binary(str(tmp_path / 'bad.bin'), X.Experts(['a'], [X.Expert(2, 1, time=g)]))
