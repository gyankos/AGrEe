#!/usr/bin/env python3
"""gen_sparam_suite.py EXP_DIR - the sparse-PARAMETER variant of the single-einsum-node suite (experiment 3 / 1d): in experiments/einsum.yaml the sparse operand X is an input (no gradient), so the
backward never asks for a pattern-restricted gradient. Here X is a trainable parameter with a fixed mask (the same tensors): its gradient lives on the stored cells (bench_yaml --sparse-params X --grad-pattern).
Writes EXP_DIR/einsum_sp.yaml, EXP_DIR/models/einsum_sp_<workload>.yaml (from einsum_<workload>.yaml) and EXP_DIR/tensors_sp/<case>/ (symlinks to the tensors + ref/ with out.npy and the DENSE gradient of every parameter,
including X: the C++ bench masks it to the pattern, the Python variants are compared on it)."""
import sys, os, re, yaml, numpy as np, torch
exp = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python', 'examples'))
from yaml_model import Model
cfg = yaml.safe_load(open(f'{exp}/einsum.yaml')); os.makedirs(f'{exp}/models', exist_ok=True)
for w in ('spmm', 'chain3', 'batched', 'star'):
    s = open(f'{exp}/models/einsum_{w}.yaml').read(); m = re.match(r"inputs:\n- name: X\n  shape: (\[.*\])\nparameters:\n", s); assert m
    open(f'{exp}/models/einsum_sp_{w}.yaml', 'w').write(s.replace(m.group(0), "inputs: []\nparameters:\n- name: X\n  shape: " + m.group(1) + "\n  requires_grad: true\n", 1))
for c in cfg['cases']:
    w = c['attrs']['workload']; c['model'] = f'models/einsum_sp_{w}.yaml'; src = os.path.join(exp, c['tensors']); dst = os.path.join(exp, 'tensors_sp', c['id'])
    os.makedirs(os.path.join(dst, 'ref'), exist_ok=True)
    for f in os.listdir(src):
        if f != 'ref' and not os.path.exists(os.path.join(dst, f)): os.symlink(os.path.join(src, f), os.path.join(dst, f))
    c['tensors'] = f'tensors_sp/{c["id"]}'; c['reference'] = f'tensors_sp/{c["id"]}/ref'
    if os.path.exists(os.path.join(dst, 'ref', 'out.npy')): continue
    m = Model(os.path.join(exp, c['model']), dst, dtype=torch.float32); o = m.forward(); o.backward(m.external_grad(o))
    np.save(os.path.join(dst, 'ref', 'out.npy'), o.detach().numpy())
    for n, p in m.params.items(): np.save(os.path.join(dst, 'ref', f'grad_{n}.npy'), p.grad.numpy())
    print('ref', c['id'], flush=True)
cfg['suite'] = 'einsum_sparam'; yaml.safe_dump(cfg, open(f'{exp}/einsum_sp.yaml', 'w'), sort_keys=False); print('wrote', f'{exp}/einsum_sp.yaml', len(cfg['cases']), 'cases')
