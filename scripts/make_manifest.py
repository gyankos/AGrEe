#!/usr/bin/env python3
"""make_manifest.py - the manifest2.csv-shaped table (case, family, eq, rank, n, numel, density, nnz, R, roles, delivery, d<i>.op<k>, d<i>.out, SND_<k>) computed FROM THE TENSOR FILES, for any experiment folder.
    make_manifest.py <dir> [--out FILE] [--yaml jit.yaml]
Modes (auto-detected):
  model   <dir> holds jit*.yaml + tensors/<case>/*.npy  (experiment 1, gen_experiments.py): operands = the model's inputs then parameters (file order of models/*.yaml), all stored dense, output = ref/<kind>/out.npy.
          family = suite, eq = the model file, n = width, R = depth, rank = highest operand rank, numel / nnz = SUMMED over the operands, density = nnz / numel; the attributes (sweep, depth, width, batch) are extra columns.
  cases   <dir> holds manifest2.csv + <case>.o<k>.{dims,keys,vals}.npy (sparse) / <case>.o<k>.npy (dense) (gen_workloads.py, exp3/make_exp3_cases.py): the manifest's numel / nnz / density (written as 0 by make_exp3_cases)
          are recomputed from the files (numel, nnz of the FIRST sparse operand, as the generator does) and the shape columns are rebuilt; the other columns are kept.
Extra columns in both modes: op_numel, op_nnz (';'-separated per operand), tot_numel, tot_nnz, so no size is lost."""
import argparse, csv, glob, os, sys
import numpy as np, yaml


def dims_cols(ods, od, nops, maxr, maxo, roles):
    c = {}
    for k in range(nops):
        for i in range(maxr): c[f'd{i}.op{k + 1}'] = ods[k][i] if k < len(ods) and i < len(ods[k]) else ''
    for i in range(maxo): c[f'd{i}.out'] = od[i] if i < len(od) else ''
    for k in range(nops): c[f'SND_{k + 1}'] = {'S': -1, 'D': 1}.get(roles[k], 0) if k < len(roles) else 0
    return c


def model_mode(root, ymls):
    rows = []; suite_rows = []
    for yml in ymls:
        cfg = yaml.safe_load(open(yml)); suite = cfg.get('suite', os.path.basename(yml))
        for c in cfg['cases']:
            tdir = os.path.join(root, c['tensors']); spec = yaml.safe_load(open(os.path.join(root, c['model'])))
            names = [x['name'] for x in spec.get('inputs', [])] + [x['name'] for x in spec.get('parameters', [])]
            arrs = [np.load(os.path.join(tdir, n + '.npy'), mmap_mode='r') for n in names if os.path.exists(os.path.join(tdir, n + '.npy'))]
            names = [n for n in names if os.path.exists(os.path.join(tdir, n + '.npy'))]
            outp = os.path.join(root, c['reference'], 'out.npy'); od = list(np.load(outp, mmap_mode='r').shape) if os.path.exists(outp) else []
            numel = [int(a.size) for a in arrs]; nnz = [int(np.count_nonzero(a)) for a in arrs]; at = c.get('attrs', {})
            r = dict(case=c['id'], family=suite, eq=os.path.basename(c['model']), rank=max(a.ndim for a in arrs), n=at.get('width', ''), numel=sum(numel), density=sum(nnz) / max(1, sum(numel)), nnz=sum(nnz),
                     R=at.get('depth', ''), roles='D' * len(arrs), delivery='dense', operands=';'.join(names), op_numel=';'.join(map(str, numel)), op_nnz=';'.join(map(str, nnz)), tot_numel=sum(numel), tot_nnz=sum(nnz))
            for k in ('sweep', 'depth', 'width', 'batch'):
                if k in at: r[k] = at[k]
            r['_ods'] = [list(a.shape) for a in arrs]; r['_od'] = od; rows.append(r)
    return rows


def cases_mode(root):
    old = list(csv.DictReader(open(os.path.join(root, 'manifest2.csv')))); out = []
    for r in old:
        cid, roles = r['case'], r['roles']; ods, numel, nnz = [], [], []
        for k, ro in enumerate(roles, 1):
            pre = os.path.join(root, f'{cid}.o{k}')
            if ro == 'S' and os.path.exists(pre + '.dims.npy'):
                d = [int(x) for x in np.load(pre + '.dims.npy')]; ods.append(d); numel.append(int(np.prod(d, dtype=object))); nnz.append(int(np.load(pre + '.keys.npy', mmap_mode='r').shape[0]))
            elif os.path.exists(pre + '.npy'):
                a = np.load(pre + '.npy', mmap_mode='r'); ods.append(list(a.shape)); numel.append(int(a.size)); nnz.append(int(np.count_nonzero(a)))
            else: ods.append([]); numel.append(0); nnz.append(0)
        s = roles.find('S'); i = s if s >= 0 else 0
        r = {k: v for k, v in r.items() if not (k == 'operand_dims' or k.startswith('SND_') or (k[:1] == 'd' and ('.op' in k or k.endswith('.out'))))}
        r.update(numel=numel[i], nnz=nnz[i], density=nnz[i] / max(1, numel[i]), op_numel=';'.join(map(str, numel)), op_nnz=';'.join(map(str, nnz)), tot_numel=sum(numel), tot_nnz=sum(nnz))
        lhs, rhs = r['eq'].split('->') if '->' in r['eq'] else (None, None); od = []
        if lhs:
            ext = {}
            for lab, d in zip(lhs.split(','), ods):
                for ch, e in zip(lab, d): ext[ch] = max(ext.get(ch, 0), e)
            od = [ext[ch] for ch in rhs if ch in ext]
        r['_ods'] = ods; r['_od'] = od; out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--out'); ap.add_argument('--yaml', action='append'); a = ap.parse_args()
    ymls = a.yaml or sorted(glob.glob(os.path.join(a.dir, 'jit*.yaml')))
    if ymls and os.path.isdir(os.path.join(a.dir, 'tensors')): rows, dst = model_mode(a.dir, ymls), os.path.join(a.dir, 'manifest_sizes.csv')
    elif os.path.exists(os.path.join(a.dir, 'manifest2.csv')): rows, dst = cases_mode(a.dir), os.path.join(a.dir, 'manifest2_sized.csv')
    else: sys.exit(f'{a.dir}: neither jit*.yaml + tensors/ nor manifest2.csv + operand files')
    nops = max(len(r['roles']) for r in rows); maxr = max([2] + [len(d) for r in rows for d in r['_ods']]); maxo = max([2] + [len(r['_od']) for r in rows])
    for r in rows: r.update(dims_cols(r.pop('_ods'), r.pop('_od'), nops, maxr, maxo, r['roles']))
    keys = list(dict.fromkeys(k for r in rows for k in r)); dst = a.out or dst
    with open(dst, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n', restval=''); w.writeheader(); w.writerows(rows)
    print(len(rows), 'cases ->', dst)


if __name__ == '__main__': main()
