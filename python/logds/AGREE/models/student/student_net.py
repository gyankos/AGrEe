"""student_net.py - the student as a MODEL: a tiny MLP x -> one utility per route (all candidates in one pass), trained with a ListNet loss against the measured times.

Inputs: the case features F2 + dense_out, signed-log scaled and standardised (mu, sd). Output: R utilities, R = the routes seen in training.
Text format C++ loads (experts::Student::load, "student 1"): features, mu, sd, tau, routes, then per layer "layer in out", the weight rows and the bias.
Fitting data and CLI: train_models/student/fit_student_stack.py.
"""
import numpy as np, torch, torch.nn as nn

def case_features(F2): return list(F2) + ['dense_out']
def sample_table(d, casef): return d.groupby('sample')[casef].first().astype(np.float64)
def signed_log(x): return np.sign(x) * np.log1p(np.abs(x))
def fit_scaler(x_df):
    xv = signed_log(x_df.values); return xv.mean(0), xv.std(0) + 1e-6
def to_tensor(x_df, mu, sd): return torch.tensor((signed_log(x_df.values.astype(np.float64)) - mu) / sd, dtype=torch.float32)
def candidate_index(train): c = sorted(train.cand.unique()); return c, {x: i for i, x in enumerate(c)}

def label_matrix(d, idx, cid):
    """log measured time of every (sample, route) that ran ok; NaN elsewhere"""
    T = np.full((len(idx), len(cid)), np.nan); pos = {s: i for i, s in enumerate(idx)}
    for s, c, ms, ok in zip(d['sample'], d.cand, d.ms, d.ok):
        if c in cid and ok == 1: T[pos[s], cid[c]] = np.log(max(ms, 1e-6))
    return T

def build_net(nin, hidden, nroutes):
    return nn.Sequential(nn.Linear(nin, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, nroutes))

def fit_listnet(Xt, Tt, Mt, hidden, tau, epochs):
    """ListNet: softmax(-t / tau) over the measured routes of the sample as the target distribution"""
    net = build_net(Xt.shape[1], hidden, Tt.shape[1]); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    tgt = torch.softmax(torch.where(Mt, -Tt / tau, torch.tensor(-1e9)), 1)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            j = perm[i:i + 128]; lp = torch.log_softmax(net(Xt[j]).masked_fill(~Mt[j], -1e9), 1)
            loss = -(tgt[j] * lp).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net

def macs(nin, hidden, nroutes): return nin * hidden + hidden * hidden + hidden * nroutes

def write_student(path, net, casef, mu, sd, tau, cands):
    P = [p.detach().numpy() for p in net.parameters()]
    with open(path, 'w') as f:
        f.write('student 1\nfeatures ' + ' '.join(casef) + '\n'); f.write('mu ' + ' '.join('%.9g' % v for v in mu) + '\n'); f.write('sd ' + ' '.join('%.9g' % v for v in sd) + '\n')
        f.write(f'tau {tau:.9g}\nroutes {len(cands)}\n'); [f.write(c + '\n') for c in cands]
        for k in range(0, 6, 2):
            W, bb = P[k], P[k + 1]; f.write(f'layer {W.shape[1]} {W.shape[0]}\n')
            for row in W: f.write(' '.join('%.9g' % v for v in row) + '\n')
            f.write(' '.join('%.9g' % v for v in bb) + '\n')
