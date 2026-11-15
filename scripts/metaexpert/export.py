"""Export of a trained dual-head model to the text file the C++ side reads (backends/dualhead.hpp, experts::DualHead).

File "dualhead 1":
  features <names...>            case features (the model's inputs, as in the table; C++ matches them by name with a merge join)
  xform log1p                    inputs: (sign(x)*log1p|x| - mu) / sd  (or `xform none`)
  mu .. / sd ..                  per feature
  head ym <v> ys <v> bmin <v> scale <ln2|1>     m = ym + ys*m_raw ; b = softplus(b_raw) + bmin ; log-MAD q = scale * b ; X = exp(m) ; sigma = 1.4826 X sinh(q)
  actions <A>  then A lines "action <family|bwd>"  (the expert key; output column = line order)
  kind multihead|embed
  layers <L>   then per layer "layer <in> <out> <relu|silu|tanh|linear>" + out rows of in weights + one line of out biases
               multihead: the last layer has 2A outputs (A raw medians, then A raw scales), evaluated for the requested actions only
               embed:     "firstbias <A> <out1>" + A rows: bias of layer 1 per action (= b1 + W_emb @ emb[a], folded), the last layer has 2 outputs (m_raw, b_raw); layer 1 sees x only
A generic torch MLP (any nn.Sequential of Linear + ReLU/SiLU/Tanh, with the final head layer(s)) can be written with write_layers().
"""
import numpy as np

__all__ = ['export_dualhead', 'write_layers']
LN2 = 0.6931471805599453


def _act_name(m):
    import torch.nn as nn
    return {nn.ReLU: 'relu', nn.SiLU: 'silu', nn.Tanh: 'tanh'}[type(m)]


def _fmt(v): return ' '.join(f'{float(x):.9g}' for x in v)


def write_layers(f, layers):
    """layers: list of (W [out,in], b [out], act)."""
    f.write(f'layers {len(layers)}\n')
    for W, b, act in layers:
        f.write(f'layer {W.shape[1]} {W.shape[0]} {act}\n')
        for row in W: f.write(_fmt(row) + '\n')
        f.write(_fmt(b) + '\n')


def export_dualhead(model, ds, path, scale=None):
    """model: a fitted TorchDualHead (arch 'embed' or 'multihead', default trunk). ds supplies feature / action names."""
    import torch, torch.nn as nn
    net = model.net; K = ds.n_actions; d = ds.Xg.shape[1]
    lin = lambda m: (m.weight.detach().double().numpy(), m.bias.detach().double().numpy())
    trunk = [m for m in net.trunk]; assert len(trunk) % 2 == 0, 'trunk must alternate Linear / activation'
    pairs = [(lin(trunk[i]), _act_name(trunk[i + 1])) for i in range(0, len(trunk), 2)]
    hm, hb = lin(net.hm), lin(net.hb); kind = 'multihead' if model.arch == 'multihead' else 'embed'
    with open(path, 'w') as f:
        f.write('dualhead 1\n'); f.write('features ' + ' '.join(ds.feature_names) + '\n'); f.write('xform ' + ('log1p' if model.x_log else 'none') + '\n')
        f.write('mu ' + _fmt(model.mu) + '\n'); f.write('sd ' + _fmt(model.sd) + '\n')
        f.write(f'head ym {model.ym:.9g} ys {model.ys:.9g} bmin 0.001 scale {LN2 if scale is None else scale:.9g}\n')
        f.write(f'actions {K}\n'); [f.write(f'action {n}\n') for n in ds.action_names]; f.write(f'kind {kind}\n')
        if kind == 'multihead':
            layers = [(W, b, a) for (W, b), a in pairs] + [(np.vstack([hm[0], hb[0]]), np.concatenate([hm[1], hb[1]]), 'linear')]
        else:
            (W1, b1), a1 = pairs[0]; Wx, We = W1[:, :d], W1[:, d:]; E = net.emb.weight.detach().double().numpy()[1:K + 1]
            fb = b1[None, :] + E @ We.T                                         # [K, out1]
            layers = [(Wx, np.zeros(Wx.shape[0]), a1)] + [(W, b, a) for (W, b), a in pairs[1:]] + [(np.vstack([hm[0], hb[0]]), np.concatenate([hm[1], hb[1]]), 'linear')]
        write_layers(f, layers)
        if kind == 'embed': f.write(f'firstbias {K} {fb.shape[1]}\n'); [f.write(_fmt(r) + '\n') for r in fb]
    return path
