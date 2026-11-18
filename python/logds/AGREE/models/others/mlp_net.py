"""mlp_net.py - the pooled periodic-embedding residual MLP as a MODEL (one expert embedding, time head + ok head); an ensemble of seeds gives the sd.
Fitting data and CLI: train_models/others/fit_mlp_stack.py."""
import numpy as np, torch, torch.nn as nn

def signed_log(x): return np.sign(x) * np.log1p(np.abs(x))

class Net(nn.Module):
    def __init__(s, nin, nk, f, h, sigma):
        super().__init__(); s.W = nn.Parameter(torch.randn(nin, f) * sigma); s.E = nn.Embedding(nk, 16); d = 2 * f + 16 + nin
        s.inp = nn.Linear(d, h); s.b1 = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)); s.b2 = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)); s.out = nn.Linear(h, 2)
    def forward(s, x, k):
        p = 6.2831853 * x @ s.W; z = torch.cat([torch.sin(p), torch.cos(p), s.E(k), x], 1)
        h = torch.nn.functional.silu(s.inp(z)); h = h + s.b1(h); h = h + s.b2(h); o = s.out(h); return o[:, 0], o[:, 1]

def fit_member(Xt, Kt, yt, okt, nkeys, seed, freq, hidden, sigma, epochs):
    torch.manual_seed(seed); net = Net(Xt.shape[1], nkeys, freq, hidden, sigma)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); n = len(Xt); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            j = perm[i:i + 256]; t, o = net(Xt[j], Kt[j]); msk = okt[j]
            loss = (((t - yt[j]) ** 2) * msk).sum() / msk.sum().clamp(min=1) + 0.5 * nn.functional.binary_cross_entropy_with_logits(o, okt[j])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()
