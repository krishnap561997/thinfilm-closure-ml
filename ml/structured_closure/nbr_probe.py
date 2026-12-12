#!/usr/bin/env python3
"""Part B1 of docs/plans/comoving-target-neighbourhood-plan.md: do inputs from a wider neighbourhood in x help the
lumped flat-film-exact MLP a priori?

Same model and training as train.py --model mlp --target lumped (N: 8 → 64 → 64 → 1 tanh, S = N(u) − N(u_flat),
per-case weights 1/(rms S² n), Adam + OneCycle, lr 1e-2, 100 epochs, batch 2^15), with lam_lin = 0 (no OS
penalty) for every variant, and these inputs:

  base   h, q, h_x, q_x, h_xx (D_G σ 0.5), Re, Ca, angle                         (as the current model)
  ms     base + h_x, q_x, h_xx at σ 1.0                                          (cache group s1)
  off    base + h, q at x ± 1, ± 2, ± 3 h_N                                      (linear interpolation in x)
  both   ms + off

Flat state for the exact subtraction: h everywhere, h³ for every q, all derivatives 0. Every variant is trained and
scored on the same points (those with all offsets inside the domain). Score: held-out NRMSE per case
rms(S_θ − S)/rms(S) against the 2D-record lumped target, mean over the 7 held-out cases; also the training cases.

    python nbr_probe.py --variant both --seed 0        -> $BASE/runs_nbr/<variant>_seed<s>/metrics.json
    python nbr_probe.py --summary                       table over all finished runs
    SLURM: ml/structured_closure/run_nbr_probe.sh (array 0-11%2: task = 3 × variant + seed)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402

VARIANTS = ["base", "ms", "off", "both"]
OFFSETS = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
OUT = os.path.join(D.BASE, "runs_nbr")


def shift(F, s):
    """F(x + s) along the last axis, s in cells (fractional); NaN outside."""
    i0 = int(np.floor(s)); w = s - i0
    out = np.full(F.shape, np.nan, np.float32); n = F.shape[-1]
    lo, hi = max(0, -i0), min(n, n - i0 - 1)
    out[..., lo:hi] = (1 - w) * F[..., lo + i0:hi + i0] + w * F[..., lo + i0 + 1:hi + i0 + 1]
    return out


def case_arrays(case, variant):
    """Raw input columns (list of (nt, nx)), the flat-state columns, the target and the parameters of one case."""
    d = D.load_case(case, 0.5, target="lumped")
    h, q = d["h"], d["q"]
    cols = [h, q, d["h_x"], d["q_x"], d["h_xx"]]
    flat = [h, h ** 3, 0 * h, 0 * h, 0 * h]
    if variant in ("ms", "both"):
        d1 = D.load_case(case, 1.0, target="lumped")
        cols += [d1["h_x"], d1["q_x"], d1["h_xx"]]; flat += [0 * h] * 3
    dxs = float(np.median(np.diff(d["x"])))
    sh = {a: (shift(h, a / dxs), shift(q, a / dxs)) for a in OFFSETS}
    mask = np.all([np.isfinite(v[0]) for v in sh.values()], 0) & np.isfinite(d["S"])
    if variant in ("off", "both"):
        for a in OFFSETS:
            cols += list(sh[a]); flat += [h, h ** 3]
    Re, Ca, beta = float(d["Re"]), float(d["Ca"]), float(d["beta"])
    return cols, flat, d["S"], mask, (Re, Ca, beta)


def build(cases, variant, dev):
    X, Xf, Y, idx, meta = [], [], [], [], []
    for i, c in enumerate(cases):
        cols, flat, S, mask, (Re, Ca, beta) = case_arrays(c, variant)
        par = [np.full(mask.sum(), v, np.float32) for v in (Re, Ca, beta)]
        X.append(np.stack([v[mask] for v in cols] + par, 1)); Xf.append(np.stack([v[mask] for v in flat] + par, 1))
        Y.append(S[mask]); idx.append(np.full(mask.sum(), i))
        meta.append(dict(case=c, n=int(mask.sum()), rmsS=float(np.sqrt(np.mean(S[mask] ** 2)))))
    t = lambda a, dt=torch.float32: torch.tensor(np.concatenate(a), dtype=dt, device=dev)  # noqa: E731
    return t(X), t(Xf), t(Y), t(idx, torch.int64), meta


class Net(nn.Module):
    def __init__(self, nin, width=64, depth=2):
        super().__init__()
        self.register_buffer("xm", torch.zeros(nin)); self.register_buffer("xs", torch.ones(nin))
        self.register_buffer("ys", torch.ones(()))
        layers, n = [], nin
        for _ in range(depth):
            layers += [nn.Linear(n, width), nn.Tanh()]; n = width
        self.body = nn.Sequential(*layers); self.out = nn.Linear(n, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def N(self, x):
        return self.out(self.body((x - self.xm) / self.xs))[:, 0] * self.ys

    def forward(self, x, xf):
        return self.N(x) - self.N(xf)


def nrmse(model, X, Xf, Y, idx, meta, chunk=1 << 18):
    se = torch.zeros(len(meta), dtype=torch.float64, device=X.device)
    with torch.no_grad():
        for s in range(0, len(Y), chunk):
            sl = slice(s, s + chunk)
            se.index_add_(0, idx[sl], ((model(X[sl], Xf[sl]) - Y[sl]) ** 2).double())
    return {m["case"]: float(torch.sqrt(se[j] / m["n"])) / m["rmsS"] for j, m in enumerate(meta)}


def train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dcases, hcases = D.split()
    t0 = time.time()
    X, Xf, Y, idx, meta = build(dcases, a.variant, dev)
    XH, XfH, YH, idxH, metaH = build(hcases, a.variant, dev)
    model = Net(X.shape[1]).to(dev)
    model.xm.copy_(X.mean(0)); model.xs.copy_(X.std(0).clamp_min(1e-6)); model.ys.fill_(float(torch.sqrt((Y ** 2).mean())))
    w = torch.tensor([m["rmsS"] ** -2 / m["n"] for m in meta], device=dev)
    N, nc = len(Y), len(meta); nb = math.ceil(N / a.batch)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * nb, pct_start=0.05)
    print(f"{a.variant} seed {a.seed}: {X.shape[1]} inputs, {N} train / {len(YH)} held-out points, "
          f"data {time.time() - t0:.0f} s, {dev}", flush=True)
    te = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N, device=dev); acc = 0.0
        for b in range(nb):
            sl = perm[b * a.batch:(b + 1) * a.batch]
            loss = (w[idx[sl]] * (model(X[sl], Xf[sl]) - Y[sl]) ** 2).sum() * N / (nc * len(sl))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); acc += loss.item()
        if ep % 20 == 0 or ep == a.epochs:
            ev = nrmse(model, XH, XfH, YH, idxH, metaH)
            print(f"ep {ep:4d}  loss {acc / nb:.4f}  held-out NRMSE mean {np.mean(list(ev.values())):.4f}  "
                  f"{(time.time() - te) / ep:.2f} s/ep", flush=True)
    eh, et = nrmse(model, XH, XfH, YH, idxH, metaH), nrmse(model, X, Xf, Y, idx, meta)
    run = os.path.join(OUT, f"{a.variant}_seed{a.seed}"); os.makedirs(run, exist_ok=True)
    res = dict(variant=a.variant, seed=a.seed, n_inputs=int(X.shape[1]), heldout=eh, train=et,
               heldout_mean=float(np.mean(list(eh.values()))), train_mean=float(np.mean(list(et.values()))))
    json.dump(res, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(run, "model.pt"))
    print(f"held-out NRMSE mean {res['heldout_mean']:.4f}, train {res['train_mean']:.4f}", flush=True)


def summary():
    rs = {}
    for v in VARIANTS:
        for s in range(10):
            f = os.path.join(OUT, f"{v}_seed{s}", "metrics.json")
            if os.path.exists(f):
                rs.setdefault(v, []).append(json.load(open(f)))
    if not rs:
        print("no runs"); return
    cases = sorted(next(iter(rs.values()))[0]["heldout"])
    print(f"{'variant':8s} {'seeds':>5s} {'held-out mean':>18s} {'train mean':>18s}")
    for v, rr in rs.items():
        hm = np.array([r["heldout_mean"] for r in rr]); tm = np.array([r["train_mean"] for r in rr])
        print(f"{v:8s} {len(rr):5d} {hm.mean():.4f} ± {hm.std():.4f}   {tm.mean():.4f} ± {tm.std():.4f}")
    print("per held-out case (seed mean):")
    print(" " * 26 + " ".join(f"{v:>8s}" for v in rs))
    for c in cases:
        print(f"  {c:<24}" + " ".join(f"{np.mean([r['heldout'][c] for r in rs[v]]):8.4f}" for v in rs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", type=int, help="SLURM array task: variant = task // 3, seed = task % 3")
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batch", type=int, default=1 << 15)
    ap.add_argument("--lr", type=float, default=1e-2); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    if a.task is not None:
        a.variant, a.seed = VARIANTS[a.task // 3], a.task % 3
    train(a)


if __name__ == "__main__":
    main()
