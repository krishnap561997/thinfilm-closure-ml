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

OS penalty (--lam_lin, default 0 = off, as the first probe): train.py's L2 term at the OS parameter points
(os_dispersion.json minus the held-out parameters), with the closure's linearisation generalised to every input.
About h = q = 1 with δh ∝ e^{i(kx − ωt)}, δq = (ω/k) δh, and g_j = ∂S/∂u_j at the flat state (autograd, the flat
reference included):
    k δS/δh = k g_h + ω g_q + Σ_σ G_σ(k) (i k² g_hx,σ + i ω k g_qx,σ − k³ g_hxx,σ) + Σ_a e^{ika} (k g_h,a + ω g_q,a)
with G_σ = exp(−k²σ²/2). For the base inputs this is losses.disp_F's a(ω − 3k) + G (i b k² + i c ω k − d k³)
(--selftest checks it). Long-wave coefficient: a = g_q + Σ g_q,a, b = Σ_σ g_hx,σ + Σ a g_h,a,
c = Σ_σ g_qx,σ + Σ a g_q,a in D = (3.6 − 3 cot β/Re − b − 3c)/(3/Re + a).

    python nbr_probe.py --variant both --seed 0        -> $BASE/runs_nbr/<variant>_seed<s>[_L<lam>]/metrics.json
    python nbr_probe.py --summary                       table over all finished runs
    python nbr_probe.py --selftest                      base linearisation against train.py / losses.py
    SLURM: ml/structured_closure/run_nbr_probe.sh (array 0-11%2: task = 3 × variant + seed; ARGS passed through)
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
from losses import dispersion_residual, stack_targets  # noqa: E402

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


def layout(variant):
    """Kinds of the input columns, in order: ('h'|'q'|'hx'|'qx'|'hxx', σ or offset) and the three parameters."""
    L = [("h", 0.0), ("q", 0.0), ("hx", 0.5), ("qx", 0.5), ("hxx", 0.5)]
    if variant in ("ms", "both"):
        L += [("hx", 1.0), ("qx", 1.0), ("hxx", 1.0)]
    if variant in ("off", "both"):
        for a in OFFSETS:
            L += [("h", a), ("q", a)]
    return L + [("Re", 0), ("Ca", 0), ("ang", 0)]


def flat_state(x, lay):
    """Flat reference of input rows x (n, nin): local h, h³ for every q, derivatives 0, parameters kept."""
    h = x[:, 0]
    cols = []
    for j, (kind, _) in enumerate(lay):
        cols.append(h if kind == "h" else h ** 3 if kind == "q" else x[:, j] if kind in ("Re", "Ca", "ang")
                    else torch.zeros_like(h))
    return torch.stack(cols, 1)


def linear_g(model, lay, P):
    """g_j = ∂S/∂u_j at h = q = 1 (derivatives 0) for parameter rows P (n, 3) = (Re, Ca, angle)."""
    n = P.shape[0]; nin = len(lay)
    x0 = torch.zeros(n, nin, dtype=P.dtype, device=P.device)
    for j, (kind, _) in enumerate(lay):
        if kind in ("h", "q"):
            x0[:, j] = 1.0
    x0[:, -3:] = P
    x0.requires_grad_(True)
    S = model.N(x0) - model.N(flat_state(x0, lay))
    return torch.autograd.grad(S.sum(), x0, create_graph=True)[0]


def disp_general(k, om, Re, We, cotb, g, lay):
    G = -0.6 + 3.0 * cotb / Re
    lav = 1j / We * k ** 4 + (2 * om / Re + 1j * G) * k ** 2 + (2j * om - 9 / Re) * k + (3 * om / Re - 1j * om ** 2)
    clo = 0
    for j, (kind, v) in enumerate(lay):
        gj = g[:, j:j + 1]
        if kind == "h":
            clo = clo + gj * k * (torch.exp(1j * k * v) if v else 1)
        elif kind == "q":
            clo = clo + gj * om * (torch.exp(1j * k * v) if v else 1)
        elif kind in ("hx", "qx", "hxx"):
            Gs = torch.exp(-(k * v) ** 2 / 2)
            clo = clo + gj * Gs * {"hx": 1j * k ** 2, "qx": 1j * om * k, "hxx": -k ** 3}[kind]
    return lav + clo


def long_wave(g, lay):
    a = sum(g[:, j] for j, (kd, v) in enumerate(lay) if kd == "q")
    b = sum(g[:, j] * (1 if kd == "hx" else v) for j, (kd, v) in enumerate(lay) if kd == "hx" or (kd == "h" and v))
    c = sum(g[:, j] * (1 if kd == "qx" else v) for j, (kd, v) in enumerate(lay) if kd == "qx" or (kd == "q" and v))
    return a, b, c


def lin_loss_general(model, lay, P, tgs):
    g = linear_g(model, lay, P).double()
    om, k = tgs["omega"], tgs["k"]; Re, We, cotb = tgs["Re"], tgs["We"], tgs["cotb"]
    eps = 1e-5 * k.abs()
    F0 = disp_general(k, om, Re, We, cotb, g, lay)
    dF = (disp_general(k + eps, om, Re, We, cotb, g, lay) - disp_general(k - eps, om, Re, We, cotb, g, lay)) / (2 * eps)
    dk = -F0 / dF
    r = torch.cat([dk.real / k.real, dk.imag / k.imag.abs().amax(-1, keepdim=True)], -1)
    a, b, c = long_wave(g, lay)
    D = (3.6 - 3 * cotb[:, 0] / Re[:, 0] - b - 3 * c) / (3 / Re[:, 0] + a)
    rD = (D - tgs["D_os"][:, 0]) / tgs["D_os"][:, 0]
    return (r ** 2).mean(-1).mean() + (rD ** 2).mean()


def os_points(hcases, dev):
    """OS parameter points of os_dispersion.json minus the held-out parameters (train.py --lin_cases os)."""
    js = json.load(open(os.path.join(D.BASE, "os_dispersion.json")))
    key = lambda Re, Ca, bdeg: (round(Re, 2), round(Ca, 5), round(bdeg, 1))  # noqa: E731
    hold = set()
    for c in hcases:
        r = js[c]; hold.add(key(r["Re"], r["Ca"], r["beta_deg"]))
    tg, P = [], []
    for c, r in sorted(js.items()):
        if "error" in r or key(r["Re"], r["Ca"], r["beta_deg"]) in hold:
            continue
        b = math.radians(r["beta_deg"])
        tg.append(dict(omega=torch.tensor(r["omega"], dtype=torch.float64, device=dev),
                       k=torch.tensor(np.array(r["k_re"]) + 1j * np.array(r["k_im"]), dtype=torch.complex128, device=dev),
                       Re=r["Re"], We=r["Re"] * r["Ca"], cotb=1 / math.tan(b), D_os=r["D_os"]))
        P.append([r["Re"], r["Ca"], b])
    return stack_targets(tg), torch.tensor(P, dtype=torch.float32, device=dev)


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


def run_name(variant, seed, lam_lin):
    return f"{variant}_seed{seed}" + (f"_L{lam_lin:g}" if lam_lin > 0 else "")


def selftest():
    """For the base inputs, lin_loss_general must equal train.py's lin_loss with FlatExactMLP's linearisation."""
    from model import FlatExactMLP
    torch.manual_seed(1)
    m = FlatExactMLP(16, 2).double()
    for prm in m.parameters():
        prm.data.normal_(0, 0.5)
    m.xm.normal_(0, 0.3); m.xs.uniform_(0.5, 2.0); m.ys.fill_(0.7)
    net = Net(8, 16, 2).double(); net.load_state_dict({k: v.clone() for k, v in m.state_dict().items()})
    dcases, hcases = D.split()
    tgs, P = os_points(hcases, "cpu"); P = P.double()
    p = torch.tensor(np.stack([D.pfeat(*r) for r in P.tolist()]), dtype=torch.float64)
    Re, Ca, ang = FlatExactMLP.raw(p)
    Pr = torch.stack([Re, Ca, ang], 1)                     # the exact parameters FlatExactMLP sees
    cotb = 1 / torch.tan(P[:, 2])
    L = {k: v.double()[:, None] for k, v in m.linear(p, P[:, 0], cotb).items()}
    r, rD = dispersion_residual(L, tgs, 0.5)
    ref = float((r ** 2).mean(-1).mean() + (rD ** 2).mean())
    new = float(lin_loss_general(net, layout("base"), Pr, tgs))
    print(f"selftest: train.py lin_loss {ref:.10e}, general {new:.10e}, rel diff {abs(new - ref) / ref:.1e}")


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
    lay = layout(a.variant)
    tgs, PL = os_points(hcases, dev) if a.lam_lin > 0 else (None, None)
    print(f"{a.variant} seed {a.seed}: {X.shape[1]} inputs, {N} train / {len(YH)} held-out points, "
          f"lam_lin {a.lam_lin:g}{f' at {len(PL)} OS points' if a.lam_lin > 0 else ''}, "
          f"data {time.time() - t0:.0f} s, {dev}", flush=True)
    te = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N, device=dev); acc = accL = 0.0
        for b in range(nb):
            sl = perm[b * a.batch:(b + 1) * a.batch]
            loss = (w[idx[sl]] * (model(X[sl], Xf[sl]) - Y[sl]) ** 2).sum() * N / (nc * len(sl))
            acc += loss.item()
            if a.lam_lin > 0:
                lL = lin_loss_general(model, lay, PL, tgs); loss = loss + a.lam_lin * lL; accL += lL.item()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if ep % 20 == 0 or ep == a.epochs:
            ev = nrmse(model, XH, XfH, YH, idxH, metaH)
            print(f"ep {ep:4d}  loss {acc / nb:.4f}  lin {accL / nb:.2e}  held-out NRMSE mean {np.mean(list(ev.values())):.4f}  "
                  f"{(time.time() - te) / ep:.2f} s/ep", flush=True)
    eh, et = nrmse(model, XH, XfH, YH, idxH, metaH), nrmse(model, X, Xf, Y, idx, meta)
    run = os.path.join(OUT, run_name(a.variant, a.seed, a.lam_lin)); os.makedirs(run, exist_ok=True)
    linf = float(lin_loss_general(model, lay, PL, tgs)) if a.lam_lin > 0 else float("nan")
    res = dict(variant=a.variant, seed=a.seed, lam_lin=a.lam_lin, lin_final=linf, n_inputs=int(X.shape[1]),
               heldout=eh, train=et,
               heldout_mean=float(np.mean(list(eh.values()))), train_mean=float(np.mean(list(et.values()))))
    json.dump(res, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(run, "model.pt"))
    print(f"held-out NRMSE mean {res['heldout_mean']:.4f}, train {res['train_mean']:.4f}", flush=True)


def summary():
    rs = {}
    for v in VARIANTS:
        for lam in (0.0, 10.0):
            for s in range(10):
                f = os.path.join(OUT, run_name(v, s, lam), "metrics.json")
                if os.path.exists(f):
                    rs.setdefault(v + (f" L{lam:g}" if lam else ""), []).append(json.load(open(f)))
    if not rs:
        print("no runs"); return
    cases = sorted(next(iter(rs.values()))[0]["heldout"])
    print(f"{'variant':10s} {'seeds':>5s} {'held-out mean':>18s} {'train mean':>18s} {'final OS loss':>14s}")
    for v, rr in rs.items():
        hm = np.array([r["heldout_mean"] for r in rr]); tm = np.array([r["train_mean"] for r in rr])
        lf = np.array([r.get("lin_final", np.nan) for r in rr])
        print(f"{v:10s} {len(rr):5d} {hm.mean():.4f} ± {hm.std():.4f}   {tm.mean():.4f} ± {tm.std():.4f}"
              f"   {np.nanmean(lf) if np.isfinite(lf).any() else float('nan'):10.2e}")
    print("per held-out case (seed mean):")
    print(" " * 26 + " ".join(f"{v:>10s}" for v in rs))
    for c in cases:
        print(f"  {c:<24}" + " ".join(f"{np.mean([r['heldout'][c] for r in rs[v]]):10.4f}" for v in rs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", type=int, help="SLURM array task: variant = task // 3, seed = task % 3")
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batch", type=int, default=1 << 15)
    ap.add_argument("--lr", type=float, default=1e-2); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--lam_lin", type=float, default=0.0, help="OS penalty weight (train.py: 10); 0 = off")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="variants the --task index runs over")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    if a.selftest:
        return selftest()
    if a.task is not None:
        vs = a.variants.split(",")
        a.variant, a.seed = vs[a.task // 3], a.task % 3
    train(a)


if __name__ == "__main__":
    main()
