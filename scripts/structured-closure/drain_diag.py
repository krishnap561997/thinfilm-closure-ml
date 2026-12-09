"""Safeguarded closure vs Lavalle q-RHS terms during the drain-out of a _sg broadband run.

Rebuilds the safeguarded S exactly as FlatMLPClosure applies it (clamped inputs, thin-film taper) and prints,
per snapshot, domain means of the q-RHS parts (flux, src, visc, cap, -S_sg), clamp activity in wet cells, and
the same terms over wet backflowing cells (h > taper_h hi, q < 0). Run from the repo root:
    python scripts/structured-closure/drain_diag.py <run_dir> t0 t1 dt
"""
import sys, os, math
sys.path.insert(0, "scripts/structured-closure"); sys.path.insert(0, "ml/structured_closure"); sys.path.insert(0, "pipeline/extract_closures")
import numpy as np, h5py
from crash_diag import gd0, kv
from mlp_np import MLP
from check_momentum_budget import rom_rhs_q, with_ghosts
run = sys.argv[1]; t0, t1, dtp = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
cl, inp = kv(os.path.join(run, "closure.txt")), kv(os.path.join(run, "input.txt"))
net = MLP(cl["flat_mlp"]); sig = float(cl["sigma"])
rng = lambda k: [float(v) for v in cl[k].split()]
ch, cdq, chx, cqx, chxx, tp = (rng(k) for k in ("clip_h", "clip_dq", "clip_h_x", "clip_q_x", "clip_h_xx", "taper_h"))
P = dict(Re=float(inp["Re_input"]), Ca=float(inp["Ca_input"]), angle=math.radians(float(inp["theta_deg"])), Lambda=3.0)
par = dict(Re=P["Re"], Ca=P["Ca"], angle=P["angle"]); We = P["Re"] * P["Ca"]
f = h5py.File(os.path.join(run, "thinfilm_training_data.h5"))
T = f["time"][:].ravel(); x = f["x"][:].ravel(); dx = x[1] - x[0]; m = (x > 20) & (x < 760)
print(f"{'t':>6} {'<h>':>5} {'<q>':>6} {'dry%':>5} {'q<0%':>5} | domain mean of q-RHS terms: {'flux':>7} {'src':>7} {'visc':>7} {'cap':>7} {'-S_sg':>7} | "
      f"wet cells: dq>hi% {'h>hi%':>5} | q<0 & wet: {'src':>7} {'-S_sg':>7} {'cap':>7} {'flux':>7}")
for j in np.where((T >= t0) & (T <= t1))[0][::max(1, int(round(dtp / np.median(np.diff(T)))))]:
    h = f["h"][j].astype(float); q = f["q"][j].astype(float)
    hx, qx, hxx = (gd0(h[None], sig, dx, 1)[0], gd0(q[None], sig, dx, 1)[0], gd0(h[None], sig, dx, 2)[0])
    c = lambda v, r: np.clip(v, r[0], r[1])
    hc = c(h, ch); qc = hc ** 3 + c(q - h ** 3, cdq)
    s = np.clip((h - tp[0]) / (tp[1] - tp[0]), 0, 1); w = s * s * (3 - 2 * s)
    Ssg = w * (net(h=hc, q=qc, h_x=c(hx, chx), q_x=c(qx, cqx), h_xx=c(hxx, chxx), **par)
               - net(h=hc, q=hc ** 3, h_x=0 * hc, q_x=0 * hc, h_xx=0 * hc, **par))
    R = rom_rhs_q(with_ghosts(h), with_ghosts(q), with_ghosts(np.sqrt(h / We) * np.gradient(h, dx)), dx, P)
    wet = m & (h > tp[1]); neg = wet & (q < 0)
    mn = lambda v, k: v[k].mean() if k.any() else np.nan
    print(f"{T[j]:6.0f} {h[m].mean():5.2f} {q[m].mean():6.2f} {100*(h[m] < ch[0]).mean():5.1f} {100*(q[m] < 0).mean():5.1f} | "
          + " ".join(f"{mn(v, m):7.3f}" for v in (R["flux"], R["src"], R["visc"], R["cap"], -Ssg))
          + f" | {100*mn(q - h**3 > cdq[1], wet):9.1f} {100*mn(h > ch[1], wet):5.1f} | "
          + " ".join(f"{mn(v, neg):7.3f}" for v in (R["src"], -Ssg, R["cap"], R["flux"])))
