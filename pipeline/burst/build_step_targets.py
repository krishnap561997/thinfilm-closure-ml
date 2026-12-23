#!/usr/bin/env python3
"""Lumped-residual targets from step bursts (docs/plans/step-burst-plan.md, task 3).

Each block of N consecutive solver-step profiles (pipeline/burst/step_budget.blocks) gives one training state, the
centre step c. With R_k = RHS_ROM (lavalle-cpp q-RHS on the ROM grid, as build_window_targets / data.lumped_target)
and QR_k = q on the ROM grid, and G_w the w = 0.5 h_N Gaussian:

  one   S = G_w [ ½(R_c + R_{c-1}) - (QR_c - QR_{c-1}) / dt_c ]          (= the 2D-record lumped target)
  e2e   S = G_w [ trapz(R) / span - (QR_last - QR_first) / span ]
  ls    S = G_w [ mean_k R_k - least-squares slope of QR_k(t_k) ]

Output, one directory per variant, in the data.load_burst layout with one profile per "burst" (nk = 1):
  $THINFILM_STORE/codes/ml-models/structured_closure/data/burst/step_<var>_w0p5_x50_st8/<case>.npz
  (S1 = the variant's target, Y = S1, wts = 1, tau = t_c, T0 = run start; inputs at the centre state).
Train with: train.py --target burst --burst_tag step_<var>_w0p5_x50_st8 --lam_win 0 --lam_one 1 --one_every 1

    python pipeline/burst/build_step_targets.py [--cases a,b] [--times 1000]
    python pipeline/burst/build_step_targets.py --qxx     # q_xx at the centre states of the built targets (train.py --nbr
                                                          # linqxx / qxx), to data/burst/step_qxx_x50_st8/<case>.npz
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
sys.path.insert(0, str(ROOT / "pipeline/burst"))
from check_momentum_budget import restrict, rom_rhs_q, with_ghosts  # noqa: E402
from extract_closure_terms import sg_derivatives  # noqa: E402
from step_budget import STEP, blocks  # noqa: E402
import data as D  # noqa: E402

SIGMAS = (0.5, 0.25)
VARS = ("one", "e2e", "ls")
trapezoid = getattr(np, "trapezoid", None) or np.trapz


def out_dir(var, w, x0, stride):
    return Path(D.BASE) / "data" / "burst" / (f"step_{var}_w{w:g}_x{x0:g}_st{stride}".replace(".", "p"))


def build_case(case, times, w, x0, stride, nmin):
    items = []
    for r in sorted(glob.glob(str(STEP / case / "run_t*"))):
        T0 = int(r.rsplit("run_t", 1)[1])
        if times and T0 not in times:
            continue
        items += [(T0, b) for b in blocks(Path(r)) if len(b) >= nmin]
    if not items:
        return None
    with h5py.File(items[0][1][0]) as f:
        x = f["x"][:]
        p = f["parameters"]
        P = {"Re": float(p["Re"][()].squeeze()), "Ca": float(p["Ca"][()].squeeze()),
             "angle": float(p["angle"][()].squeeze()), "Lambda": 3.0}
    We = P["Re"] * P["Ca"]
    dxd = float(x[1] - x[0]); L = float(x[-1] + 0.5 * dxd); N = int(round(L / 0.2)); dxR = L / N
    XR = (np.arange(N) + 0.5) * dxR
    ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
    nb, nx = len(items), len(ix)
    f32 = lambda *s: np.empty(s, np.float32)  # noqa: E731
    out = dict(x=x[ix].astype(np.float32), T0=np.array([i[0] for i in items], np.float32),
               tau=np.empty((nb, 1)), wts=np.ones((nb, 1), np.float32), dt=f32(nb, 1), h=f32(nb, 1, nx),
               q=f32(nb, 1, nx), nstep=np.array([len(i[1]) for i in items], np.int32))
    S = {v: f32(nb, 1, nx) for v in VARS}
    for s in SIGMAS:
        for k in ("h_x", "q_x", "h_xx"):
            out[f"{k}_s{s:g}".replace(".", "p")] = f32(nb, 1, nx)
    smooth = lambda v: np.interp(x[ix], XR, gaussian_filter1d(v, w / dxR, mode="nearest"))  # noqa: E731

    def rhs_rom(h, q):
        hR, qR = restrict(x, h, N, L), restrict(x, q, N, L)
        hxR = restrict(x, sg_derivatives(x, h, 1, min_poly=3)[0], N, L)
        return rom_rhs_q(with_ghosts(hR), with_ghosts(qR), with_ghosts(np.sqrt(hR / We) * hxR), dxR, P)["total"], qR

    for b, (T0, files) in enumerate(items):
        n = len(files); c = n // 2
        T = np.empty(n); R = np.empty((n, N)); QR = np.empty((n, N))
        for k, fn in enumerate(files):
            with h5py.File(fn) as f:
                T[k] = float(f["parameters"]["time"][()].squeeze())
                h, q = (f[v][:].astype(np.float64) for v in ("h", "q"))
            R[k], QR[k] = rhs_rom(h, q)
            if k == c:
                out["h"][b, 0], out["q"][b, 0] = h[ix], q[ix]
                for s in SIGMAS:
                    g = lambda v, m: gaussian_filter1d(v, s / dxd, order=m, mode="nearest")[ix] / dxd ** m  # noqa: E731
                    sfx = f"_s{s:g}".replace(".", "p")
                    out["h_x" + sfx][b, 0], out["q_x" + sfx][b, 0], out["h_xx" + sfx][b, 0] = g(h, 1), g(q, 1), g(h, 2)
        dtc = T[c] - T[c - 1]; span = T[-1] - T[0]; tc = T - T.mean()
        out["tau"][b, 0], out["dt"][b, 0] = T[c], dtc
        S["one"][b, 0] = smooth(0.5 * (R[c] + R[c - 1]) - (QR[c] - QR[c - 1]) / dtc)
        S["e2e"][b, 0] = smooth(trapezoid(R, T, axis=0) / span - (QR[-1] - QR[0]) / span)
        S["ls"][b, 0] = smooth(R.mean(0) - tc @ QR / (tc @ tc))
    out.update(Re=np.float32(P["Re"]), Ca=np.float32(P["Ca"]), beta=np.float32(P["angle"]))
    return out, S


def build_qxx(case, x0, stride, nmin, w):
    """q_xx = D_G(sigma) second derivative of q at the centre step of every block (no c0 correction, as h_xx in the
    targets; data.load_burst subtracts c0 q). Rows are checked against tau, h and q of the built e2e targets."""
    z = np.load(out_dir("e2e", w, x0, stride) / f"{case}.npz")
    files = [b[len(b) // 2] for r in sorted(glob.glob(str(STEP / case / "run_t*"))) for b in blocks(Path(r)) if len(b) >= nmin]
    assert len(files) == len(z["T0"]), f"{case}: {len(files)} blocks, targets have {len(z['T0'])}"
    out = {f"q_xx_s{s:g}".replace(".", "p"): np.empty(z["q"].shape, np.float32) for s in SIGMAS}
    for b, fn in enumerate(files):
        with h5py.File(fn) as f:
            x = f["x"][:]; t = float(f["parameters"]["time"][()].squeeze()); h, q = (f[v][:].astype(np.float64) for v in ("h", "q"))
        dxd = float(x[1] - x[0]); ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
        assert abs(t - z["tau"][b, 0]) < 1e-9 and np.array_equal(h[ix].astype(np.float32), z["h"][b, 0]) \
            and np.array_equal(q[ix].astype(np.float32), z["q"][b, 0]), f"{case} row {b}: not the state of the targets"
        for s in SIGMAS:
            g = lambda v: gaussian_filter1d(v, s / dxd, order=2, mode="nearest")[ix] / dxd ** 2  # noqa: E731
            assert np.allclose(g(h).astype(np.float32), z[f"h_xx_s{s:g}".replace(".", "p")][b, 0], rtol=1e-5, atol=1e-7)
            out[f"q_xx_s{s:g}".replace(".", "p")][b, 0] = g(q)
    od = Path(D.BASE) / "data" / "burst" / f"step_qxx_x{x0:g}_st{stride}"; od.mkdir(parents=True, exist_ok=True)
    np.savez(od / f"{case}.npz", tau=z["tau"], **out)
    print(f"{case}: q_xx at {len(files)} states, all rows match the targets", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--times", default=None)
    ap.add_argument("--w", type=float, default=D.LUMPED_W)
    ap.add_argument("--x0", type=float, default=50.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--nmin", type=int, default=11, help="blocks with fewer steps are skipped")
    ap.add_argument("--qxx", action="store_true", help="write q_xx at the states of the built targets, nothing else")
    a = ap.parse_args()
    cases = a.cases.split(",") if a.cases else sorted(p.name for p in STEP.iterdir()
                                                      if p.is_dir() and p.name not in ("lists", "logs", "build", "gate"))
    times = {int(t) for t in a.times.split(",")} if a.times else None
    for case in cases:
        t0 = time.time()
        if a.qxx:
            build_qxx(case, a.x0, a.stride, a.nmin, a.w); continue
        r = build_case(case, times, a.w, a.x0, a.stride, a.nmin)
        if r is None:
            print(f"{case}: no complete blocks", flush=True); continue
        o, S = r
        rms = {}
        for v in VARS:
            od = out_dir(v, a.w, a.x0, a.stride); od.mkdir(parents=True, exist_ok=True)
            np.savez(od / f"{case}.npz", **o, S1=S[v], Y=S[v][:, 0])
            rms[v] = float(np.sqrt(np.mean(S[v] ** 2)))
        d = lambda u, v: float(np.sqrt(np.mean((S[u] - S[v]) ** 2)) / rms[v])  # noqa: E731
        print(f"{case}: {len(o['T0'])} blocks ({time.time() - t0:.0f} s)  rms S one {rms['one']:.4f} e2e {rms['e2e']:.4f}"
              f" ls {rms['ls']:.4f}  rms(one-ls)/rms ls {d('one', 'ls'):.3f}  rms(e2e-ls)/rms ls {d('e2e', 'ls'):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
