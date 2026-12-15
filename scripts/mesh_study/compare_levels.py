"""Three-level mesh study (MAXLEVEL 13/14/15) on the oracle case (Re120 Ca0.01 beta45, 10 Hz, LX 800), t = 650-750.

All three levels restart from their own t = 650 dump with filmflow_restart_mono.c, CFL 0.05, DT 0.003, column profiles
every 0.01 (mesh_restart_t650/{L13/run_t650,L14,L15}/profiles). Uses one profile per --dt time units.
Per level:
  crests of h (Gaussian smoothing --sigma in h_N, independent of the grid; prominence 0.5; parabolic sub-cell position),
  celerity from matched crests between consecutive sampled times (forward displacement < 0.5 wavelength), in x bins;
  wavelength (crest spacing), crest height, trough depth, mean h, rms h';
  crest-aligned fields h, q, M = int u^2 dy, tau = du/dy|_0 and the Lavalle deviations dM = M - 6/5 q^2/h,
  dT = tau - 3 q/h^2 (prefactors omitted: only level-to-level ratios are used), median over waves, xi = x - x_crest;
  matched crest offsets between levels at the same t, against x.
Also checks for a jump at the restart (t = 650 vs 650.01-651), and the inlet flux q(x 2-10): the imposed semi-parabolic
inlet does not carry q = 1 exactly on the grid (11 Dec: 0.973 / 0.981 / 0.999 at levels 13/14/15), so the celerity is
also given divided by q_in^(2/3), the velocity scale of the film actually carried.
Usage: python compare_levels.py [--dt 1.0] [--sigma 0.3] [--out DIR]
"""
import argparse, glob, os
import numpy as np, h5py
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
M = f"{STORE}/codes/basilisk/physics-tests/bc-blowup-fix/length-check/mesh_restart_t650"
LEVELS = {"L13": f"{M}/L13/run_t650/profiles", "L14": f"{M}/L14/profiles", "L15": f"{M}/L15/profiles"}
LX = 800.0; XMAX = 700.0; XI = np.linspace(-40, 40, 801)


def files(d, dt):
    fs = sorted(glob.glob(f"{d}/profile_*.h5")); out = {}
    for f in fs:
        t = float(os.path.basename(f)[8:-3])
        k = round(t / dt)
        if abs(t - k * dt) < 1e-3 and k not in out: out[k] = f
    return [out[k] for k in sorted(out)]


def read(f):
    with h5py.File(f, "r") as s:
        r = {k: s[k][...] for k in ("h", "q", "int_u2_dy", "dudy_wall")}; r["t"] = float(s["parameters/time"][0])
    n = len(r["h"]); r["x"] = (np.arange(n) + 0.5) * LX / n
    return r


def crests(x, h, sigma):
    dx = x[1] - x[0]; hs = gaussian_filter1d(h, sigma / dx)
    pk, _ = find_peaks(hs, prominence=0.5, distance=int(20 / dx))
    pk = pk[(pk > 0) & (pk < len(x) - 1) & (x[pk] < XMAX)]
    a, b, c = hs[pk - 1], hs[pk], hs[pk + 1]; off = 0.5 * (a - c) / (a - 2 * b + c)
    return x[pk] + off * dx, pk


def level_stats(name, d, dt, sigma):
    S = [read(f) for f in files(d, dt)]
    qin = np.mean([r["q"][(r["x"] > 2) & (r["x"] < 10)].mean() for r in S])
    cel, celx, lam, hmax, hmin, mean, rms, shapes, cr = [], [], [], [], [], [], [], {k: [] for k in ("h", "q", "M", "tau", "dM", "dT")}, []
    for k, r in enumerate(S):
        x, h, q = r["x"], r["h"], r["q"]; xc, pk = crests(x, h, sigma); cr.append((r["t"], xc))
        w = x < XMAX; mean.append(h[w].mean()); rms.append(h[w].std()); hmax += list(h[pk])
        lam += list(np.diff(xc))
        for i in range(len(xc) - 1):
            seg = (x > xc[i]) & (x < xc[i + 1]); hmin.append(h[seg].min())
        F = {"h": h, "q": q, "M": r["int_u2_dy"], "tau": r["dudy_wall"],
             "dM": r["int_u2_dy"] - 1.2 * q**2 / h, "dT": r["dudy_wall"] - 3 * q / h**2}
        for c in xc:
            if c - 40 < 0 or c + 40 > LX: continue
            for key, v in F.items(): shapes[key].append(np.interp(c + XI, x, v))
        if k + 1 < len(S):
            t2 = S[k + 1]["t"]; x2c, _ = crests(S[k + 1]["x"], S[k + 1]["h"], sigma)
            for c in xc:
                dd = x2c - c; dd = dd[(dd > 0) & (dd < 45)]
                if len(dd): cel.append(dd.min() / (t2 - r["t"])); celx.append(c)
    sh = {k: np.median(np.array(v), 0) for k, v in shapes.items()}
    return dict(S=S, cel=np.array(cel), celx=np.array(celx), lam=np.array(lam), hmax=np.array(hmax), hmin=np.array(hmin),
                mean=np.mean(mean), rms=np.mean(rms), shapes=sh, crests=cr, qin=qin, nx=len(S[0]["h"]), t=(S[0]["t"], S[-1]["t"]))


def jump(d):
    fs = sorted(glob.glob(f"{d}/profile_0065*.h5"))[:101]
    r = [read(f) for f in fs]; h = np.array([v["h"] for v in r])
    dh = np.abs(np.diff(h, axis=0)).max(1)
    return dh[0], np.median(dh[1:])


def offsets(A, B):
    """matched crest offset B - A at equal t (nearest crest within 12), against x."""
    o, ox = [], []
    for (ta, xa), (tb, xb) in zip(A["crests"], B["crests"]):
        if abs(ta - tb) > 1e-6: continue
        for c in xa:
            if len(xb) == 0: continue
            j = np.argmin(abs(xb - c))
            if abs(xb[j] - c) < 12: o.append(xb[j] - c); ox.append(c)
    return np.array(ox), np.array(o)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dt", type=float, default=1.0); ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--out", default=f"{STORE}/datasets/BasC/DNS/param_space/ClosureData/mesh_study/levels_13_14_15"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {n: level_stats(n, d, a.dt, a.sigma) for n, d in LEVELS.items()}
    print(f"t {R['L14']['t'][0]:.0f}-{R['L14']['t'][1]:.0f}, one profile per {a.dt}, x < {XMAX:.0f}")
    print("restart jump: max|dh| between t 650 and the first profile after it vs median of the next 100 steps")
    for n, d in LEVELS.items():
        j0, jm = jump(d); print(f"  {n}: {j0:.4f} vs {jm:.4f}")
    bins = [60, 200, 340, 480, 620]
    print(f"\n{'level':5s} {'nx':>6s} {'dx':>7s} {'celerity':>9s} {'crest':>7s} {'trough':>7s} {'lambda':>7s} {'mean h':>7s} {'rms h':>7s}   celerity in x bins {bins}")
    for n, r in R.items():
        cb = [np.median(r["cel"][(r["celx"] >= b) & (r["celx"] < b + 140)]) for b in bins]
        print(f"{n:5s} {r['nx']:6d} {LX/r['nx']:7.4f} {np.median(r['cel']):9.4f} {np.median(r['hmax']):7.4f} {np.median(r['hmin']):7.4f} "
              f"{np.median(r['lam']):7.2f} {r['mean']:7.4f} {r['rms']:7.4f}   " + " ".join(f"{c:.3f}" for c in cb))
    def richardson(c, lab):
        d1, d2 = c[1] - c[0], c[2] - c[1]
        if d1 * d2 > 0 and abs(d1) > abs(d2):
            p = np.log(abs(d1 / d2)) / np.log(2); cinf = c[2] + d2 / (2**p - 1)
            print(f"{lab}: L13 {c[0]:.4f} L14 {c[1]:.4f} L15 {c[2]:.4f}; observed order {p:.2f}, Richardson {cinf:.4f} "
                  f"(L14 {100*(c[1]-cinf)/cinf:+.2f} %, L15 {100*(c[2]-cinf)/cinf:+.2f} %)")
        else:
            print(f"{lab}: L13 {c[0]:.4f} L14 {c[1]:.4f} L15 {c[2]:.4f}; differences {d1:+.4f}, {d2:+.4f}: not converging monotonically")
    print("inlet flux q(x 2-10), time mean: " + ", ".join(f"{n} {R[n]['qin']:.4f}" for n in R))
    richardson([np.median(R[n]["cel"]) for n in R], "celerity")
    # Nusselt scaling: the velocity scale of the film actually carried is q_in^(2/3) (q ~ h^3, u ~ h^2)
    richardson([np.median(R[n]["cel"]) / R[n]["qin"]**(2 / 3) for n in R], "celerity / q_in^(2/3)")
    print("\ncrest-aligned fields, median over waves, |xi| <= 40: relative L2 difference and peak ratio vs L15")
    print(f"{'field':5s} " + " ".join(f"{n+' relL2':>11s} {n+' peak':>9s}" for n in ("L13", "L14")))
    for k in ("h", "q", "M", "tau", "dM", "dT"):
        ref = R["L15"]["shapes"][k]; row = f"{k:5s} "
        for n in ("L13", "L14"):
            v = R[n]["shapes"][k]; row += f"{np.linalg.norm(v-ref)/np.linalg.norm(ref):11.3f} {np.abs(v).max()/np.abs(ref).max():9.3f} "
        print(row)
    print("\nmatched crest offset at equal t (B - A), median in x bins")
    for A_, B_ in (("L13", "L14"), ("L14", "L15")):
        ox, o = offsets(R[A_], R[B_])
        print(f"  {B_}-{A_}: " + " ".join(f"{np.median(o[(ox>=b)&(ox<b+140)]):+.2f}" for b in bins) + f"  (n {len(o)})")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5)); cols = {"L13": "#e69f00", "L14": "#2a6fdb", "L15": "k"}
    for i, k in enumerate(("h", "q", "M", "tau", "dM", "dT")):
        A = ax.flat[i]
        for n, r in R.items(): A.plot(XI, r["shapes"][k], color=cols[n], lw=1.2 if n != "L15" else 0.9, label=n)
        A.set_title(k, fontsize=10); A.set_xlabel(r"$\xi = x - x_{crest}$")
    ax.flat[0].legend(frameon=False, fontsize=8); fig.tight_layout()
    fn = f"{a.out}/crest_aligned_levels.png"; fig.savefig(fn, dpi=130); print("wrote", fn)
    np.savez(fn.replace(".png", ".npz"), xi=XI, **{f"{n}_{k}": r["shapes"][k] for n, r in R.items() for k in r["shapes"]})   # paper fig03


if __name__ == "__main__":
    main()
