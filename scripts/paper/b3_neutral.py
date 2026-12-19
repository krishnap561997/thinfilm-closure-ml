"""B3 (09-model-evaluation, Stage B): neutral curves of the linearised models against Orr-Sommerfeld, as in Richard
et al. (2019) figs 3-4. For fixed (Ca, beta) and Re from 10 (or 1.15 Re_c) to 300: the temporal cut-off wavenumber
k_c (growth rate 0) and the phase speed c_c = omega/k there. B3b (19 Dec): the peak temporal growth rate
omega_i,max and its wavenumber k_max on the same grid, so that "growth inside the band" and "cut-off" are separate rows.

Model dispersion: the augmented relation of the OS training penalty (losses.disp_F, or disp_general for models with
neighbourhood inputs), linearised about the Nusselt film with the model's input filter (sigma); it is quadratic in
omega, so the least stable temporal root is exact. Lavalle = zero closure (checked against os_solver.lavalle_temporal).
OS: os_solver.temporal (collocation for the bisection, shooting polish at the end).
The safeguard (_sg2) does not act on the flat film, so one curve per trained network.

    module load gcc/14.2.0; python scripts/paper/b3_neutral.py [--redo_os] [--plot]
Writes $THINFILM_STORE/.../paper/scores/b3_neutral.csv (and b3_os_neutral.csv, the OS cache); prints per-model errors
in k_c and c_c over the training range (10 <= Re <= 200); --plot writes docs/results/figures/b3/*.png.
"""
import argparse, math, os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, ROOT
sys.path.insert(0, str(ROOT / "ml/structured_closure")); sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld"))
import data as D  # noqa: E402
import losses as LS  # noqa: E402
from model import load_run  # noqa: E402

OUT = SC / "paper/scores"
CAS = [0.005, 0.01, 0.02]
BETAS = [6.4, 45.0, 90.0]
NRE = 22
RE_MAX_TRAIN = 200.0
MODELS = ["lavalle"] + [f"abl22_tgt_mxtw_osfull_seed{k}" for k in range(5)] + \
         [f"mlp_lumped_s0.5_L10_ext22_osfull_seed{k}" for k in range(5)]
KGRID = np.geomspace(1e-3, 6.0, 600)


def grid():
    pts = []
    for Ca in CAS:
        for b in BETAS:
            cotb = 1 / math.tan(math.radians(b))
            Rec = 5.0 / 6.0 * cotb
            for Re in np.geomspace(max(10.0, 1.15 * Rec), 300.0, NRE):
                pts.append((Ca, b, float(Re)))
    return pts


def bisect(f, lo, hi, tol=1e-7):
    """f(lo) > 0 > f(hi)."""
    while hi - lo > tol * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def first_crossing(gi, ks):
    """First k in ks where the growth gi changes from > 0 to <= 0 (None if never positive / never stable)."""
    pos = gi > 0
    if not pos.any():
        return None
    i0 = int(np.argmax(pos))
    j = np.where(~pos[i0:])[0]
    if not len(j):
        return None
    j = i0 + int(j[0])
    return ks[j - 1], ks[j]


def golden_max(f, a, b, tol=1e-6):
    """Maximiser of a unimodal f on [a, b]."""
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a); fc, fd = f(c), f(d)
    while b - a > tol * b:
        if fc > fd: b, d, fd = d, c, fc; c = b - g * (b - a); fc = f(c)
        else: a, c, fc = c, d, fd; d = a + g * (b - a); fd = f(d)
    x = 0.5 * (a + b); return x, f(x)


def peak(wi, ks, f):
    """(k_max, omega_i,max): bracket from the grid growth wi = Im omega(ks), refine by golden section on f."""
    i = int(np.argmax(wi)); lo, hi = ks[max(i - 1, 0)], ks[min(i + 1, len(ks) - 1)]
    return golden_max(f, lo, hi)


# ---------------------------------------------------------------- Orr-Sommerfeld
def os_point(args):
    import os_solver as osv
    Ca, b, Re = args
    cotb = 1 / math.tan(math.radians(b))
    g = lambda k: osv.temporal(k, Re, Ca, cotb, do_polish=False).imag  # noqa: E731
    ks = np.geomspace(0.01, 4.0, 60)
    gi = np.array([g(k) for k in ks])
    br = first_crossing(gi, ks)
    if br is None:
        return dict(Ca=Ca, beta=b, Re=Re, k_c=np.nan, c_c=np.nan)
    kc = bisect(g, *br)
    c = osv.temporal(kc, Re, Ca, cotb, do_polish=True)
    wi = lambda k: k * osv.temporal(k, Re, Ca, cotb, do_polish=False).imag  # noqa: E731
    kk = np.linspace(0.02, 1.0, 25) * kc
    km, wm = peak(np.array([wi(k) for k in kk]), kk, wi)
    return dict(Ca=Ca, beta=b, Re=Re, k_c=kc, c_c=c.real, ci_check=c.imag, k_max=km, w_max=wm)


def os_curves(redo, ncpu):
    fn = OUT / "b3_os_neutral.csv"
    if fn.exists() and not redo:
        return pd.read_csv(fn)
    from multiprocessing import Pool
    with Pool(ncpu) as pool:
        rows = pool.map(os_point, grid())
    R = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); R.to_csv(fn, index=False)
    return R


# ---------------------------------------------------------------- models
class Disp:
    """omega roots of the model's augmented dispersion relation at real k (vectorised in k)."""

    def __init__(self, name, Ca, b, Re):
        self.Re, self.We, self.cotb = Re, Re * Ca, 1 / math.tan(math.radians(b))
        f64 = torch.float64
        if name == "lavalle":
            self.kind, self.sigma = "F", 0.0
            self.L = {k: torch.tensor(0.0, dtype=f64) for k in ("Fh", "Fq", "a", "kap", "g1", "g2", "g3")}
            return
        model, cfg = MODEL_CACHE[name]
        self.sigma = cfg.get("sigma", 0.5)
        p = torch.tensor(D.pfeat(Re, Ca, math.radians(b)), dtype=f64)
        with torch.enable_grad():
            if getattr(model, "n_ex", 0):
                self.kind, self.lay = "G", model.lay
                self.g = model.linear_g(p[None, :]).detach().double()
            else:
                self.kind = "F"
                L = model.linear(p, torch.tensor(Re, dtype=f64), torch.tensor(self.cotb, dtype=f64))
                self.L = {k: v.detach().double() for k, v in L.items()}

    def F(self, k, om):
        if self.kind == "F":
            return LS.disp_F(k, om, self.Re, self.We, self.cotb, self.L, self.sigma)
        return LS.disp_general(k[None, :], om[None, :], self.Re, self.We, self.cotb, self.g, self.lay)[0]

    def omega(self, ks):
        k = torch.as_tensor(np.atleast_1d(ks), dtype=torch.complex128)
        z = torch.zeros_like(k); one = torch.ones_like(k)
        C = self.F(k, z); F1 = self.F(k, one); Fm = self.F(k, -one)
        A = (F1 + Fm) / 2 - C; B = (F1 - Fm) / 2
        d = torch.sqrt(B * B - 4 * A * C)
        r = torch.stack([(-B + d) / (2 * A), (-B - d) / (2 * A)])
        return r.gather(0, r.imag.argmax(0, keepdim=True))[0].numpy()


def model_point(name, Ca, b, Re):
    """(k_c, c_c, k_max, omega_i,max) of the model."""
    M = Disp(name, Ca, b, Re)
    gi = M.omega(KGRID).imag
    f = lambda k: float(M.omega(k).imag[0])  # noqa: E731
    km, wm = peak(gi, KGRID, f)
    br = first_crossing(gi, KGRID)
    if br is None:
        return np.nan, np.nan, km, wm
    kc = bisect(f, *br)
    return kc, float((M.omega(kc)[0] / kc).real), km, wm


MODEL_CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo_os", action="store_true"); ap.add_argument("--ncpu", type=int, default=4)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[], help="run names appended to MODELS")
    a = ap.parse_args()
    MODELS.extend(m for m in a.extra if m not in MODELS)
    O = os_curves(a.redo_os, a.ncpu)
    print(f"OS: {O.k_c.notna().sum()} of {len(O)} neutral points; max |Im c| at k_c after polish "
          f"{O.ci_check.abs().max():.1e}")
    for m in MODELS[1:]:
        MODEL_CACHE[m] = load_run(os.path.join(D.BASE, "runs", m))
        MODEL_CACHE[m][0].eval()
    rows = []
    for _, r in O.iterrows():
        for m in MODELS:
            kc, cc, km, wm = model_point(m, r.Ca, r.beta, r.Re)
            rows.append(dict(model=m, Ca=r.Ca, beta=r.beta, Re=r.Re, k_c=kc, c_c=cc, k_c_os=r.k_c, c_c_os=r.c_c,
                             k_max=km, w_max=wm, k_max_os=r.k_max, w_max_os=r.w_max))
    R = pd.DataFrame(rows)
    R["ek"] = R.k_c / R.k_c_os - 1; R["ec"] = R.c_c / R.c_c_os - 1
    R["ekm"] = R.k_max / R.k_max_os - 1; R["ew"] = R.w_max / R.w_max_os - 1
    R["in_range"] = R.Re <= RE_MAX_TRAIN + 1e-9
    R.to_csv(OUT / "b3_neutral.csv", index=False)
    T = R[R.in_range]
    print(f"\nB3 neutral curves, Ca {CAS} x beta {BETAS}, {T.Re.nunique()} Re values in 10-200 per curve "
          f"({len(T) // len(MODELS)} points); errors relative to OS")
    print(f"{'model':42s} {'med|ek|':>8s} {'max|ek|':>8s} {'med|ec|':>8s} {'max|ec|':>8s} {'n nan':>5s}")
    for m in MODELS:
        s = T[T.model == m]
        print(f"{m:42s} {s.ek.abs().median():8.4f} {s.ek.abs().max():8.4f} {s.ec.abs().median():8.4f} "
              f"{s.ec.abs().max():8.4f} {s.k_c.isna().sum():5d}")
    print(f"\nB3b peak temporal growth: errors in omega_i,max (ew) and k_max (ekm), in range")
    print(f"{'model':42s} {'med|ew|':>8s} {'max|ew|':>8s} {'med|ekm|':>8s} {'max|ekm|':>8s}")
    for m in MODELS:
        s = T[T.model == m]
        print(f"{m:42s} {s.ew.abs().median():8.4f} {s.ew.abs().max():8.4f} {s.ekm.abs().median():8.4f} {s.ekm.abs().max():8.4f}")
    print("\nmedian |ew| by beta (in range):")
    print(T.assign(a=T.ew.abs()).pivot_table(index="model", columns="beta", values="a", aggfunc="median").round(4).to_string())
    print("\nmedian |ek| by beta (in range):")
    print(T.assign(aek=T.ek.abs()).pivot_table(index="model", columns="beta", values="aek", aggfunc="median").round(4).to_string())
    print("\nmedian |ec| by beta (in range):")
    print(T.assign(aec=T.ec.abs()).pivot_table(index="model", columns="beta", values="aec", aggfunc="median").round(4).to_string())
    if a.plot:
        plot(R)


def plot(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = ROOT / "docs/results/figures/b3"; fd.mkdir(parents=True, exist_ok=True)
    fam = lambda m: "Lavalle" if m == "lavalle" else ("ΔM_x+ΔT_w" if "mxtw" in m else "lumped")  # noqa: E731
    col = {"Lavalle": "0.5", "ΔM_x+ΔT_w": "tab:blue", "lumped": "tab:orange"}
    for Ca in CAS:
        fig, ax = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
        for j, b in enumerate(BETAS):
            S = R[(R.Ca == Ca) & (R.beta == b)]
            o = S[S.model == "lavalle"]
            ax[0, j].plot(o.Re, o.k_c_os, "k-", lw=2, label="OS")
            ax[1, j].plot(o.Re, o.c_c_os, "k-", lw=2)
            ax[2, j].plot(o.Re, o.w_max_os, "k-", lw=2)
            for m in MODELS:
                s = S[S.model == m]; f = fam(m)
                kw = dict(color=col[f], lw=1.2 if f != "Lavalle" else 1.8, ls="--" if f == "Lavalle" else "-", alpha=0.8)
                ax[0, j].plot(s.Re, s.k_c, label=f if m.endswith(("seed0", "lavalle")) else None, **kw)
                ax[1, j].plot(s.Re, s.c_c, **kw)
                ax[2, j].plot(s.Re, s.w_max, **kw)
            for i in (0, 1, 2):
                ax[i, j].axvspan(RE_MAX_TRAIN, 300, color="0.92"); ax[i, j].set_xscale("log")
            ax[0, j].set_title(f"β = {b:g}°, Ca = {Ca:g}"); ax[2, j].set_xlabel("Re"); ax[2, j].set_yscale("log")
        ax[0, 0].set_ylabel("cut-off wavenumber $k_c$"); ax[1, 0].set_ylabel("phase speed at $k_c$, $c_c$")
        ax[2, 0].set_ylabel("peak growth rate $\\omega_{i,max}$")
        ax[0, 0].legend(fontsize=8)
        fig.suptitle("B3: neutral curves, linearised models (5 seeds each) vs Orr–Sommerfeld; grey band: Re > 200 (extrapolation)")
        fig.tight_layout(); fig.savefig(fd / f"b3_neutral_Ca{Ca:g}.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for f in col:
        s = R[R.model.map(fam) == f]
        g = s.groupby(["Ca", "beta", "Re"])[["ek", "ec", "ew", "ekm"]].median().reset_index()
        for i, e in enumerate(("ek", "ec", "ew", "ekm")):
            ax[i].plot(g.Re, 100 * g[e].abs(), "o", ms=3, color=col[f], label=f, alpha=0.7)
    for i, t in enumerate(("|k_c / k_c,OS − 1| (%)", "|c_c / c_c,OS − 1| (%)", "|ω_i,max / ω_i,max,OS − 1| (%)",
                           "|k_max / k_max,OS − 1| (%)")):
        ax[i].set_xscale("log"); ax[i].set_yscale("log"); ax[i].set_xlabel("Re"); ax[i].set_ylabel(t)
        ax[i].axvspan(RE_MAX_TRAIN, 300, color="0.92")
    ax[0].legend(); fig.suptitle("B3 errors at every (Ca, β, Re) point; ML models: median over seeds")
    fig.tight_layout(); fig.savefig(fd / "b3_errors.png", dpi=130); plt.close(fig)
    print(f"figures in {fd}")


if __name__ == "__main__":
    main()
