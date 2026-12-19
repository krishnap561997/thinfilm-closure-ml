"""Neutral stability curves at fixed fluid (Kapitza number), in the manner of Richard et al. (2019): neutral
frequency omega_c = k_c c_c and phase speed c_c against Re for Orr-Sommerfeld, the Lavalle model and the trained
closures. In the Nusselt scaling of this project Ca = (3 Re)^(2/3) / (3 Gamma), so Ca changes along each curve.

    python scripts/paper/b3_neutral_gamma.py [--ncpu 8] [--redo_os] [--models run ...]

Uses os_point / model_point of b3_neutral.py. Writes $THINFILM_STORE/.../paper/scores/b3_gamma_{os,models}.csv
and docs/results/figures/b3/b3_neutral_gamma.png (shaded: outside the training range 10 <= Re <= 200,
0.005 <= Ca <= 0.1).
"""
import argparse, math, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import b3_neutral as B  # noqa: E402

GAMMAS = [193.0, 1000.0, 3400.0]
BETAS = [90.0, 45.0, 6.4]
NRE = 30
RE_TR, CA_TR = (10.0, 200.0), (0.005, 0.1)
MODELS = {"lavalle": ("Lavalle", "0.45", "--"),
          "mlp_lumped_s0.5_L10_ext22_osfull_seed0": ("lumped seed 0 (paper v4)", "#ff7f0e", "-"),
          "abl22_tgt_mxtw_osfull_seed0": ("ΔMx+ΔTw seed 0", "#1f77b4", "-"),
          "abl22_tgt_mxtw_osfull_linqxx_seed0": ("ΔMx+ΔTw + e·q_xx seed 0", "#d62728", "-"),
          "abl22_in_qxx_osfull_seed0": ("lumped, q_xx input, seed 0", "#2ca02c", ":")}


def ca_of(Re, G):
    return (3 * Re) ** (2 / 3) / (3 * G)


def grid():
    pts = []
    for G in GAMMAS:
        for b in BETAS:
            Rec = 5.0 / 6.0 / math.tan(math.radians(b))
            for Re in np.geomspace(max(3.0, 1.1 * Rec), 300.0, NRE):
                pts.append((G, b, float(Re)))
    return pts


def os_one(p):
    G, b, Re = p
    r = B.os_point((ca_of(Re, G), b, Re)); r["Gamma"] = G
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncpu", type=int, default=8); ap.add_argument("--redo_os", action="store_true")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    fo = B.OUT / "b3_gamma_os.csv"
    if fo.exists() and not a.redo_os:
        O = pd.read_csv(fo)
    else:
        from multiprocessing import Pool
        with Pool(a.ncpu) as pool:
            O = pd.DataFrame(pool.map(os_one, grid()))
        O.to_csv(fo, index=False)
    print(f"OS: {O.k_c.notna().sum()} of {len(O)} neutral points")
    for m in a.models:
        if m != "lavalle":
            B.MODEL_CACHE[m] = B.load_run(os.path.join(B.D.BASE, "runs", m)); B.MODEL_CACHE[m][0].eval()
    rows = []
    for _, r in O.iterrows():
        for m in a.models:
            kc, cc, km, wm = B.model_point(m, r.Ca, r.beta, r.Re)
            rows.append(dict(model=m, Gamma=r.Gamma, beta=r.beta, Re=r.Re, Ca=r.Ca, k_c=kc, c_c=cc,
                             k_c_os=r.k_c, c_c_os=r.c_c))
    R = pd.DataFrame(rows)
    R["ew"] = (R.k_c * R.c_c) / (R.k_c_os * R.c_c_os) - 1; R["ec"] = R.c_c / R.c_c_os - 1
    R["in_range"] = R.Re.between(*RE_TR) & R.Ca.between(*CA_TR)
    R.to_csv(B.OUT / "b3_gamma_models.csv", index=False)
    T = R[R.in_range]
    print(f"in training range: median |error| of omega_c, c_c ({T.groupby('model').size().iloc[0]} points)")
    for m in a.models:
        s = T[T.model == m]
        print(f"  {m:42s} omega_c {s.ew.abs().median():.4f} (max {s.ew.abs().max():.3f})   "
              f"c_c {s.ec.abs().median():.4f} (max {s.ec.abs().max():.3f})")
    plot(O, R, a.models)


def plot(O, R, models):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2 * len(GAMMAS), len(BETAS), figsize=(13, 4.0 * len(GAMMAS) * 1.25), sharex="col")
    for i, G in enumerate(GAMMAS):
        for j, b in enumerate(BETAS):
            o = O[(O.Gamma == G) & (O.beta == b)].sort_values("Re")
            a1, a2 = ax[2 * i, j], ax[2 * i + 1, j]
            a1.plot(o.Re, o.k_c * o.c_c, "k-", lw=2.4, label="Orr–Sommerfeld")
            a2.plot(o.Re, o.c_c, "k-", lw=2.4)
            for m in models:
                lab, c, ls = MODELS.get(m, (m, None, "-"))
                s = R[(R.model == m) & (R.Gamma == G) & (R.beta == b)].sort_values("Re")
                a1.plot(s.Re, s.k_c * s.c_c, color=c, ls=ls, lw=1.5, label=lab)
                a2.plot(s.Re, s.c_c, color=c, ls=ls, lw=1.5)
            # shade outside the training range
            ok = o.Re.between(*RE_TR) & o.Ca.between(*CA_TR)
            lo, hi = (o.Re[ok].min(), o.Re[ok].max()) if ok.any() else (np.nan, np.nan)
            for axx in (a1, a2):
                axx.set_xscale("log")
                if ok.any():
                    axx.axvspan(o.Re.min(), lo, color="0.9", zorder=0); axx.axvspan(hi, o.Re.max(), color="0.9", zorder=0)
                else:
                    axx.axvspan(o.Re.min(), o.Re.max(), color="0.9", zorder=0)
            a1.set_yscale("log")
            a1.set_title(f"Γ = {G:g}, β = {b:g}°", fontsize=10)
            if j == 0:
                a1.set_ylabel("neutral frequency $\\omega_c=k_c c_c$"); a2.set_ylabel("phase speed $c_c$")
    for j in range(len(BETAS)):
        ax[-1, j].set_xlabel("Re")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Neutral stability at fixed fluid (Kapitza number Γ), after Richard et al. (2019). "
                 "Grey: outside training range (10 ≤ Re ≤ 200, 0.005 ≤ Ca ≤ 0.1)", fontsize=10)
    fig.tight_layout()
    out = B.ROOT / "docs/results/figures/b3"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "b3_neutral_gamma.png", dpi=100)
    print(f"figure -> {out / 'b3_neutral_gamma.png'}")


if __name__ == "__main__":
    main()
