"""Neutral stability curves in the manner of Richard et al. (2019): neutral frequency omega_c = k_c c_c and phase
speed c_c against Re for Orr-Sommerfeld, the Lavalle model and the trained closures.

--by ca (default, the paper's parameters): one curve per (Ca, beta), read from b3_neutral.csv (run b3_neutral.py
  --extra <runs> first so that every model is in it); figure b3_neutral_ca.png.
--by gamma: one curve per fluid (Kapitza number Gamma, as Richard et al.); in the Nusselt scaling of this project
  Ca = (3 Re)^(2/3) / (3 Gamma), so Ca changes along each curve; figure b3_neutral_gamma.png.

    python scripts/paper/b3_neutral_richard.py [--by ca|gamma] [--ncpu 8] [--redo_os] [--models run ...]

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
    ap.add_argument("--by", choices=["ca", "gamma"], default="ca")
    a = ap.parse_args()
    if a.by == "ca":
        return by_ca(a.models)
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


def by_ca(models):
    R = pd.read_csv(B.OUT / "b3_neutral.csv")
    miss = [m for m in models if m not in set(R.model)]
    if miss:
        sys.exit(f"not in b3_neutral.csv (run b3_neutral.py --extra ...): {miss}")
    R = R[R.model.isin(models)].copy()
    O = R[R.model == "lavalle"][["Ca", "beta", "Re", "k_c_os", "c_c_os"]].rename(columns={"k_c_os": "k_c", "c_c_os": "c_c"})
    R["ew"] = (R.k_c * R.c_c) / (R.k_c_os * R.c_c_os) - 1
    T = R[R.in_range]
    print(f"Re <= {B.RE_MAX_TRAIN:g}: median |error| of omega_c, c_c ({T.groupby('model').size().iloc[0]} points)")
    for m in models:
        s_ = T[T.model == m]
        print(f"  {m:42s} omega_c {s_.ew.abs().median():.4f} (max {s_.ew.abs().max():.3f})   "
              f"c_c {s_.ec.abs().median():.4f} (max {s_.ec.abs().max():.3f})")
    plot(O, R, models, key="Ca", vals=sorted(O.Ca.unique()), betas=sorted(O.beta.unique(), reverse=True))


def plot(O, R, models, key="Gamma", vals=GAMMAS, betas=BETAS):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2 * len(vals), len(betas), figsize=(13, 4.0 * len(vals) * 1.25), sharex="col")
    for i, G in enumerate(vals):
        for j, b in enumerate(betas):
            o = O[(O[key] == G) & (O.beta == b)].sort_values("Re")
            a1, a2 = ax[2 * i, j], ax[2 * i + 1, j]
            a1.plot(o.Re, o.k_c * o.c_c, "k-", lw=2.4, label="Orr–Sommerfeld")
            a2.plot(o.Re, o.c_c, "k-", lw=2.4)
            for m in models:
                lab, c, ls = MODELS.get(m, (m, None, "-")); lw = 1.5
                if m not in MODELS and "_seed" in m:     # extra seeds of a listed model: thin, same colour, no label
                    base = m[:m.rindex("_seed")] + "_seed0"
                    if base in MODELS: lab, c, ls, lw = (None,) + MODELS[base][1:] + (0.6,)
                s = R[(R.model == m) & (R[key] == G) & (R.beta == b)].sort_values("Re")
                a1.plot(s.Re, s.k_c * s.c_c, color=c, ls=ls, lw=lw, label=lab)
                a2.plot(s.Re, s.c_c, color=c, ls=ls, lw=lw)
            # shade outside the training range
            ok = o.Re.between(*RE_TR) & o.Ca.between(*CA_TR)
            lo, hi = (o.Re[ok].min(), o.Re[ok].max()) if ok.any() else (np.nan, np.nan)
            if key == "Ca" and ok.any():
                lo, hi = max(RE_TR[0], o.Re.min()), RE_TR[1]
            for axx in (a1, a2):
                axx.set_xlim(0, o.Re.max() * 1.02)
                if ok.any():
                    axx.axvspan(o.Re.min(), lo, color="0.9", zorder=0); axx.axvspan(hi, o.Re.max(), color="0.9", zorder=0)
                else:
                    axx.axvspan(o.Re.min(), o.Re.max(), color="0.9", zorder=0)
            a1.set_yscale("log")
            a1.set_title(f"{'Γ' if key == 'Gamma' else 'Ca'} = {G:g}, β = {b:g}°", fontsize=10)
            if j == 0:
                a1.set_ylabel("neutral frequency $\\omega_c=k_c c_c$"); a2.set_ylabel("phase speed $c_c$")
    for j in range(len(betas)):
        ax[-1, j].set_xlabel("Re")
    ax[0, 0].legend(fontsize=8)
    what = "fixed fluid (Kapitza number Γ)" if key == "Gamma" else "fixed Ca and β"
    fig.suptitle(f"Neutral stability at {what}, after Richard et al. (2019). "
                 "Grey: outside training range (10 ≤ Re ≤ 200, 0.005 ≤ Ca ≤ 0.1)", fontsize=10)
    fig.tight_layout()
    out = B.ROOT / "docs/results/figures/b3"; out.mkdir(parents=True, exist_ok=True)
    fn = out / f"b3_neutral_{'gamma' if key == 'Gamma' else 'ca'}.png"
    fig.savefig(fn, dpi=100); print(f"figure -> {fn}")


if __name__ == "__main__":
    main()
