"""Figure 6: the closure terms and why Delta P_x is left out.

(a) h and the four closure terms, -dM_x, -dT_w, +dP_x, +dD_x, with the lumped residual S = d_t q - RHS_Lav
    (paper convention: d_t q = RHS_Lav + S), across one large wave and its capillary ripples in the held-out broadband
    DNS Re 120 Ca 0.01 beta 45 deg (t = 1500). S is computed as for training (data.lumped_target: the ROM's discrete
    q-RHS on the ROM grid, two-level time derivative, Gaussian filter w = 0.5); the four terms are the extracted
    ClosureData fields with the same filter.
(b) crest-aligned Delta P_x and Delta M_x for one matched wave at mesh levels 14 and 15 (oracle case, mesh study):
    Delta M_x agrees between meshes, Delta P_x carries interface spikes that differ.
(c) per case, correlation of the four-term sum with S against rms Delta P_x / rms S (correlations explainer 11 Dec
    §9.1 table): the sum tracks S only where Delta P_x is small against S.
module load texlive/2023; python scripts/paper/fig06_closure_terms.py
"""
import os, sys
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, DATA, ROOT, panel, legend_east, BLUE, ORANGE, GREEN, RED, VIOLET, GREY
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
from check_momentum_budget import restrict, rom_rhs_q, with_ghosts  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CASE, T, XW = "Re120_Ca0_010_theta45", 1500.0, (585.0, 640.0)
W = 0.5
# correlations explainer (2026-12-11) §9.1: case, corr(sum, S), rms S, rms dP_x (burst data; dense restarts marked)
TAB = [("Re10 Ca0.01 b45", 0.42, 0.107, 1.511), ("Re10 Ca0.1 b45", 0.60, 0.158, 3.146), ("Re20 Ca0.06 b90", 0.75, 0.276, 0.940),
       ("Re40 Ca0.01 b90", 0.89, 0.237, 0.368), ("Re40 Ca0.02 b6.4", 0.56, 0.029, 2.133), ("Re40 Ca0.1 b45", 0.58, 0.095, 0.645),
       ("Re50 Ca0.01 b45", 0.82, 0.161, 0.509), ("Re80 Ca0.02 b45", 0.81, 0.186, 0.319), ("Re120 Ca0.005 b90", 0.96, 0.204, 0.113),
       ("Re120 Ca0.01 b6.4", 0.47, 0.025, 1.025), ("Re120 Ca0.01 b90", 0.96, 0.170, 0.116), ("Re200 Ca0.005 b6.4", 0.47, 0.028, 0.625),
       ("Re200 Ca0.01 b45", 0.89, 0.109, 0.122), ("Re200 Ca0.02 b6.4", 0.35, 0.024, 0.632)]
DENSE = [("Re10", 0.41, 0.040, 1.372), ("Re20", 0.72, 0.086, 0.972), ("Re40 Ca0.002", 0.73, 0.071, 0.350), ("Re120", 0.83, 0.088, 0.214)]


def snapshot():
    with h5py.File(DATA / f"BasC/DNS/param_space/ClosureData/thinfilm_closure_data_{CASE}.h5") as g:
        x = g["x"][:]; tc = g["t"][:].ravel(); j = int(np.argmin(abs(tc - T))); dt = float(g["dt"][:].ravel()[j])
        P = {k: float(g["parameters"][k][()]) for k in ("Re", "Ca", "angle")}
        P["Lambda"] = float(g["parameters/Lambda"][()]) if "Lambda" in g["parameters"] else 3.0
        We = P["Re"] * P["Ca"]
        d = x[1] - x[0]; L = float(x[-1] + 0.5 * d); N = int(round(L / 0.2)); dxR = L / N; XR = (np.arange(N) + 0.5) * dxR
        rhs, qs = 0.0, []
        for sfx in ("", "_m"):
            hR, qR, hxR = (restrict(x, g[k + sfx][:, j], N, L) for k in ("h", "q", "h_x"))
            rhs = rhs + 0.5 * rom_rhs_q(with_ghosts(hR), with_ghosts(qR), with_ghosts(np.sqrt(hR / We) * hxR), dxR, P)["total"]
            qs.append(qR)
        S_code = gaussian_filter1d(rhs - (qs[0] - qs[1]) / dt, W / dxR, mode="nearest")   # RHS_ROM - d_t q
        f = lambda k: gaussian_filter1d(0.5 * (g[k][:, j] + g[k + "_m"][:, j]), W / d, mode="nearest")
        terms = dict(h=g["h"][:, j], Mx=f("delta_Mx_ML"), Tw=f("delta_Tw_ML"), Px=f("delta_Px_ML_v2"), Dx=f("delta_Dx_ML"))
    return x, XR, -S_code, terms, tc[j]


def main():
    apply()
    fig = plt.figure(figsize=(W1, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.5, wspace=0.32)
    # (a)
    x, XR, S, Tm, tt = snapshot()
    a = fig.add_subplot(gs[0, :]); m = (x > XW[0]) & (x < XW[1]); mR = (XR > XW[0]) & (XR < XW[1])
    a.plot(x[m], -Tm["Mx"][m], color=BLUE, label=r"$-\Delta M_x$")
    a.plot(x[m], -Tm["Tw"][m], color=ORANGE, label=r"$-\Delta T_w$")
    a.plot(x[m], Tm["Px"][m], color=VIOLET, lw=0.8, label=r"$\Delta P_x$")
    a.plot(x[m], Tm["Dx"][m], color=GREEN, label=r"$\Delta D_x$")
    a.plot(XR[mR], S[mR], color="k", lw=1.3, label=r"$S$")
    a.axhline(0, color="0.7", lw=0.5)
    a.set_xlim(*XW); a.set_xlabel(r"$x$"); a.set_ylabel("Closure terms")
    a2 = a.twinx(); a2.plot(x[m], Tm["h"][m], color="0.55", lw=0.8, ls="--", label=r"$h$ (right axis)")
    a2.set_ylabel(r"$h$", color="0.45"); a2.tick_params(axis="y", colors="0.45"); a2.set_ylim(0, 3.0)
    lo = np.percentile(np.concatenate([-Tm["Mx"][m], -Tm["Tw"][m], S[mR]]), [0.5, 99.5]); pad = 0.25 * (lo[1] - lo[0])
    a.set_ylim(lo[0] - pad, lo[1] + pad)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(1.12, 0.5), borderaxespad=0.0, fontsize=7)
    a.set_title(rf"DNS, $\mathrm{{Re}}=120$, $\mathrm{{Ca}}=0.01$, $\beta=45^\circ$, $t={tt:.0f}$", fontsize=8)
    panel(a, "a")
    print(f"(a) t={tt}: rms in window S {np.sqrt(np.mean(S[mR]**2)):.3f}, -dMx {np.sqrt(np.mean(Tm['Mx'][m]**2)):.3f}, "
          f"-dTw {np.sqrt(np.mean(Tm['Tw'][m]**2)):.3f}, dPx {np.sqrt(np.mean(Tm['Px'][m]**2)):.3f}, dDx {np.sqrt(np.mean(Tm['Dx'][m]**2)):.3f}")
    # (b)
    z = np.load(DATA / "BasC/DNS/param_space/ClosureData/mesh_study/compare/aligned_profiles.npz"); xi = z["xi"]; k = 30
    b = fig.add_subplot(gs[1, 0])
    for lv, ls in (("L14", "-"), ("L15", "--")):
        b.plot(xi, z[f"raw_delta_Px_ML_{lv}"][k], color=VIOLET, ls=ls, lw=0.8)
        b.plot(xi, z[f"raw_delta_Mx_ML_{lv}"][k], color=BLUE, ls=ls, lw=0.9)
    from matplotlib.lines import Line2D
    b.legend([Line2D([], [], color=VIOLET), Line2D([], [], color=BLUE), Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")],
             [r"$\Delta P_x$", r"$\Delta M_x$", "Level 14", "Level 15"], loc="lower left", fontsize=6.5, ncol=2, columnspacing=0.8)
    b.set_xlim(-30, 20); b.set_xlabel(r"$\xi = x - x_{\mathrm{crest}}$"); b.set_ylabel("Closure term")
    panel(b, "b")
    # (c)
    c = fig.add_subplot(gs[1, 1])
    r = np.array([t[3] / t[2] for t in TAB]); cr = np.array([t[1] for t in TAB])
    c.semilogx(r, cr, "o", color="k", ms=3.5, label="Broadband cases")
    rd = np.array([t[3] / t[2] for t in DENSE]); cd = np.array([t[1] for t in DENSE])
    c.semilogx(rd, cd, "s", mfc="none", color="k", ms=3.5, label="Dense restarts")
    c.set_xlabel(r"$\mathrm{rms}\,\Delta P_x / \mathrm{rms}\,S$"); c.set_ylabel(r"$\mathrm{corr}\,(\Sigma,\ S)$")
    c.set_ylim(0.3, 1.0); c.legend(loc="upper right", fontsize=7)
    panel(c, "c")
    save(fig, "fig06_closure_terms")


if __name__ == "__main__":
    main()
