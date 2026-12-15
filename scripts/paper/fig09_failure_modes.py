"""Figure 9: failure modes of a learned closure without each constraint.
(a) uniform film, unconstrained MLPs (A.1, a1_uniform_state.csv; the 1x16 (h, h_x) sum MLP and the separate
    dM_x / dT_w MLPs): constant forcing S_0 relative to the wall friction 3/Re and the kinematic-speed shift, per
    case against Re (development and held-out cases);
(b) linear waves, comb-inlet ROM at Re 120 Ca 0.01 beta 45: spatial growth -k_i against omega for Lavalle, an
    unconstrained MLP (sum, not flat-exact), a flat-exact MLP without the OS penalty (lambda_lin = 0) and the final
    model, against OS and the comb DNS;
(c, d) drain-out without the safeguard: Re 80 Ca 0.01 beta 90 broadband, flat-exact MLP (sigma 0.5, seed 0):
    min_x h against t (DNS, Lavalle, MLP, MLP + safeguard) with the training minimum of h and the taper band, and
    h near the thinnest cell over the last 5 time units before the crash.
module load texlive/2023; python scripts/paper/fig09_failure_modes.py
"""
import csv, os, sys
import numpy as np
import h5py
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, STORE, ROOT, FINAL, panel, legend_east, MODEL, BLUE, ORANGE, GREEN, RED, VIOLET, GREY
sys.path.insert(0, str(ROOT / "scripts/structured-closure")); sys.path.insert(0, str(ROOT / "ml/structured_closure"))
sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld/b6_rom")); sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld"))
from comb_growth_fig import modes  # noqa: E402
from failure_fig import rom_all, dns_all, minh, CRASH, H_TRAIN_MIN, TAPER  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CASE = "Re120_Ca0_010_theta45"
CR_CASE, CR_RUN = "Re080_Ca0_010_theta90", "mlp_s0.5_L10_seed0"


def main():
    apply()
    fig, ax = plt.subplots(2, 2, figsize=(W1, 4.3), constrained_layout=True)
    # (a)
    a = ax[0, 0]
    R = list(csv.DictReader(open(STORE / "analysis/structured_closure/a1_uniform_state.csv")))
    for model, col, mk, lab in (("sum_hhx", RED, "o", "Sum"), ("sep_mx_tw", VIOLET, "s", "Separate")):
        rr = [r for r in R if r["model"] == model]
        a.semilogx([float(r["Re"]) for r in rr], [100 * float(r["S0_over_friction"]) for r in rr], mk, color=col, mfc=col, ms=3.5, label=rf"{lab}: $S_0$")
        a.semilogx([float(r["Re"]) for r in rr], [100 * float(r["dc_kin"]) / 3 for r in rr], mk, color=col, mfc="none", ms=3.5, label=rf"{lab}: $\Delta c$")
    a.axhline(0, color="0.6", lw=0.5); a.set_xlabel(r"$\mathrm{Re}$"); a.set_ylabel(r"$S_0/(3/\mathrm{Re})$, $\Delta c_{\mathrm{kin}}/3$ (\%)")
    a.set_ylim(-65, 100); a.legend(loc="upper left", fontsize=6.3, ncol=2, columnspacing=0.6, handletextpad=0.2); panel(a, "a")
    # (b)
    b = ax[0, 1]
    C = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(STORE / f"analysis/orr_sommerfeld/comb_dns/comb_modes_{CASE}.csv"))]
    w = np.array([r["omega"] for r in C]); rel = np.array([r["reliable"] for r in C]) > 0; o = np.argsort(w)
    b.plot(w[o], np.array([r["os_mki"] for r in C])[o], color=GREY, lw=1.6, label="Orr--Sommerfeld")
    b.plot(w[rel], np.array([r["dns_mki"] for r in C])[rel], "o", mfc="none", color="k", ms=3.5, label="DNS")
    wmax = w[rel].max() * 1.1
    runs = [("Lavalle", STORE / "analysis/orr_sommerfeld/b6_rom" / CASE / "lavalle", ORANGE, "s"),
            ("Unconstrained", SC / "rom/ml_sum_hhx" / f"comb_{CASE}", RED, "v"),
            (r"Flat-exact, $\lambda_{\mathrm{lin}}=0$", SC / "rom/mlp_lumped_s0.5_L0_seed0" / f"comb_{CASE}", VIOLET, "D"),
            ("Final", SC / "rom" / FINAL.format(0) / f"comb_{CASE}", BLUE, "^")]
    for lab, d, col, mk in runs:
        M = modes(str(d))
        if M is None: print(lab, "no modes"); continue
        M = M[M[:, 0] <= wmax]
        b.plot(M[:, 0], M[:, 1], mk, color=col, ms=3.2, label=lab)
    b.set_xlim(0, wmax); b.set_ylim(bottom=0); b.set_xlabel(r"$\omega$"); b.set_ylabel(r"$-k_i$")
    legend_east(b, fontsize=6.5); panel(b, "b")
    # (c, d)
    with h5py.File(os.path.join(CRASH, CR_RUN, CR_CASE, "crash_states.h5")) as f:
        tc, xc, Hc = f["time"][:], f["x"][:], f["h"][:]
    tcr = tc[-1]
    ts, xs, Hs = rom_all(CR_RUN + "_sg", CR_CASE); tl, xl, Hl = rom_all("lavalle", CR_CASE)
    tr, xr, Hr = rom_all(CR_RUN, CR_CASE); td, xd, Hd = dns_all(CR_CASE)
    c = ax[1, 0]
    c.axhspan(*TAPER, color=GREEN, alpha=0.12, lw=0)
    c.plot(td, minh(xd, Hd), color="k", lw=1.0, label="DNS")
    c.plot(tl, minh(xl, Hl), color=ORANGE, lw=0.8, ls="--", label="Lavalle")
    c.plot(np.r_[tr, tc], np.r_[minh(xr, Hr), minh(xc, Hc)], color=RED, lw=0.8, label="No safeguard")
    c.plot(tcr, minh(xc, Hc)[-1], "x", color=RED, ms=6, mew=1.3)
    c.plot(ts, minh(xs, Hs), color=GREEN, lw=0.8, label="Safeguard")
    c.axhline(H_TRAIN_MIN, color="k", lw=0.6, ls=":")
    c.set_xlim(0, 2000); c.set_ylim(0, 0.75); c.set_xlabel(r"$t$"); c.set_ylabel(r"$\min_x h$")
    c.legend(loc="upper right", fontsize=6.5, ncol=2, columnspacing=0.8); panel(c, "c")
    d = ax[1, 1]
    m = (xc > 20) & (xc < 760); j0 = np.argmin(np.where(m, Hc[-1], np.inf)); x0 = xc[j0]
    z = (xc > x0 - 25) & (xc < x0 + 10)
    sel = np.where(tc >= tcr - 5 - 1e-9)[0][::10]
    cm = plt.get_cmap("Reds")
    for n, k in enumerate(sel):
        d.plot(xc[z], Hc[k, z], color=cm(0.3 + 0.7 * n / max(len(sel) - 1, 1)), lw=0.8,
               label=(rf"$t={tc[k]:.1f}$" if n in (0, len(sel) - 1) else None))
    d.axhline(H_TRAIN_MIN, color="k", lw=0.6, ls=":")
    d.set_xlabel(r"$x$"); d.set_ylabel(r"$h$"); d.set_ylim(0, 4.4); d.legend(loc="upper right", fontsize=6.5); panel(d, "d")
    print(f"crash at t = {tcr:.1f}, min h {minh(xc, Hc)[-1]:.3f} at x = {x0:.0f}")
    save(fig, "fig09_failure_modes")


if __name__ == "__main__":
    main()
