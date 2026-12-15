"""Merging analysis of the two-wave (n2) periodic boxes: growth of the box mode, DNS vs ROM (01-plan / argument v4 §8.1).

A two-wave box holds two copies of the forced wave (Fourier mode 2). Merging into one wave is the growth of the box
mode (mode 1, wavenumber k/2, the subharmonic). For each run: A1 = 2|h_1|, A2 = 2|h_2| (amplitudes of h), and
  sigma_lin  growth rate of A1 while the forced wave is still small (TMIN < t < first A2 >= A2_LIN), compared with the
             temporal Orr-Sommerfeld growth at k/2 about the flat film: what the OS penalty constrains;
  sigma_sat  growth rate of A1 on the saturated forced wave (from the first A2 >= SAT_FRAC * its peak before merging,
             to the first A1 >= A1_END): the secondary (subharmonic) instability of the nonlinear wave, which nothing in
             training constrains;
  t_merge    first t with A1 >= A1_MERGE (0.3, as in the 14 Dec merge times); A1_late = mean A1 over the last 20 %.
Fits are least squares on log A1 and need at least MIN_PTS samples.

  python scripts/periodic/merging.py [--fig PNG] [--csv CSV]
Writes rom/periodic/merging.csv and (with --fig) a figure of A1(t) per box.
"""
import argparse, csv, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from periodic_compare import load_dns, load_rom, OUT  # noqa: E402
import make_cases as MC  # noqa: E402

CASES = {"Re020_Ca0_010_theta45_k0p285_n2": (20, 0.01, 45), "Re120_Ca0_010_theta45_k0p467_n2": (120, 0.01, 45),
         "Re200_Ca0_010_theta6_4_k0p496_n2": (200, 0.01, 6.4)}
FINAL, OLD, L0 = "mlp_lumped_s0.5_L10_ext22_osfull_seed{}_sg2", "mlp_lumped_s0.5_L10_ext22_seed{}_sg2", "abl22_con_flat_seed{}_sg2"
GROUPS = [("DNS", ["DNS"]), ("Lavalle", ["lavalle"]), ("Final (full band)", [FINAL.format(s) for s in range(5)]),
          ("Old band", [OLD.format(s) for s in range(5)]), ("Flat-exact only (no OS)", [L0.format(s) for s in range(3)])]
TMIN, A2_LIN, SAT_FRAC, A1_END, A1_MERGE, MIN_PTS = 15.0, 0.1, 0.8, 0.02, 0.3, 20


def modes(src, case):
    if src == "DNS":
        t, h, _, lx, _ = load_dns(case)
    else:
        r = load_rom(os.path.join(OUT, src, case))
        if r is None:
            return None
        t, h, _ = r; lx = None
    H = np.fft.rfft(h, axis=1) / h.shape[1]
    return t, 2 * np.abs(H[:, 1]), 2 * np.abs(H[:, 2])


def fit(t, a, w):
    return np.polyfit(t[w], np.log(a[w]), 1)[0] if w.sum() >= MIN_PTS else np.nan


def analyse(t, A1, A2):
    i_lin = np.nonzero(A2 >= A2_LIN)[0]; t_lin = t[i_lin[0]] if i_lin.size else t[-1]
    s_lin = fit(t, A1, (t > TMIN) & (t < t_lin))
    i_m = np.nonzero(A1 >= A1_MERGE)[0]; t_merge = t[i_m[0]] if i_m.size else np.nan
    i_e = np.nonzero(A1 >= A1_END)[0]; t_end = t[i_e[0]] if i_e.size else t[-1]
    pre = t <= t_end
    i_s = np.nonzero(pre & (A2 >= SAT_FRAC * A2[pre].max()))[0]; t_sat = t[i_s[0]] if i_s.size else np.nan
    s_sat = fit(t, A1, (t >= t_sat) & (t <= t_end)) if np.isfinite(t_sat) else np.nan
    late = t >= t[0] + 0.8 * (t[-1] - t[0])
    return dict(sigma_lin=s_lin, t_lin=t_lin, sigma_sat=s_sat, t_sat=t_sat, t_end=t_end, t_merge=t_merge,
                A1_late=A1[late].mean(), A2_sat=A2[pre].max())


def os_box(case, Re, Ca, b):
    t, h, _, lx, n = load_dns(case)
    S = MC.os_scan(Re, Ca, b)
    return MC.at(Re, Ca, b, 2 * math.pi / lx, S)[0], MC.at(Re, Ca, b, 2 * math.pi * 2 / lx, S)[0], 2 * math.pi / lx, S["kc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(OUT, "merging.csv"))
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    rows, series = [], {}
    for case, (Re, Ca, b) in CASES.items():
        g1, g2, k1, kc = os_box(case, Re, Ca, b)
        print(f"\n{case}: box mode k = {k1:.3f} (k/k_c {k1 / kc:.2f}), OS growth {g1:.4f}; forced mode OS growth {g2:.4f}")
        print(f"  {'group':25s} {'n':>2s} {'sigma_lin':>16s} {'lin/OS':>6s} {'sigma_sat':>16s} {'t_sat':>11s} {'t_merge':>13s} {'A1_late':>11s} {'A2 peak':>9s}")
        for gname, srcs in GROUPS:
            R = []
            for s in srcs:
                m = modes(s, case)
                if m is None:
                    continue
                r = analyse(*m); r.update(case=case, group=gname, run=s, os_box=g1, os_forced=g2); R.append(r); rows.append(r)
                series[(case, s)] = m
            if not R:
                continue
            f = lambda k, fmt: (f"{np.nanmean([r[k] for r in R]):{fmt}}" if len(R) == 1 else  # noqa: E731
                                f"{np.nanmin([r[k] for r in R]):{fmt}}–{np.nanmax([r[k] for r in R]):{fmt}}")
            ratio = np.array([r["sigma_lin"] for r in R]) / g1
            print(f"  {gname:25s} {len(R):2d} {f('sigma_lin', '.4f'):>16s} {np.nanmedian(ratio):6.2f} {f('sigma_sat', '.4f'):>16s} "
                  f"{f('t_sat', '.0f'):>11s} {f('t_merge', '.0f'):>13s} {f('A1_late', '.2f'):>11s} {f('A2_sat', '.2f'):>9s}")
    keys = ["case", "group", "run", "os_box", "os_forced", "sigma_lin", "t_lin", "sigma_sat", "t_sat", "t_end", "t_merge", "A1_late", "A2_sat"]
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("\nwrote", a.csv)
    if a.fig:
        figure(series, a.fig)


def figure(series, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    sty = [("DNS", ["DNS"], "#0B3C5D", 2.2), ("Lavalle", ["lavalle"], "#7A8B94", 1.6),
           ("Old band, seeds 0–4", [OLD.format(s) for s in range(5)], "#F2A541", 1.0),
           ("Final, seeds 1–4", [FINAL.format(s) for s in range(1, 5)], "#8CCFDC", 1.0),
           ("Final, seed 0", [FINAL.format(0)], "#1D7874", 2.0)]
    title = {"Re020": "Re 20, β 45°", "Re120": "Re 120, β 45°", "Re200": "Re 200, β 6.4°"}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, case in zip(axs, CASES):
        for lab, srcs, c, lw in sty:
            for j, s in enumerate(srcs):
                if (case, s) in series:
                    t, A1, _ = series[(case, s)]
                    ax.semilogy(t, A1, color=c, lw=lw, label=lab if j == 0 else None, zorder=3 if lab == "DNS" else 2)
        ax.axhline(A1_MERGE, color="#BBBBBB", lw=0.8, ls="--", zorder=0)
        ax.set_title(title[case[:5]], fontsize=12); ax.set_xlabel("t"); ax.set_ylim(1e-6, 1)
    axs[0].set_ylabel("box-mode amplitude A₁"); axs[0].text(5, A1_MERGE * 1.15, "merged", color="#888888", fontsize=10)
    axs[0].legend(fontsize=10, loc="lower right")
    fig.tight_layout(); out = os.path.abspath(out); os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
