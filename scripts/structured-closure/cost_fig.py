"""Cost figure for the paper: DNS vs ROM CPU time on the held-out broadband cases, and accuracy against cost.

(a) CPU hours per case (log scale): DNS, Lavalle, learned closure in double precision, learned closure with fast_mlp.
(b) Broadband case-mean PDF distance against the median ROM CPU hours per case (bars: min-max over cases),
    labelled with the median DNS/ROM CPU-time ratio.
Timings come from cost_table.py (DNS run_*.out, ROM run.log, ROM on 4 cores); PDF distances from the broadband CSVs
(broadband_table.py). Only cases finished to t = 2000 enter the PDF mean.
Usage: python scripts/structured-closure/cost_fig.py [--final NAME] [--out PNG]
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cost_table as CT  # noqa: E402
import broadband_table as BT  # noqa: E402

NAVY, GRAY, LTEAL, TEAL = "#0B3C5D", "#7A8B94", "#8CCFDC", "#1D7874"
LABEL = {"Re020_Ca0_010_theta45": "Re 20\nβ 45°", "Re040_Ca0_040_theta45": "Re 40\nβ 45°",
         "Re080_Ca0_005_theta6_4": "Re 80\nβ 6.4°", "Re080_Ca0_010_theta90": "Re 80\nβ 90°",
         "Re120_Ca0_010_theta45": "Re 120\nβ 45°", "Re120_Ca0_020_theta90": "Re 120\nβ 90°",
         "Re200_Ca0_010_theta6_4": "Re 200\nβ 6.4°"}


def style():
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="mlp_lumped_s0.5_L10_ext22_osfull_seed0_sg2")
    ap.add_argument("--out", default=os.path.join(CT.B, "..", "..", "figures", "cost.png"))
    a = ap.parse_args(); style()
    series = [("DNS", None, NAVY), ("Lavalle", "lavalle", GRAY),
              ("Learned, double", a.final, LTEAL), ("Learned, fast_mlp", a.final + "_fast", TEAL)]
    cpu = {lab: [] for lab, _, _ in series}            # CPU hours per case (nan if missing)
    for case in CT.CASES:
        d = CT.dns(case); cpu["DNS"].append(d[1] / 3600 if d else np.nan)
        for lab, name, _ in series[1:]:
            r = CT.rom(name, case); cpu[lab].append(r[1] * CT.ROM_CORES / 3600 if r else np.nan)
    cpu = {k: np.array(v) for k, v in cpu.items()}

    best = BT.load_rows()
    def pdf_mean(name):
        v = [float(best[(c, name)]["pdf_dist"]) for c in CT.CASES
             if (c, name) in best and BT.status(name, c, best[(c, name)]["t_last"]) == "ok"]
        return np.mean(v), len(v)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1.9, 1]))
    xc = np.arange(len(CT.CASES)); w = 0.2
    for k, (lab, _, c) in enumerate(series):
        x = xc + (k - 1.5) * w; y = cpu[lab]; ok = np.isfinite(y)
        ax.bar(x[ok], y[ok], w * 0.9, color=c, label=lab, zorder=2)
        for xi in x[~ok]:
            ax.text(xi, 0.15, "n/a", ha="center", va="bottom", fontsize=9, color="#444444", rotation=90)
    ax.set_yscale("log"); ax.set_ylim(0.1, 3e3)
    ax.set_xticks(xc); ax.set_xticklabels([LABEL[c] for c in CT.CASES], fontsize=11)
    ax.set_ylabel("CPU hours, t = 0–2000"); ax.grid(axis="y", color="#E5E5E5", lw=0.8, zorder=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=11)
    ax.set_title("(a)", loc="left", fontsize=12)

    for lab, name, c in series[1:]:
        y, n = pdf_mean(name); v = cpu[lab][np.isfinite(cpu[lab])]
        ratio = cpu["DNS"] / cpu[lab]; ratio = np.median(ratio[np.isfinite(ratio)])
        med = np.median(v)
        bx.errorbar(med, y, xerr=[[med - v.min()], [v.max() - med]], fmt="o", color=c, ms=10, mec="white",
                    mew=1, elinewidth=2, capsize=0, zorder=3)
        off, ha, va = {"lavalle": ((0, 12), "center", "bottom"), a.final: ((10, -14), "left", "top")}.get(
            name, ((0, 14), "center", "bottom"))
        bx.annotate(f"{lab}\nDNS/ROM ≈ {ratio:.0f}", (med, y), xytext=off, textcoords="offset points",
                    ha=ha, va=va, fontsize=10, color="#222222")
    d = cpu["DNS"][np.isfinite(cpu["DNS"])]
    bx.axvspan(d.min(), d.max(), color=NAVY, alpha=0.08, lw=0, zorder=0)
    bx.text(np.sqrt(d.min() * d.max()), 0.012, "DNS", ha="center", va="bottom", color=NAVY, fontsize=11)
    bx.set_xscale("log"); bx.set_xlim(0.3, 3e3); bx.set_ylim(0, 0.3)
    bx.set_xlabel("CPU hours per case (median, min–max)"); bx.set_ylabel("Broadband PDF distance (case mean)")
    bx.grid(color="#E5E5E5", lw=0.8, zorder=0); bx.set_title("(b)", loc="left", fontsize=12)

    fig.tight_layout()
    out = os.path.abspath(a.out); os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out); print("wrote", out)
    for lab, _, _ in series:
        print(f"{lab:18s} CPU h per case: " + " ".join("  n/a" if np.isnan(v) else f"{v:6.1f}" for v in cpu[lab]))


if __name__ == "__main__":
    main()
