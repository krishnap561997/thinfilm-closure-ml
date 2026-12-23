"""Figure 17: cost (port of scripts/structured-closure/cost_fig.py to the paper style).

(a) CPU hours per held-out broadband case, t = 0-2000: DNS, Lavalle, learned closure (double), learned with fast_mlp.
(b) Case-mean PDF distance against median CPU hours per case (bars min-max over cases), with the median DNS/ROM
    CPU-time ratio.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from style import apply, save, W1, panel, legend_east, ROOT, ORANGE, BLUE, AQUA, WITH_LINQ, LINQ, MODEL, GREY, CAND
sys.path.insert(0, str(ROOT / "scripts/structured-closure"))
import cost_table as CT  # noqa: E402
from bb_common import stats, tick, FINAL

F = FINAL.format(0) + "_sg2"
SERIES = [("DNS", None, "k"), ("Lavalle", "lavalle", ORANGE), ("Learned, double", F, BLUE),
          (r"Learned, \texttt{fast\_mlp}", F + "_fast", AQUA)]
if WITH_LINQ:   # linqxx seed 0, double precision (as its broadband runs); fast_mlp bars turn grey to keep aqua for linqxx
    SERIES[3] = SERIES[3][:2] + (GREY,)
    SERIES.append((CAND["label"] + ", double", LINQ.format(CAND["shown"]) + "_sg2", MODEL["linqxx"]["color"]))


def main():
    apply(); R = stats()
    cpu = {lab: [] for lab, _, _ in SERIES}
    for case in CT.CASES:
        d = CT.dns(case); cpu["DNS"].append(d[1] / 3600 if d else np.nan)
        for lab, name, _ in SERIES[1:]:
            r = CT.rom(name, case); cpu[lab].append(r[1] * CT.ROM_CORES / 3600 if r else np.nan)
    cpu = {k: np.array(v) for k, v in cpu.items()}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W1, 4.6), gridspec_kw=dict(hspace=0.55))
    xc = np.arange(len(CT.CASES)); w = 0.8 / len(SERIES)
    for k, (lab, _, c) in enumerate(SERIES):
        y = cpu[lab]; ok = np.isfinite(y); x = xc + (k - (len(SERIES) - 1) / 2) * w
        ax.bar(x[ok], y[ok], w * 0.9, color=c, label=lab, zorder=2)
        for xi in x[~ok]: ax.text(xi, 0.13, "n/a", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_yscale("log"); ax.set_ylim(0.1, 3e3); ax.set_xticks(xc)
    ax.set_xticklabels([tick(c) for c in CT.CASES], fontsize=7); ax.set_ylabel(r"CPU hours, $0\le t\le 2000$")
    legend_east(ax); panel(ax, "a")
    pdf = {"lavalle": "lavalle", F: "seed0", LINQ.format(CAND["shown"]) + "_sg2": f"{CAND['key']}{CAND['shown']}"}
    for lab, name, c in SERIES[1:]:
        key = pdf.get(name, "seed0")       # fast_mlp: same model in single precision; PDF distance of seed 0 (double)
        y = np.mean([R[(cs, key)]["pdf_dist"] for cs in CT.CASES])
        v = cpu[lab][np.isfinite(cpu[lab])]; med = np.median(v)
        r = cpu["DNS"] / cpu[lab]; r = np.median(r[np.isfinite(r)])
        bx.errorbar(med, y, xerr=[[med - v.min()], [v.max() - med]], fmt="o", color=c, ms=5, capsize=2,
                    label=rf"{lab} (DNS/ROM $\approx {r:.0f}$)")
    d = cpu["DNS"][np.isfinite(cpu["DNS"])]
    bx.axvspan(d.min(), d.max(), color="k", alpha=0.08, lw=0, label="DNS range")
    bx.set_xscale("log"); bx.set_xlim(0.3, 3e3); bx.set_ylim(0, 0.3)
    bx.set_xlabel("CPU hours per case (median, min--max)"); bx.set_ylabel(r"case-mean $d_{\mathrm{PDF}}(h)$")
    legend_east(bx); panel(bx, "b")
    save(fig, "fig17_cost")
    for lab, _, _ in SERIES:
        print(f"{lab:28s}", " ".join("n/a" if np.isnan(v) else f"{v:6.1f}" for v in cpu[lab]))


if __name__ == "__main__":
    main()
