"""Side figures (not in the paper): the 3x128 whole-band model against the final 2x64 model in the periodic boxes.

cmp3x128_metrics:  seed-mean of the per-seed box medians of the seven periodic metrics (08-evaluation-metrics.md),
                   one panel per subset (validation, test, extrapolation); error bars = sd over seeds.
cmp3x128_perbox:   per single-wave box, seed-mean error of 3x128 against the final model, (a) growth, (b) e_h;
                   below the diagonal = 3x128 better.
cmp3x128_profiles: saturated crest-aligned, time-averaged h and q over one box (the four Figure 12 boxes):
                   DNS, final model seed 0, 3x128 seed 0.
cmp3x128_merging:  two-wave boxes: (a) sigma_sat ratio ROM / DNS, (b) merging time per seed (DNS line; 'none' drawn
                   at the end of the run with an up arrow).

Data: structured_closure/paper/scores/{periodic_boxes,merging}.csv (scripts/paper/score_controlled.py) and the ROM
runs under rom/periodic/. Final model: all 5 seeds, as in summary.md; 3x128: seeds 0-2 (trained at lr 2e-3).
    module load texlive/2023; python scripts/paper/cmp_3x128_vs_final.py
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, ROOT, LUMPED, panel, legend_east, BLUE, RED  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts/periodic"))
import periodic_compare as PC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from fig12_periodic import BOXES  # noqa: E402

BIG = "abl22_arch_3x128_osfull_lr2e-3_seed{}"
FAM = {"final": dict(runs=[LUMPED.format(k) + "_sg2" for k in range(5)], label="Final, $2\\times64$", color=BLUE,
                     ls="-", marker="^"),
       "big": dict(runs=[BIG.format(k) + "_sg2" for k in range(3)], label="$3\\times128$", color=RED,
                   ls=(0, (5, 1.5)), marker="o")}
METRICS = [("g_err", "growth", "median"), ("g_err", "growth max", "max"), ("hmax_err", "crest", "median"),
           ("hmin_err", "trough", "median"), ("e_h", "$e_h$", "median"), ("e_q", "$e_q$", "median"),
           ("c_err", "speed", "median")]
SUBSETS = [("validation", "validation (selection)"), ("test", "test"), ("extrap", "extrapolation")]
SCORES = SC / "paper/scores"
P = pd.read_csv(SCORES / "periodic_boxes.csv")


def metrics():
    fig, axes = plt.subplots(3, 1, figsize=(W1, 5.4), sharex=True)
    x = np.arange(len(METRICS)); w = 0.36
    for ax, (sub, title) in zip(axes, SUBSETS):
        for j, (key, f) in enumerate(FAM.items()):
            per = np.array([[getattr(P[(P.closure == r) & (P.subset == sub)][col], how)() for col, _, how in METRICS]
                            for r in f["runs"]])
            ax.bar(x + (j - 0.5) * w, per.mean(0), w, yerr=per.std(0, ddof=1), color=f["color"], alpha=0.85,
                   capsize=2, error_kw=dict(lw=0.7), label=f"{f['label']} ({len(f['runs'])} seeds)")
        ax.set_ylabel("relative error"); ax.set_title(title, fontsize=9, loc="right")
    axes[-1].set_xticks(x, [m[1] for m in METRICS])
    axes[0].legend(loc="upper left", frameon=False, ncol=2)
    for ax in axes: ax.set_ylim(0, 1.25 * ax.get_ylim()[1])
    for ax, s in zip(axes, "abc"): panel(ax, s)
    fig.tight_layout(); save(fig, "cmp3x128_metrics")


def perbox():
    single = P[~P.case.str.endswith("_n2")]
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.6))
    mk = {"validation": ("o", "k", "validation"), "test": ("s", "none", "test"), "extrap": ("D", "none", "extrapolation")}
    for ax, (col, lab), s in zip(axes, [("g_err", "growth error"), ("e_h", "$e_h$")], "ab"):
        a = single[single.closure.isin(FAM["final"]["runs"])].groupby(["case", "subset"])[col].mean()
        b = single[single.closure.isin(FAM["big"]["runs"])].groupby(["case", "subset"])[col].mean()
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna().reset_index()
        for sub, (m, fc, name) in mk.items():
            q = j[j.subset == sub]
            ax.scatter(q.a, q.b, marker=m, facecolors=fc, edgecolors="k", s=18, lw=0.8,
                       label=f"{name} ({(q.b < q.a).sum()}/{len(q)} below)")
        hi = 1.08 * max(j.a.max(), j.b.max())
        ax.plot([0, hi], [0, hi], color="0.6", lw=0.8); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"final, {lab}"); ax.set_ylabel(f"$3\\times128$, {lab}")
        ax.legend(loc="upper left" if s == "a" else "lower right", frameon=False, fontsize=7, handletextpad=0.2)
        panel(ax, s)
    fig.tight_layout(); save(fig, "cmp3x128_perbox")


def profiles():
    fig, axes = plt.subplots(len(BOXES), 2, figsize=(W1, 1.45 * len(BOXES)), sharex=True)
    xs = (np.arange(PC.NP) + 0.5) / PC.NP
    for row, (case, title) in enumerate(BOXES):
        t, h, q, lx, n = PC.load_dns(case); D = PC.stats(case, t, h, q, lx, n)
        for c, (f, lab) in enumerate([("hprof", "$\\bar h$"), ("qprof", "$\\bar q$")]):
            ax = axes[row, c]; ax.plot(xs, D[f], "k-", lw=1.4, label="DNS")
            for fam in FAM.values():
                R = PC.load_rom(os.path.join(PC.OUT, fam["runs"][0], case))
                if R is None: continue
                S = PC.stats(case, *R, lx, n)
                ax.plot(xs, S[f], color=fam["color"], ls=fam["ls"], lw=1.1, label=fam["label"] + " (seed 0)")
            ax.set_ylabel(lab)
            if c == 0: ax.set_title(title, fontsize=7.5, loc="left")
    for ax in axes[-1]: ax.set_xlabel("$x / L$ (crest at 0.5)")
    legend_east(axes[0, 1], fontsize=7)
    fig.tight_layout(); save(fig, "cmp3x128_profiles")


def merging():
    M = pd.read_csv(SCORES / "merging.csv")
    cases = list(dict.fromkeys(M.case))
    names = [c.split("_k")[0].replace("_Ca0_010_theta", r" $\beta$").replace("Re0", "Re").replace("6_4", "6.4")
             for c in cases]
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.4))
    for j, (key, f) in enumerate(FAM.items()):
        s = M[M.closure.isin(f["runs"])]
        for i, c in enumerate(cases):
            v = s[s.case == c]; xo = i + (j - 0.5) * 0.3
            axes[0].scatter(np.full(len(v), xo), v.sat_ratio, color=f["color"], marker=f["marker"], s=14,
                            label=f["label"] if i == 0 else None)
            tm = v.t_merge.to_numpy(float); te = v.t_end.to_numpy(float); none = ~np.isfinite(tm)
            axes[1].scatter(np.full((~none).sum(), xo), tm[~none], color=f["color"], marker=f["marker"], s=14,
                            label=f["label"] if i == 0 else None)
            axes[1].scatter(np.full(none.sum(), xo), te[none], color=f["color"], marker=r"$\uparrow$", s=60)
    d = M.drop_duplicates("case").set_index("case")
    for i, c in enumerate(cases):
        tm = d.t_merge_dns[c]
        axes[1].plot([i - 0.35, i + 0.35], [tm if np.isfinite(tm) else d.t_end_dns[c]] * 2, "k-", lw=1.4,
                     label="DNS" if i == 0 else None)
        if not np.isfinite(tm): axes[1].scatter([i + 0.3], [d.t_end_dns[c]], color="k", marker=r"$\uparrow$", s=60)
    axes[0].axhline(1, color="k", lw=1.0, label="DNS")
    axes[0].set_ylabel("$\\sigma_{\\mathrm{sat}}$, ROM / DNS"); axes[1].set_ylabel("$t_{\\mathrm{merge}}$")
    for ax, s in zip(axes, "ab"):
        ax.set_xticks(range(len(cases)), names, fontsize=7); panel(ax, s)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    axes[1].text(0.02, 0.98, "$\\uparrow$: not merged by the end of the run", transform=axes[1].transAxes,
                 ha="left", va="top", fontsize=6.5)
    axes[1].set_ylim(top=780)
    fig.tight_layout(); save(fig, "cmp3x128_merging")


if __name__ == "__main__":
    apply()
    metrics(); perbox(); profiles(); merging()
