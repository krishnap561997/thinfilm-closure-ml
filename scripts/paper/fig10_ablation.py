"""Figure 10: a priori ablation on the 22-case split. Held-out NRMSE of S (mean over the 7 held-out cases), per row:
seed mean (marker) and range over seeds 0-2 (bar), full OS band (filled) and old forced band (open); grey dots: per-case
NRMSE (seed mean, full band), the spread over the held-out cases. Rows grouped by target (the final model and dM_x + dT_w are scored on their own target, so not directly comparable with
the lumped rows; the input, network and constraint rows all vary the lumped base), inputs, network size and
constraints (no OS penalty: one marker). From runs/<run>/metrics.json ("eval": nrmse per held-out case).
module load texlive/2023; python scripts/paper/fig10_ablation.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, BLUE, VIOLET, GREY, MXTW, FINAL, LUMPED, OLDBAND, CAND, WITH_STEPB
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [  # label, full-band run prefix, old-band run prefix, group
    (r"Final: $\Delta M_x{+}\Delta T_w$ + linear $q_{xx}$$^{\dagger}$", FINAL.replace("_seed{}", ""), None, "Target"),
    (r"$\Delta M_x{+}\Delta T_w$$^{\dagger}$", MXTW.replace("_seed{}", ""), None, "Target"),
    (r"Lumped base: $2\times64$, $(h,q,h_x,q_x,h_{xx})$", LUMPED.replace("_seed{}", ""), OLDBAND.replace("_seed{}", ""), "Target"),
    (r"Inputs $(h,h_x)$", "abl22_in_h_hx_osfull", "abl22_in_h_hx", "Inputs"),
    (r"No $h_{xx}$", "abl22_in_no_hxx_osfull", "abl22_in_no_hxx", "Inputs"),
    (r"$+\,q_{xx}$", "abl22_in_qxx_osfull", "abl22_in_qxx", "Inputs"),
    (r"$+\,q_{xx}$ + neighbourhood", "abl22_in_both_osfull", "abl22_in_both", "Inputs"),
    (r"$1\times16$", "abl22_arch_1x16_osfull", "abl22_arch_1x16", "Network"),
    (r"$2\times32$", "abl22_arch_2x32_osfull", "abl22_arch_2x32", "Network"),
    (r"$3\times128$", "abl22_arch_3x128_osfull_lr2e-3", "abl22_arch_3x128_lr2e-3", "Network"),
    (r"Flat-exact only ($\lambda_{\mathrm{lin}}=0$)", None, "abl22_con_flat", "Constraints"),
    ("No constraints", None, "abl22_con_none", "Constraints"),
]
if WITH_STEPB:   # scored on the same held-out S (2D-record, one-step d_t q) as the lumped rows
    ROWS += [(CAND["label"], CAND["run"].replace("_seed{}", ""), None, "Target")]


def nrmse(prefix, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        fn = SC / "runs" / f"{prefix}_seed{s}" / "metrics.json"
        if fn.exists():
            out.append([v["nrmse"] for v in json.load(open(fn))["eval"].values()])
    return np.array(out)   # (seeds, cases)


XMAX = [0.0]


def main():
    apply()
    fig, ax = plt.subplots(figsize=(W1, 3.4), constrained_layout=True)
    y = np.arange(len(ROWS))[::-1].astype(float)
    labels = []
    for yy, (lab, full, old, grp) in zip(y, ROWS):
        labels.append(lab)
        for pre, mfc, dy, col in ((full, BLUE, 0.13, BLUE), (old, "none", -0.13, VIOLET)):
            if pre is None: continue
            A = nrmse(pre)
            if A.size == 0: print("missing", pre); continue
            m = A.mean(1)
            ax.plot([m.min(), m.max()], [yy + dy] * 2, color=col, lw=1.2)
            ax.plot(m.mean(), yy + dy, "o", color=col, mfc=mfc, ms=4.5)
            if pre == full or (full is None and old is not None):
                ax.plot(A.mean(0), [yy] * A.shape[1], "|", color=GREY, ms=5, alpha=0.8); XMAX[0] = max(XMAX[0], A.mean(0).max())
            print(f"{lab:45s} {pre:40s} mean {m.mean():.3f} range {m.min():.3f}-{m.max():.3f}")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    for b in (y[2] - 0.5, y[6] - 0.5, y[9] - 0.5) + ((y[11] - 0.5,) if WITH_STEPB else ()):
        ax.axhline(b, color="0.85", lw=0.6)
    base = nrmse(ROWS[2][1]).mean()
    ax.axvline(base, color=BLUE, lw=0.5, ls=":")
    ax.set_xlabel(r"Held-out NRMSE of $S$"); ax.set_xlim(0, max(1.0, 1.05 * XMAX[0]))
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=BLUE, marker="o", ms=4.5), Line2D([], [], color=VIOLET, marker="o", mfc="none", ms=4.5),
               Line2D([], [], color=GREY, marker="|", ls="", ms=5)],
              ["Full band", "Forced band\nor no penalty", "Per case"], loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    ax.tick_params(axis="y", which="both", right=False)
    ax.text(1.0, -0.16, r"$^{\dagger}$NRMSE of the $\Delta M_x{+}\Delta T_w$ target; all other rows: lumped target", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    save(fig, "fig10_ablation")


if __name__ == "__main__":
    main()
