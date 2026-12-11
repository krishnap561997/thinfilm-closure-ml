"""Paper Fig. 2: DNS cases in (Re, Ca) for each inclination, by role in training.

Roles from ml/functional_mlp/data_config.json and ml/structured_closure/data.py EXCLUDE: development (15),
extra development (10; the three low-We cases dropped in the ext22 split are marked), held-out (7), excluded (3).
Long-wave neutral Reynolds number Re_c = (5/6) cot(beta) (Benjamin-Yih, Re on the mean velocity) as a vertical line.
Usage: python param_space_fig.py [out.png]
"""
import json, os, re, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "ml", "structured_closure"))
import data as D

STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
LOWWE = {"Re020_Ca0_002_theta90", "Re040_Ca0_002_theta45", "Re040_Ca0_002_theta6_4"}


def parse(c):
    m = re.match(r"Re(\d+)_Ca(\d)_(\d+)_theta(\d+)(?:_(\d+))?", c)
    return int(m.group(1)), float(f"{m.group(2)}.{m.group(3)}"), float(m.group(4) + ("." + m.group(5) if m.group(5) else ""))


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cfg = json.load(open(os.path.join(ROOT, "ml/functional_mlp/data_config.json")))
    roles = [("development", cfg["development_cases"], "o", "#2a6fdb"),
             ("extra development (25-case split)", cfg["extra_development_cases"], "s", "#e69f00"),
             ("held-out", cfg["heldout_cases"], "D", "#d55e00"),
             ("excluded", sorted(D.EXCLUDE), "x", "0.45")]
    betas = sorted({parse(c)[2] for _, cs, _, _ in roles for c in cs})
    fig, ax = plt.subplots(1, len(betas), figsize=(4 * len(betas), 3.6), sharey=True)
    for a, b in zip(ax, betas):
        for lab, cs, mk, col in roles:
            pts = [parse(c) + (c,) for c in cs if parse(c)[2] == b]
            if not pts: continue
            re_, ca = [p[0] for p in pts], [p[1] for p in pts]
            kw = dict(marker=mk, s=46, label=lab, zorder=3)
            a.scatter(re_, ca, color=col, **kw) if mk == "x" else a.scatter(re_, ca, facecolor=col, edgecolor="white", linewidth=1.5, **kw)
            for p in pts:
                if p[3] in LOWWE: a.scatter(p[0], p[1], s=150, facecolor="none", edgecolor="k", linewidth=1, zorder=4,
                                            label="dropped in 22-case split")
        rec = 5 / 6 / np.tan(np.radians(b))
        if rec > 1: a.axvline(rec, color="0.6", ls="--", lw=1); a.text(rec * 1.05, 0.1, f"$Re_c$ = {rec:.1f}", color="0.4", fontsize=8)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(4, 300); a.set_ylim(7e-4, 0.15)
        a.set_title(f"β = {b:g}°"); a.set_xlabel("Re"); a.grid(alpha=0.25, lw=0.5)
    ax[0].set_ylabel("Ca")
    h, l = [], []
    for a in ax:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = sys.argv[1] if len(sys.argv) > 1 else f"{STORE}/codes/ml-models/structured_closure/figures/param_space.png"
    os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out, dpi=150); print("wrote", out)
    for lab, cs, _, _ in roles: print(f"{lab}: {len(cs)}")


if __name__ == "__main__":
    main()
