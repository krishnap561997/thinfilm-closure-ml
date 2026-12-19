"""Re-plot the digitised Chakraborty et al. (2014) curves (from digitize_chakraborty2014.py) for a visual check
against the paper's figures 3, 11 and 12, with the delta = 10 C5 reference points marked.

Usage: python plot_chakraborty2014_digitized.py [--csv ...] [--out docs/results/figures/chakraborty2014_digitized.png]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LS = {193: "-", 3400: "--", 10000: ":"}
FRC = {0.0: "k", 0.1: "C0", 0.2: "C1", 0.3: "C2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="datasets/reference/chakraborty2014_digitized.csv")
    ap.add_argument("--out", default="docs/results/figures/chakraborty2014_digitized.png")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    for col, (fa, fb) in enumerate((("3a", "3b"), ("11a", "11b"), ("12a", "12b"))):
        for row, f in enumerate((fa, fb)):
            s = d[d.figure == f]
            for key, g in s.groupby(["gamma", "fr2", "source"], dropna=False):
                gam, fr, src = key
                if f.startswith("11"):
                    kw = dict(color=FRC[fr], lw=2.2 if src == "DNS" else 0.9,
                              label=f"Fr⁻²={fr} {src}" if row == 0 else None)
                else:
                    kw = dict(color="k", ls=LS[gam], lw=1.4, label=f"Γ={gam}" if row == 0 else None)
                ax[row, col].plot(g.x, g.y, **kw)
            if f in ("3a", "3b", "11a", "11b"):
                ax[row, col].axvline(10, color="r", lw=0.6, alpha=0.5)
            ax[row, col].set_xlabel(s.xname.iloc[0].replace("delta", "δ").replace("Fr-2", "Fr⁻²"))
            ax[row, col].set_ylabel(s.yname.iloc[0])
            ax[row, col].set_title(f"Chakraborty et al. 2014, fig. {f}")
            ax[row, col].grid(alpha=0.3)
        ax[0, col].legend(fontsize=7)
    # Table 2 c_inf on fig 11a, at the right edge
    for fr, c in ((0.0, 2.560), (0.1, 2.235), (0.2, 1.860), (0.3, 1.438)):
        ax[0, 1].plot(10.15, c, "<", color=FRC[fr], ms=6, clip_on=False)
    ax[0, 1].text(9.9, 1.15, "◀ Table 2 c∞", ha="right", fontsize=7)
    fig.suptitle("Digitised from the PDF vector paths (red line: δ = 10, the C5 reference points)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
