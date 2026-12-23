"""Table 3b: per-case broadband wave statistics, DNS / Lavalle / final model seed 0 (+ seeds 0-4 range of d_PDF), as LaTeX
rows -> docs/paper-writing/figures/table3b.tex (from broadband_stats.pkl)."""
import numpy as np
from style import FIGDIR, FKEY
from bb_common import stats, LAB, BB

F0 = f"{FKEY}0"


def main():
    R = stats(); out = []
    for c in BB.CASES:
        re, ca, b = LAB[c]
        for k, (src, name) in enumerate((("dns", "DNS"), ("lavalle", "Lavalle"), (F0, "Learned"))):
            v = R[(c, src)]
            head = (rf"\multirow{{3}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{re}, {ca:g}\\ ${b:g}^\circ$\end{{tabular}}}}" if k == 0 else "")
            d = "--" if src == "dns" else f"{v['pdf_dist']:.3f}"
            if src == F0:
                s = [R[(c, f'{FKEY}{j}')]['pdf_dist'] for j in range(5) if (c, f'{FKEY}{j}') in R]
                d += f" ({min(s):.2f}--{max(s):.2f})"
            out.append(f"{head} & {name} & {v['mean']:.3f} & {v['std']:.3f} & {v['skew']:.2f} & {v['crest_mean']:.2f} & "
                       f"{v['crest_p90']:.2f} & {v['substrate']:.3f} & {v['wavelength']:.1f} & {v['speed']:.2f} & {d} \\\\")
        out.append(r"\hline" if c != BB.CASES[-1] else "")
    (FIGDIR / "table3b.tex").write_text("\n".join(out) + "\n"); print("\n".join(out[:4]))
    m = {s: np.mean([R[(c, s)]["pdf_dist"] for c in BB.CASES]) for s in ("lavalle", F0)}
    print("case means", m)

if __name__ == "__main__":
    main()
