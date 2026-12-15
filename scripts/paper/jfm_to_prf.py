"""Convert the JFM section files of the paper draft (v3/*.tex) to Phys. Rev. Fluids (revtex4-2) style (v4/*.tex).

Only markup changes: section references "\\S\\,\\ref" -> "Sec.~\\ref", figure/table/equation references to APS
abbreviations, JFM upright pi (\\upi) -> \\pi, JFM panel labels (\\textit{a}) -> (a). Text is unchanged, so rerun
after editing v3:   python scripts/paper/jfm_to_prf.py <paper dir>
"""
import re, sys
from pathlib import Path

P = Path(sys.argv[1] if len(sys.argv) > 1 else "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/papers/thinfilm-paper-01")
RULES = [
    (r"\\ref\{(fig:[^}]*)\}\\textit\{([a-f])\}", r"\\ref{\1}(\2)"),          # figure~\ref{x}\textit{e} -> (e)
    (r"\\ref\{(fig:[^}]*)\}\(\\textit\{([a-f])\}\)", r"\\ref{\1}(\2)"),
    (r"\\textit\{([a-f])\}", r"\1"),                                         # (\textit{a}) -> (a)
    (r"\\S\\S\\,", "Secs.~"), (r"\\S\\,", "Sec.~"), (r"\\S~", "Sec.~"),
    (r"\bfigures~\\ref", r"Figs.~\\ref"), (r"\bfigure~\\ref", r"Fig.~\\ref"),
    (r"\btable~\\ref", r"Table~\\ref"),
    (r"\bequations~", "Eqs.~"), (r"\bequation~", "Eq.~"),
    (r"\\upi\b", r"\\pi"),
    (r"\\begin\{center\}\s*\\def~\{\\hphantom\{0\}\}", r"\\begin{center}"),
]


def convert(s):
    for a, b in RULES:
        s = re.sub(a, b, s)
    return s


def main():
    (P / "v4").mkdir(exist_ok=True)
    for f in sorted((P / "v3").glob("*.tex")):
        (P / "v4" / f.name).write_text(convert(f.read_text()))
        print("v4/" + f.name)


if __name__ == "__main__":
    main()
