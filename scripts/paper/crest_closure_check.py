"""Closure term on the final solitary profile of time-marched runs: the safeguarded (_sg2) source, the weight w
the safeguard applies, and the unsafeguarded source on the same profile, against the Lavalle drag term
3/Re (h - q/h^2), at the crest and over the hump (h > 1.2).

  python crest_closure_check.py <run dir relative to rom/solitary> [...]
q is rebuilt from the travelling-wave relation q = c h + 1 - c with c from the last 100 time units of crest.csv.
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ml", "structured_closure"))
import solitary as S  # noqa: E402
from solitary_march import SOL  # noqa: E402


def kv(fn):
    return dict(l.split("=", 1) for l in open(fn).read().splitlines() if "=" in l and not l.startswith("#"))


def main():
    for rel in sys.argv[1:]:
        d = os.path.join(SOL, rel)
        inp = {k.strip(): v.strip() for k, v in kv(os.path.join(d, "input.txt")).items()}
        dx = float(inp["L"]) / int(inp["N"])
        cs = dict(l.split(None, 1) for l in open(os.path.join(d, "case.txt")).read().splitlines())
        P = S.Params(float(cs["Re"]), float(cs["Ca"]), float(cs["beta"]))
        h = np.loadtxt(os.path.join(d, "final_state.csv"), delimiter=",", skiprows=1, usecols=1)
        t, x = np.loadtxt(os.path.join(d, "crest.csv"), delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)
        w1 = t > t[-1] - 100
        c = np.polyfit(t[w1], x[w1], 1)[0]
        q = c * h + 1 - c
        model = rel.split("/")[0].rsplit("_", 1)[0]
        rom = os.path.join(S.RUNS, model, "rom")
        sg, raw = S.Closure(os.path.join(rom, "sc_flatmlp_sg2.txt")), S.Closure(os.path.join(rom, "sc_flatmlp.txt"))
        s_sg, s_raw = sg.add(h, q, dx, P), raw.add(h, q, dx, P)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(np.abs(s_raw) > 1e-14, s_sg / s_raw, np.nan)   # ~ weight where no clamp is active
        drag = 3.0 / P.Re * (h - q / h ** 2)
        i = int(np.argmax(h)); hump = h > 1.2
        ratio = lambda s: np.abs(s[hump]).max() / np.abs(drag[hump]).max()  # noqa: E731
        print(f"{rel}\n  h_max {h[i]:.3f}  c {c:.3f}  hump cells {hump.sum()}  (fade_h {sg.fade})")
        print(f"  crest: S_sg2 {s_sg[i]:+.3e}  S_raw {s_raw[i]:+.3e}  drag {drag[i]:+.3e}  S_sg2/S_raw {w[i]:.3f}")
        print(f"  hump max|S|/max|drag|: sg2 {ratio(s_sg):.3f}  raw {ratio(s_raw):.3f};  "
              f"cells with |S_sg2| < 0.05 |S_raw|: {np.mean(np.abs(s_sg[hump]) < 0.05 * np.abs(s_raw[hump])):.2f}")


if __name__ == "__main__":
    main()
