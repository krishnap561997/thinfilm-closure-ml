"""Digitise the solitary-wave curves of Chakraborty et al. (2014, JFM 745, 564-591) from the vector paths of the PDF.

The figures are vector graphics, so the curves are read exactly as drawn (no pixel picking); the only error is the
axis calibration, taken from the tick marks of each panel (about 0.1 pt, i.e. < 0.2 % of the axis range).

Panels read:
  fig 3a/3b   c(delta), h_m(delta), vertical wall, Gamma = 193 (solid), 3400 (dashed), 10000 (dotted)        DNS
  fig 11a/11b c(delta), h_m(delta), Gamma* = 193, Fr^-2 = 0, 0.1, 0.2, 0.3; thick = DNS, thin = 4-eq model
  fig 12a/12b c(Fr^-2), h_m(Fr^-2) at delta = 10, Gamma* = 3400 (solid), 193 (dashed)                     DNS

Writes a long-format CSV and prints the delta = 10 reference points (C5 of docs/paper-writing/09-model-evaluation.md)
with the matching (Re, Ca, beta) in our Nusselt scaling: Gamma = (3Re)^{2/3}/(3Ca), delta = (3Re)^{11/9} Gamma^{-1/3},
Fr^-2 = cot(beta)/(3Re), Gamma = Gamma* (sin beta)^{-1/3}. Speeds are scaled by 3<u>, so c_ours = 3 c.

Needs PyMuPDF only. Usage:
  python digitize_chakraborty2014.py PDF [--out datasets/reference/chakraborty2014_digitized.csv]
"""
import argparse
import csv
import math

import pymupdf

# page index (0-based), panel frame and tick calibration (page coordinates, y downwards):
# x: (pt0, val0, pt1, val1), y: (pt0, val0, pt1, val1)
PANELS = {
    "3a": dict(page=14, box=(112.5, 69.3, 245.6, 203.2), x=(112.5, 0, 245.6, 10), y=(203.2, 1.0, 69.3, 3.0),
               xn="delta", yn="c"),
    "3b": dict(page=14, box=(281.7, 69.3, 422.4, 203.2), x=(281.7, 0, 422.4, 10), y=(203.2, 1.0, 81.5, 6.0),
               xn="delta", yn="h_m"),
    "11a": dict(page=22, box=(109.8, 69.3, 245.4, 205.7), x=(109.8, 0, 245.4, 10), y=(205.7, 1.0, 69.3, 3.0),
                xn="delta", yn="c"),
    "11b": dict(page=22, box=(288.2, 69.3, 423.9, 205.7), x=(288.2, 0, 423.9, 10), y=(205.7, 1.0, 77.8, 4.0),
                xn="delta", yn="h_m"),
    "12a": dict(page=23, box=(86.8, 69.0, 229.9, 219.4), x=(86.8, 0, 229.9, 0.4), y=(219.4, 1.0, 69.0, 2.6),
                xn="Fr-2", yn="c"),
    "12b": dict(page=23, box=(272.5, 69.0, 415.5, 219.4), x=(272.5, 0, 415.5, 0.4), y=(219.4, 1.0, 69.0, 4.5),
                xn="Fr-2", yn="h_m"),
}


def dash_key(d):
    """Dash pattern as a tuple of the first number (rounded), '' for solid."""
    d = (d or "").strip().strip("[]").split("]")[0].split()
    return round(float(d[0]), 2) if d else 0.0


def label(panel, dash, width):
    """(Gamma or Gamma*, Fr^-2, delta, source) for a curve from its panel, dash pattern and line width."""
    if panel.startswith("3"):
        gam = {0.0: 193, 1.41: 3400, 0.7: 10000}[dash]
        return gam, 0.0, None, "DNS"
    if panel.startswith("11"):
        fr = {0.0: 0.0, 1.83: 0.1, 0.91: 0.2, 2.74: 0.3}[dash]
        return 193, fr, None, "DNS" if width > 0.6 else "4-eq model"
    gam = {0.0: 3400, 3.91: 193}[dash]
    return gam, None, 10.0, "DNS"


def lin(v, c):
    p0, v0, p1, v1 = c
    return v0 + (v - p0) * (v1 - v0) / (p1 - p0)


def read_curves(doc):
    rows = []
    for name, P in PANELS.items():
        x0, y0, x1, y1 = P["box"]
        for dr in doc[P["page"]].get_drawings():
            r = dr["rect"]
            if len(dr["items"]) < 30 or r.x0 < x0 - 2 or r.x1 > x1 + 2 or r.y0 < y0 - 2 or r.y1 > y1 + 2:
                continue
            gam, fr, delta, src = label(name, dash_key(dr.get("dashes")), dr.get("width") or 0)
            pts = []
            for it in dr["items"]:
                if it[0] in ("l", "c"):
                    for q in (it[1], it[-1]):
                        if not pts or (abs(pts[-1][0] - q.x) > 1e-6 or abs(pts[-1][1] - q.y) > 1e-6):
                            pts.append((q.x, q.y))
            for px, py in pts:
                rows.append(dict(figure=name, gamma=gam, fr2=fr, delta=delta, source=src, xname=P["xn"],
                                 x=round(lin(px, P["x"]), 5), yname=P["yn"], y=round(lin(py, P["y"]), 5)))
    return rows


def at(rows, fig, x, **sel):
    """Linear interpolation of curve (fig, sel) at abscissa x (nearest end if x is just outside)."""
    c = sorted((r["x"], r["y"]) for r in rows if r["figure"] == fig and all(r[k] == v for k, v in sel.items()))
    if not c:
        return float("nan")
    if x <= c[0][0]:
        return c[0][1]
    if x >= c[-1][0]:
        return c[-1][1]
    for (xa, ya), (xb, yb) in zip(c, c[1:]):
        if xa <= x <= xb and xb > xa:
            return ya + (x - xa) * (yb - ya) / (xb - xa)
    return float("nan")


def match(gstar, fr2, delta=10.0):
    """(Re, Ca, beta_deg) in our scaling for Gamma*, Fr^-2 and delta (fixed-point on beta)."""
    beta = math.pi / 2
    for _ in range(200):
        gam = gstar / math.sin(beta) ** (1 / 3)
        r3 = (delta * gam ** (1 / 3)) ** (9 / 11)
        beta = math.atan2(1.0, fr2 * r3) if fr2 > 0 else math.pi / 2
    gam = gstar / math.sin(beta) ** (1 / 3)
    r3 = (delta * gam ** (1 / 3)) ** (9 / 11)
    return r3 / 3, r3 ** (2 / 3) / (3 * gam), math.degrees(beta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--out", default="datasets/reference/chakraborty2014_digitized.csv")
    a = ap.parse_args()
    rows = read_curves(pymupdf.open(a.pdf))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} points to {a.out}")
    n = {}
    for r in rows:
        k = (r["figure"], r["gamma"], r["fr2"], r["source"])
        n[k] = n.get(k, 0) + 1
    for k, v in sorted(n.items(), key=str):
        print("  curve", k, v, "pts")

    print("\nchecks: c at delta = 10 vs Table 2 c_inf (DNS 2.560, 2.235, 1.860, 1.438)")
    for fr in (0.0, 0.1, 0.2, 0.3):
        print(f"  fig 11a Fr-2={fr}: DNS {at(rows, '11a', 10, fr2=fr, source='DNS'):.3f}"
              f"  model {at(rows, '11a', 10, fr2=fr, source='4-eq model'):.3f}")
    print("  fig 3 vs fig 12 at delta = 10, Fr-2 = 0 (same DNS, two figures):")
    for g in (193, 3400):
        print(f"    Gamma={g}: c {at(rows, '3a', 10, gamma=g):.3f} / {at(rows, '12a', 0, gamma=g):.3f}"
              f"   h_m {at(rows, '3b', 10, gamma=g):.3f} / {at(rows, '12b', 0, gamma=g):.3f}")

    print("\nC5 reference points at delta = 10 (DNS) and matching ROM parameters (c_ours = 3 c)")
    print(f"  {'source':8s} {'Gamma*':>6s} {'Fr-2':>5s} {'c':>6s} {'h_m':>6s} {'Re':>7s} {'Ca':>8s} {'beta':>6s}")
    for g in (193, 3400, 10000):
        print(f"  {'fig 3':8s} {g:6d} {0:5.2f} {at(rows, '3a', 10, gamma=g):6.3f} {at(rows, '3b', 10, gamma=g):6.3f}"
              + " %7.2f %8.5f %6.1f" % match(g, 0.0))
    for g in (193, 3400):
        for fr in (0.02, 0.05, 0.1, 0.2, 0.3):
            print(f"  {'fig 12':8s} {g:6d} {fr:5.2f} {at(rows, '12a', fr, gamma=g):6.3f} "
                  f"{at(rows, '12b', fr, gamma=g):6.3f}" + " %7.2f %8.5f %6.1f" % match(g, fr))


if __name__ == "__main__":
    main()
