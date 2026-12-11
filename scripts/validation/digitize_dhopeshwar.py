"""Digitise Fig. 4 of Dhopeshwar et al. (2025, Phys. Fluids 37, 092121): their OpenFOAM DNS of Denner et al. (2018)
cases C3 (panel a, Re 45.1) and C6 (panel b, Re 77), h/h_N and u_s/u_N vs x [m].

The figure is a raster image in the PDF (1453 x 1076 RGB, FlateDecode, no predictor); decoded with zlib + numpy.
Calibration (pixel centres, measured from the frame lines and tick marks of the image):
  x: 0.22 at the left frame line, 0.28 at the right (col 134.5 -> 688.5 panel a, 866.5 -> 1423.5 panel b);
  h/h_N  (top row):    1.8 at row 47.5, 0.6 at row 394.5;
  u_s/u_N (bottom row): 2.0 at row 640.5, 0.5 at row 910.5.
Curves: "Present work" = black solid line (gray level < 110, neutral colour); per column the centre of each dark
run, steep fronts give one point per column at the run midpoint. Blue markers (Denner's experiment) are also
extracted as blob centroids, as a calibration check against the exact (vector) Denner digitisation.
Usage: python digitize_dhopeshwar.py <Dhopeshwar.pdf> [outdir]
"""
import re, sys, os, zlib
import numpy as np
from scipy import ndimage

STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
OUT = f"{STORE}/datasets/BasC/DNS/validation/dhopeshwar2025/digitized"
PANELS = {  # name: (case, quantity, col_left, col_right, row_top, row_bottom, (row_a, val_a, row_b, val_b))
    "a_h": ("C3", "h/hN", 134.5, 688.5, 4.5, 437.5, (47.5, 1.8, 394.5, 0.6)),
    "b_h": ("C6", "h/hN", 866.5, 1423.5, 4.5, 437.5, (47.5, 1.8, 394.5, 0.6)),
    "a_us": ("C3", "us/uN", 134.5, 688.5, 550.5, 983.5, (640.5, 2.0, 910.5, 0.5)),
    "b_us": ("C6", "us/uN", 866.5, 1423.5, 550.5, 983.5, (640.5, 2.0, 910.5, 0.5)),
}
LEGEND = (325, 428, 138, 436)  # rows r0:r1, cols c0:c1 of the legend box in panel a (masked)


def image(pdf, W=1453, H=1076):
    d = open(pdf, "rb").read()
    for m in re.finditer(rb"(\d+) 0 obj(.*?)stream\r?\n", d, re.S):
        hdr = m.group(2)
        if b"/Image" in hdr and f"/Width {W}".encode() in hdr and f"/Height {H}".encode() in hdr:
            s = m.end(); raw = d[s:d.find(b"endstream", s)]
            return np.frombuffer(zlib.decompress(raw), np.uint8)[:W * H * 3].reshape(H, W, 3).astype(int)
    raise SystemExit("figure image not found")


def curve(a, c0, c1, r0, r1, inset=10, legend=False):
    g = a.max(2); spread = a.max(2) - a.min(2)
    dark = (g < 110) & (spread < 40)
    m = np.zeros_like(dark); m[int(r0) + inset:int(r1) - inset, int(c0) + inset:int(c1) - inset] = True
    if legend: m[LEGEND[0]:LEGEND[1], LEGEND[2]:LEGEND[3]] = False
    dark &= m
    cols, rows = [], []
    for c in range(int(c0) + inset, int(c1) - inset):
        r = np.where(dark[:, c])[0]
        if not len(r): continue
        runs = np.split(r, np.where(np.diff(r) > 1)[0] + 1)
        big = max(runs, key=len)  # the curve; stray anti-aliasing is shorter
        cols.append(c); rows.append(big.mean())
    return np.array(cols, float), np.array(rows)


def markers(a, c0, c1, r0, r1, inset=6):
    blue = (a[..., 2] > 200) & (a[..., 0] < 80) & (a[..., 1] < 80)
    m = np.zeros_like(blue); m[int(r0) + inset:int(r1) - inset, int(c0) + inset:int(c1) - inset] = True
    lab, n = ndimage.label(blue & m)
    cm = ndimage.center_of_mass(blue, lab, range(1, n + 1)); sz = ndimage.sum(blue, lab, range(1, n + 1))
    return [(c, r, s) for (r, c), s in zip(cm, sz) if s > 40]


def main():
    pdf = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else OUT; os.makedirs(out, exist_ok=True)
    a = image(pdf); rows_out = []
    for key, (case, q, c0, c1, r0, r1, (ra, va, rb, vb)) in PANELS.items():
        X = lambda c: 0.22 + (c - c0) * 0.06 / (c1 - c0); Y = lambda r: va + (r - ra) * (vb - va) / (rb - ra)
        cc, rr = curve(a, c0, c1, r0, r1, legend=(key == "a_h"))
        rows_out += [(case, q, "Dhopeshwar", X(c), Y(r)) for c, r in zip(cc, rr)]
        mk = markers(a, c0, c1, r0, r1)
        rows_out += [(case, q, "Exp_check", X(c), Y(r)) for c, r, s in mk]
        print(f"{key}: {len(cc)} curve columns, {len(mk)} markers, y range {Y(rr).min():.3f}-{Y(rr).max():.3f}")
    fn = f"{out}/dhopeshwar2025_fig4_digitized.csv"
    with open(fn, "w") as f:
        f.write("case,quantity,source,x_m,value\n")
        for r in rows_out: f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.5f},{r[4]:.4f}\n")
    print("wrote", fn)


if __name__ == "__main__":
    main()
