"""Digitise the scanned Liu & Gollub papers (docs/plans/liu1994solitary.pdf, liu1993measurements.pdf).
The PDFs are page scans (JBIG2 / CCITT), so: render pages at 300 dpi with ghostscript (`module load ghostscript/9.22`),
calibrate each panel by its axis frame (frame edges = axis limits; frames found from row/column sums of dark pixels
inside a rough box, then fixed below), and
  profiles : extract the single h/h0(x) curve column by column (largest connected run of dark pixels; mean, min, max)
             for 1994 figs 3a-c (1.5 Hz), 6 (3 Hz), 7a-c (4.5 Hz), 8 (7 Hz); R = 29, beta 6.4 deg, W = 35;
  grid     : write a crop with a calibrated grid overlaid, for reading markers by eye (liu_gollub_read_values.py).
Usage:
  python liu_gollub_raster.py render <workdir>                 # ghostscript renders r300_<paper>_<page>.png
  python liu_gollub_raster.py profiles <workdir> <out.csv>
  python liu_gollub_raster.py grid <workdir> <panel> <dx> <dy> [scale]
"""
import sys, os, subprocess, csv
import numpy as np
from PIL import Image, ImageDraw
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PDF = {'94': os.path.join(REPO, 'docs/plans/liu1994solitary.pdf'), '93': os.path.join(REPO, 'docs/plans/liu1993measurements.pdf')}
# panel: (paper, pdf page, frame [x0, y0, x1, y1] in 300-dpi px, axis limits (xmin, xmax, ymin, ymax))
PANELS = {
    'fig2': ('94', 4, [1455, 96, 2077, 693], (10, 40, 0, 20)),
    'fig3a': ('94', 5, [360, 113, 1056, 382], (45, 95, 0.7, 1.6)), 'fig3b': ('94', 5, [365, 463, 1060, 734], (85, 135, 0.7, 1.6)),
    'fig3c': ('94', 5, [367, 816, 1062, 1087], (120, 170, 0.7, 1.6)),
    'fig6': ('94', 6, [338, 106, 1029, 375], (120, 170, 0.6, 1.4)), 'fig8': ('94', 6, [1429, 109, 2120, 378], (55, 105, 0.6, 1.2)),
    'fig7a': ('94', 6, [340, 1635, 1031, 1904], (45, 95, 0.5, 1.2)), 'fig7b': ('94', 6, [342, 1982, 1033, 2250], (85, 135, 0.6, 1.2)),
    'fig7c': ('94', 6, [344, 2330, 1036, 2597], (120, 170, 0.5, 1.2)), 'fig9': ('94', 6, [1438, 2193, 2133, 2607], (0, 12, 1.5, 2.3)),
    'fig4_1993': ('93', 12, [594, 1197, 1432, 1801], (10, 25, 0, 12)),
    'fig14a_1993': ('93', 23, [556, 252, 1475, 814], (0, 0.3, -2, 6)), 'fig14b_1993': ('93', 23, [561, 1041, 1478, 1603], (0, 0.3, 1.8, 2.1))}
PROFILES = {'fig3a': (1.5, 'a'), 'fig3b': (1.5, 'b'), 'fig3c': (1.5, 'c'), 'fig6': (3, ''), 'fig7a': (4.5, 'a'), 'fig7b': (4.5, 'b'),
            'fig7c': (4.5, 'c'), 'fig8': (7, '')}
png = lambda wd, p, pg: os.path.join(wd, f'r300_{p}_{pg}.png')

def render(wd):
    os.makedirs(wd, exist_ok=True)
    for p, pg in sorted({(v[0], v[1]) for v in PANELS.values()}):
        subprocess.run(['gs', '-q', '-dNOPAUSE', '-dBATCH', '-sDEVICE=pnggray', '-r300', f'-dFirstPage={pg}', f'-dLastPage={pg}',
                        f'-sOutputFile={png(wd, p, pg)}', PDF[p]], check=True)

def profiles(wd, out, m=18):
    rows = []
    for k, (f, pan) in PROFILES.items():
        p, pg, (x0, y0, x1, y1), (xmin, xmax, ymin, ymax) = PANELS[k]
        a = np.array(Image.open(png(wd, p, pg))) < 128
        Y = lambda y: ymax - (y - y0) / (y1 - y0) * (ymax - ymin)
        pts = []
        for X in range(x0 + m, x1 - m):
            col = np.where(a[y0 + m:y1 - m, X])[0] + y0 + m
            if pan and X > x1 - 60: col = col[col > y0 + 60]          # panel label box, top right
            if len(col) == 0: continue
            g = max(np.split(col, np.where(np.diff(col) > 3)[0] + 1), key=len)
            pts.append((xmin + (X - x0) / (x1 - x0) * (xmax - xmin), Y(g.mean()), Y(g.max()), Y(g.min())))
        pts = np.array(pts); x = pts[:, 0]
        gl, gr = np.r_[np.inf, np.diff(x)], np.r_[np.diff(x), np.inf]
        pts = pts[np.minimum(gl, gr) <= 0.15]                         # drop isolated tick-mark hits
        segs = [s for s in np.split(pts, np.where(np.diff(pts[:, 0]) > 0.5)[0] + 1) if len(s) >= 15]
        rows += [(k, f, pan, round(r[0], 3), round(r[1], 4), round(r[2], 4), round(r[3], 4)) for s in segs for r in s]
    with open(out, 'w', newline='') as fo:
        w = csv.writer(fo); w.writerow(['figure', 'f_Hz', 'panel', 'x_cm', 'h_over_h0', 'h_lo', 'h_hi']); w.writerows(rows)
    print(len(rows), 'points ->', out)

def grid(wd, k, dx, dy, sc=2.0, m=30):
    p, pg, (x0, y0, x1, y1), (xmin, xmax, ymin, ymax) = PANELS[k]
    im = Image.open(png(wd, p, pg)).convert('RGB').crop((x0 - m, y0 - m, x1 + m, y1 + m)); dr = ImageDraw.Draw(im)
    X = lambda v: m + (v - xmin) / (xmax - xmin) * (x1 - x0); Y = lambda v: m + (ymax - v) / (ymax - ymin) * (y1 - y0)
    for i, v in enumerate(np.arange(xmin, xmax + 1e-9, dx)): dr.line([(X(v), m), (X(v), m + y1 - y0)], fill=(255, 0, 0) if i % 2 == 0 else (255, 170, 170))
    for i, v in enumerate(np.arange(ymin, ymax + 1e-9, dy)): dr.line([(m, Y(v)), (m + x1 - x0, Y(v))], fill=(0, 0, 255) if i % 5 == 0 else (170, 170, 255))
    o = os.path.join(wd, f'{k}_grid.png'); im.resize((int(im.width * sc), int(im.height * sc))).save(o); print('wrote', o)

if __name__ == '__main__':
    cmd, wd = sys.argv[1], sys.argv[2]
    if cmd == 'render': render(wd)
    elif cmd == 'profiles': profiles(wd, sys.argv[3])
    elif cmd == 'grid': grid(wd, sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), *(float(s) for s in sys.argv[6:7]))
