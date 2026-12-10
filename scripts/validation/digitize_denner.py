"""Digitise Denner et al. (2018, JFM 837) figs 9-10 from the PDF's vector paths (json from pdfpaths.py).
Exp = diamond markers lying on the thin (w 0.21) experiment polyline; DNS = solid w 0.444 (C1 in fig 9: 0.333);
LD = dashed w 0.555 (fig 9 only). x in m from the inlet; h/hN, us/uN."""
import json, csv, sys, numpy as np
src, out = sys.argv[1], sys.argv[2]   # dir with fig9.json/fig10.json, output csv
cases = {('top', 0): 'A2', ('top', 1): 'B1', ('top', 2): 'B3', ('bot', 0): 'C1', ('bot', 1): 'C3', ('bot', 2): 'C6'}
cfg = {'fig9': dict(q='h/hN', ny=4, frames={'top': (136.97, 198.69), 'bot': (39.09, 100.8)},
                    xl=[(30.24, 120.94), (157.26, 247.97), (284.29, 375.0)], styles={0.444: 'DNS', 0.333: 'DNS', 0.555: 'LD'}),
       'fig10': dict(q='us/uN', ny=6, frames={'top': (138.86, 198.69), 'bot': (41.09, 100.92)},
                     xl=[(29.88, 120.58), (157.21, 247.91), (284.24, 374.94)], styles={0.444: 'DNS'})}
rows = []
for f, c in cfg.items():
    paths = [(p, np.array(p['pts'])) for p in json.load(open(f'{src}/{f}.json'))['paths']]
    for row, (ya, yb) in c['frames'].items():
        for j, (xa, xb) in enumerate(c['xl']):
            case = cases[(row, j)]; x0 = 0.18 if case == 'C1' else 0.20
            X = lambda x: x0 + (x - xa) / (xb - xa) * 0.10
            Y = lambda y: 0.5 + (y - ya) / (yb - ya) * 0.5 * (c['ny'] - 1)
            ins = [(p, P) for p, P in paths if P[:, 0].min() >= xa - 1 and P[:, 0].max() <= xb + 1 and P[:, 1].min() >= ya - 6 and P[:, 1].max() <= yb + 3]
            exl = np.vstack([P for p, P in ins if p['w'] == 0.21 and len(P) > 3] or [np.zeros((0, 2))])
            for p, P in ins:
                w, h = np.ptp(P[:, 0]), np.ptp(P[:, 1])
                if 4 <= len(P) <= 6 and 0.8 < w < 4 and 0.8 < h < 4:
                    cx, cy = P[:, 0].min() + w / 2, P[:, 1].min() + h / 2
                    if len(exl) and np.min(np.hypot(exl[:, 0] - cx, exl[:, 1] - cy)) < 0.5:
                        rows.append((case, c['q'], 'Exp', round(X(cx), 5), round(Y(cy), 4)))
                elif len(P) > 20 and p['w'] in c['styles'] and p['w'] != 0.21:
                    rows += [(case, c['q'], c['styles'][p['w']], round(X(x), 5), round(Y(y), 4)) for x, y in P]
rows.sort()
with open(out, 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['case', 'quantity', 'source', 'x_m', 'value']); w.writerows(rows)
print(len(rows), 'rows ->', out)
