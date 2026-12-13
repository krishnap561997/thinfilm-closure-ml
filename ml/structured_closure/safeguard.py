"""Safeguard for the flat-film-exact MLP in the ROM (19 Nov): clamp the network inputs to the training range and
taper S to zero in near-dry film (rom/lavalle-cpp FlatMLPClosure keys clip_<v>, taper_h).

A closure name ending in "_sg" (e.g. mlp_s0.5_L10_seed0_sg) means the run without the suffix plus this safeguard;
broadband.py and rom_tests.py accept such names.

    python ml/structured_closure/safeguard.py ranges --sigma 0.5     # print (and cache) the training ranges
    python ml/structured_closure/safeguard.py config RUN             # write runs/RUN/rom/sc_flatmlp_sg.txt

Ranges: 0.01 and 99.99 percentiles over the development cases (data.load_case, every 7th point; 0.1-99.9 clamped
~0.1% of cells on the oracle case, inside the data) of h, dq = q - h^3,
h_x, q_x, h_xx (zero-sum D_G(sigma), as the ROM). Taper: smoothstep from h 0.15 to 0.25, set from the DNS minima of
the held-out cases (0.18-0.29), not tuned on the test runs.

Neighbourhood inputs (train.py --nbr, 12 Dec): the sigma2 derivatives get clip_h_x_s<t>, clip_q_x_s<t>, clip_h_xx_s<t>
from their own training ranges; the offset h, q are clamped with clip_h and clip_dq (the same quantities as the local
h, q). The taper and the _sg2 envelope / fade stay on the local (h, q).

"_sg2" (9 Dec) adds an in-distribution fade (FlatMLPClosure keys env_h, env_qlo, env_qhi, env_dq, fade_h): S fades to
zero where (h, q) leaves the training envelope q_lo(h) <= q <= q_hi(h) (0.1 / 99.9 percentiles of q in h bins of 0.1
with >= 100 points, fade width 0.5 in q) or h exceeds the clip_h top (fade over 0.25). The per-input clamp alone maps
a thick backflowing pool (h 2.9, q -3) to the data corner (h 2.73, q - h^3 -14.6), where the network pushes backward
(drain-out crash, explainer §8.6); with the fade such cells get plain Lavalle.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import data as D  # noqa: E402

SUFFIX = "_sg"
SUFFIXES = ("_sg2", "_sg")
ENV_BIN, ENV_MIN_N, ENV_PCT, ENV_DQ, FADE_H = 0.1, 100, (0.1, 99.9), 0.5, 0.25
VARS = ["h", "dq", "h_x", "q_x", "h_xx"]
PCT = (0.01, 99.99)
TAPER = (0.15, 0.25)


def sg_suffix(name):
    return next((x for x in SUFFIXES if name.endswith(x)), "")


def base_run(name):
    x = sg_suffix(name)
    return name[:-len(x)] if x else name


def _cache(stem, sigma, cases):
    """Cache file of a range/envelope; the default development split keeps the original name, any other case list
    (e.g. the extended split, 10 Dec) gets _n<count>_<hash>."""
    fn = f"{stem}_s{sigma:g}".replace(".", "p", 1)
    dev = D.split()[0]
    if cases is not None and sorted(cases) != sorted(dev):
        import hashlib
        fn += f"_n{len(cases)}_" + hashlib.md5(",".join(sorted(cases)).encode()).hexdigest()[:8]
    else:
        cases = dev
    return os.path.join(D.BASE, "data", fn + ".json"), cases


def envelope(sigma, cases=None):
    """Nodes h and the q envelope (q_lo, q_hi) of the training data, cached next to the clip ranges."""
    fn, dev = _cache("q_envelope", sigma, cases)
    if os.path.exists(fn):
        return json.load(open(fn))
    H, Q = [], []
    for c in dev:
        d = D.load_case(c, sigma=sigma)
        H.append(d["h"].ravel()[::7].astype(float)); Q.append(d["q"].ravel()[::7].astype(float))
    h, q = np.concatenate(H), np.concatenate(Q)
    out = {"h": [], "qlo": [], "qhi": [], "n": []}
    for a in np.arange(0.0, h.max(), ENV_BIN):
        m = (h >= a) & (h < a + ENV_BIN)
        if m.sum() >= ENV_MIN_N:
            lo, hi = np.percentile(q[m], ENV_PCT)
            out["h"].append(round(float(a + ENV_BIN / 2), 6)); out["qlo"].append(float(lo)); out["qhi"].append(float(hi))
            out["n"].append(int(m.sum()))
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(out, open(fn, "w"), indent=1)
    return out


def ranges(sigma, cases=None):
    fn, dev = _cache("clip_ranges", sigma, cases)
    if os.path.exists(fn):
        return json.load(open(fn))
    cols = {k: [] for k in VARS}
    for c in dev:
        d = D.load_case(c, sigma=sigma)
        h, q = d["h"].ravel()[::7].astype(float), d["q"].ravel()[::7].astype(float)
        cols["h"].append(h); cols["dq"].append(q - h ** 3)
        for k in ("h_x", "q_x", "h_xx"): cols[k].append(d[k].ravel()[::7].astype(float))
    out = {k: [float(v) for v in np.nanpercentile(np.concatenate(cols[k]), PCT)] for k in VARS}
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(out, open(fn, "w"), indent=1)
    return out


def qxx_range(sigma, cases=None):
    """Training range (PCT percentiles) of q_xx (data.load_qxx, zero-sum, local sigma) over the run's training cases."""
    fn, dev = _cache("clip_qxx", sigma, cases)
    if os.path.exists(fn):
        return json.load(open(fn))
    v = np.concatenate([D.load_qxx(c, sigma).ravel()[::7].astype(float) for c in dev])
    out = [float(x) for x in np.nanpercentile(v, PCT)]
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(out, open(fn, "w"), indent=1)
    return out


def config(run):
    """Safeguarded ROM config for a flat-MLP run (export_mlp output plus clip_/taper_h keys; for "_sg2" also the
    in-distribution fade keys)."""
    from export_mlp import export_mlp
    v2 = sg_suffix(run) == "_sg2"
    run = base_run(run)
    cf = export_mlp(run)
    txt = open(cf).read()
    sigma = float([l for l in txt.splitlines() if l.startswith("sigma")][0].split("=")[1])
    cj = os.path.join(D.BASE, "runs", run, "config.json")     # ranges and envelope from the run's own training cases
    cases = json.load(open(cj)).get("train_cases") if os.path.exists(cj) else None
    R = ranges(sigma, cases)
    out = os.path.join(os.path.dirname(cf), "sc_flatmlp_sg2.txt" if v2 else "sc_flatmlp_sg.txt")
    body = (txt.rstrip("\n") + "\n# safeguard (safeguard.py): training-range clamp and thin-film taper\n"
            + "".join(f"clip_{k} = {R[k][0]:.6g} {R[k][1]:.6g}\n" for k in VARS) + f"taper_h = {TAPER[0]:g} {TAPER[1]:g}\n")
    nbr = json.load(open(cj)).get("nbr", "none") if os.path.exists(cj) else "none"
    if nbr in ("ms", "both"):     # neighbourhood inputs: the sigma2 derivatives get their own training ranges
        R2, t = ranges(D.NBR_SIGMA, cases), f"{D.NBR_SIGMA:g}".replace(".", "p")
        body += "".join(f"clip_{k}_s{t} = {R2[k][0]:.6g} {R2[k][1]:.6g}\n" for k in ("h_x", "q_x", "h_xx"))
    if D.nbr_has(nbr, "qxx"):   # q_xx (12 Dec): clamp to its own training range at the local sigma
        Q = qxx_range(sigma, cases)
        body += f"clip_q_xx = {Q[0]:.6g} {Q[1]:.6g}\n"
    if nbr in ("off", "both"):
        body += "# offset inputs h(x + a), q(x + a): clamped with clip_h and clip_dq, as the local h, q (FlatMLPClosure)\n"
    if v2:
        E = envelope(sigma, cases); f = lambda v: " ".join(f"{x:.6g}" for x in v)
        body += ("# in-distribution fade (_sg2): q envelope of the training data in h bins, fade above the clip_h top\n"
                 f"env_h = {f(E['h'])}\nenv_qlo = {f(E['qlo'])}\nenv_qhi = {f(E['qhi'])}\nenv_dq = {ENV_DQ:g}\n"
                 f"fade_h = {R['h'][1]:.6g} {R['h'][1] + FADE_H:.6g}\n")
    open(out, "w").write(body)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "ranges":
        s = float(sys.argv[sys.argv.index("--sigma") + 1]) if "--sigma" in sys.argv else 0.5
        for k, v in ranges(s, D.split(extended="--extended" in sys.argv)[0]).items(): print(f"{k:5s} {v[0]:.4g} {v[1]:.4g}")
    elif sys.argv[1] == "envelope":
        s = float(sys.argv[sys.argv.index("--sigma") + 1]) if "--sigma" in sys.argv else 0.5
        E = envelope(s, D.split(extended="--extended" in sys.argv)[0])
        for h, lo, hi, n in zip(E["h"], E["qlo"], E["qhi"], E["n"]): print(f"h {h:5.2f}  q [{lo:7.3f}, {hi:7.3f}]  n {n}")
    elif sys.argv[1] == "config":
        for r in sys.argv[2:]: print(config(r))
