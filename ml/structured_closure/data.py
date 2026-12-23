"""Training data for the structured closure, from cache v2 (pipeline/cache_v2/build_cache_v2.py).

Per case: points (x, t) with X0 < x < 0.95 L (every STRIDE-th grid point) and t >= T0, holding
    h, q                          raw DNS depth-integrated fields
    h_x, q_x, h_xx, dF_x          Gaussian-filter derivatives D_G(sigma) (cache group s<sigma>);
                                  sigma = 0: second-order central finite differences of the raw fields with
                                  spacing FD_STRIDE DNS cells (0.195 h_N, close to the ROM dx 0.2), no smoothing
    S = delta_Mx_ML + delta_Tw_ML the target (the ROM adds -S to the q-equation); with target != "mxtw"
                                  all four terms, S = dMx + dTw - dPx - dDx (= -S_ML), see TARGETS
The subsampled arrays are stored once per (sigma, x0, t0, stride) in
$THINFILM_STORE/codes/ml-models/structured_closure/data/<tag>/<case>.npz and reused.

Split: ml/functional_mlp/data_config.json (development / held-out). Cases excluded on 17 Nov 2026
(docs/decisions.md) are in EXCLUDE and never loaded.
"""
import json, math, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
STORE = os.environ["THINFILM_STORE"]
CACHE = os.path.join(STORE, "codes/ml-models/cache_v2")
BASE = os.path.join(STORE, "codes/ml-models/structured_closure")
EXCLUDE = {"Re010_Ca0_001_theta90", "Re020_Ca0_001_theta6_4", "Re040_Ca0_100_theta90"}
FD_STRIDE = 4      # sigma = 0: FD spacing in DNS cells (DNS dx 0.0488, ROM dx 0.2)
FIELDS = ("h", "q", "h_x", "q_x", "h_xx", "dF_x", "S")
CD = os.path.join(STORE, "datasets/BasC/DNS/param_space/ClosureData")
# Training target (3 Dec 2026). ΔP_x and ΔD_x are read from the ClosureData files at the cache times:
#   mxtw      S = dMx + dTw                                   (default; all runs before 3 Dec)
#   all_v1    S = dMx + dTw - dPx(v1, raw SG extraction) - dDx
#   all_v2    S = dMx + dTw - dPx(v2, sigma 0.5 liquid Leibniz) - dDx
#   all_v2t   as all_v2 with dPx tapered to 0 in the near-flat film: w(a) = clip((a - A0)/(A1 - A0), 0, 1),
#             a(x) = rms over t >= t0 of h - <h>_t, 5 h_N running mean. The v2 dPx there is DNS pressure noise
#             at interface face crossings (scripts/dpx_despike/, docs/results/dpx-closure.md).
#   lumped    S = RHS_ROM(h, q) - d_t q (7 Dec 2026): the whole Lavalle residual, no term-by-term extraction.
#             d_t q from the (t, t-dt) pair of each 2D snapshot; RHS_ROM = the Python replica of the lavalle-cpp
#             q-RHS (check_momentum_budget.rom_rhs_q, mean of both states) on the ROM grid (N = 5 cells per h_N),
#             Gaussian filter LUMPED_W h_N on the ROM grid, then interpolated to the training points.
#             Equals the all_* targets up to extraction error and the ROM's own discretisation error.
#   mx, tw    S = dMx or dTw alone (12 Dec, ablation: separate models whose predictions are summed a priori; flat-film
#             exact, lam_lin 0 only, since the OS targets are for the whole closure)
TARGETS = ("mxtw", "all_v1", "all_v2", "all_v2t", "lumped", "mx", "tw")
LUMPED_W = 0.5
TAPER_A0, TAPER_A1 = 0.05, 0.10


def split(extended=False, drop=()):
    """(development, held-out). extended: development plus extra_development_cases (10 Dec, 25 cases).
    drop: development cases to leave out (e.g. the three low-We extra cases, 11 Dec)."""
    cfg = json.load(open(os.path.join(ROOT, "ml/functional_mlp/data_config.json")))
    dev = [c for c in cfg["development_cases"] + (cfg["extra_development_cases"] if extended else []) if c not in EXCLUDE and c not in drop]
    held = [c for c in cfg["heldout_cases"] if c not in EXCLUDE]
    return dev, held


def tag(sigma, x0, t0, stride):
    return f"s{sigma:g}_x{x0:g}_t{t0:g}_st{stride}".replace(".", "p")


def c0_second(sigma, dx):
    """h_xx that scipy's truncated Gaussian derivative returns for h = 1 (nonzero: -3.5e-3 at sigma 0.5 on
    the DNS grid).  The ROM uses the zero-sum operator (gauss_deriv_hN), so training removes c0 * h."""
    from scipy.ndimage import gaussian_filter1d
    return float(gaussian_filter1d(np.ones(int(20 * sigma / dx) + 50), sigma / dx, order=2, mode="nearest")[int(10 * sigma / dx) + 25] / dx ** 2)


def extra_target(case, x0=50.0, t0=300.0, stride=8, target="all_v2"):
    """-dPx - dDx on the training points of load_case (same x, t selection), cached as npz."""
    d = os.path.join(BASE, "data", "targets", target + "_" + tag(0, x0, t0, stride)); fn = os.path.join(d, f"{case}.npz")
    if os.path.exists(fn):
        return np.load(fn)["dS"]
    import h5py
    from scipy.ndimage import uniform_filter1d
    with h5py.File(os.path.join(CACHE, f"{case}.h5")) as f:
        x, t = f["x"][:], f["t"][:]
        ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
        it = np.where(t >= t0 - 1e-9)[0]
        h = f["h"][it[0]:it[-1] + 1][it - it[0]] if target == "all_v2t" else None
    with h5py.File(os.path.join(CD, f"thinfilm_closure_data_{case}.h5")) as g:
        tc = g["t"][:].ravel()
        jt = np.array([int(np.argmin(np.abs(tc - tt))) for tt in t[it]])
        assert np.allclose(tc[jt], t[it], atol=1e-6)
        rd = lambda k: g[k][:][np.ix_(ix, jt)].T.astype(np.float64)                     # (nt, nx_sub)
        dPx = rd("delta_Px_ML" if target == "all_v1" else "delta_Px_ML_v2")
        dDx = rd("delta_Dx_ML")
    if target == "all_v2t":
        dx = float(x[1] - x[0])
        a = uniform_filter1d(np.sqrt(np.mean((h - h.mean(0)) ** 2, axis=0)), int(round(5 / dx)))
        dPx = dPx * np.clip((a[ix] - TAPER_A0) / (TAPER_A1 - TAPER_A0), 0, 1)[None, :]
    dS = (-dPx - dDx).astype(np.float32)
    os.makedirs(d, exist_ok=True)
    np.savez(fn, dS=dS)
    return dS


def lumped_target(case, x0=50.0, t0=300.0, stride=8, w=LUMPED_W):
    """S = RHS_ROM - d_t q on the training points of load_case (TARGETS: lumped), cached as npz."""
    d = os.path.join(BASE, "data", "targets", f"lumped_w{w:g}_".replace(".", "p") + tag(0, x0, t0, stride))
    fn = os.path.join(d, f"{case}.npz")
    if os.path.exists(fn):
        return np.load(fn)["S"]
    import sys, h5py
    from scipy.ndimage import gaussian_filter1d
    sys.path.insert(0, os.path.join(ROOT, "pipeline/extract_closures"))
    from check_momentum_budget import restrict, rom_rhs_q, with_ghosts
    with h5py.File(os.path.join(CACHE, f"{case}.h5")) as f:
        x, t = f["x"][:], f["t"][:]
    ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
    it = np.where(t >= t0 - 1e-9)[0]
    dxd = float(x[1] - x[0]); L = float(x[-1] + 0.5 * dxd); N = int(round(L / 0.2)); dxR = L / N
    XR = (np.arange(N) + 0.5) * dxR
    S = np.empty((len(it), len(ix)), np.float32)
    with h5py.File(os.path.join(CD, f"thinfilm_closure_data_{case}.h5")) as g:
        tc = g["t"][:].ravel(); dts = g["dt"][:].ravel()
        P = {k: float(g["parameters"][k][()]) for k in ("Re", "Ca", "angle")}
        P["Lambda"] = float(g["parameters/Lambda"][()]) if "Lambda" in g["parameters"] else 3.0
        We = P["Re"] * P["Ca"]
        for n, tt in enumerate(t[it]):
            j = int(np.argmin(np.abs(tc - tt))); assert abs(tc[j] - tt) < 1e-6
            rhs, qs = 0.0, []
            for sfx in ("", "_m"):
                hR, qR, hxR = (restrict(x, g[k + sfx][:, j], N, L) for k in ("h", "q", "h_x"))
                rhs = rhs + 0.5 * rom_rhs_q(with_ghosts(hR), with_ghosts(qR), with_ghosts(np.sqrt(hR / We) * hxR), dxR, P)["total"]
                qs.append(qR)
            res = gaussian_filter1d(rhs - (qs[0] - qs[1]) / dts[j], w / dxR, mode="nearest")
            S[n] = np.interp(x[ix], XR, res)
    os.makedirs(d, exist_ok=True)
    np.savez(fn, S=S)
    return S


# Neighbourhood inputs (12 Dec 2026, docs/plans/nbr-inputs-rom-plan.md; probe nbr_probe.py): "ms" adds h_x, q_x, h_xx
# at NBR_SIGMA; "off" adds h, q at x + a for a in NBR_OFFSETS (h_N; linear interpolation between training points,
# NaN where x + a leaves the window); "both" adds both, in that order. "qxx" (12 Dec, OS B.8 extended fit) adds q_xx at the
# local sigma (cache v2, zero-sum c0 correction); "both_qxx" = q_xx + "both". Column order: q_xx, ms, offsets.
# "linqxx" (19 Dec, B3 cut-off): the q_xx column of "qxx", used only linearly, S = MLP(local inputs) + e(Re, Ca, beta) q_xx
# (model.FlatExactMLP masks q_xx out of the network).
NBR = ("none", "ms", "off", "both", "qxx", "both_qxx", "linqxx")
NBR_SIGMA = 1.0
NBR_OFFSETS = (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)


def nbr_has(nbr, part):
    """Does variant nbr contain part ("qxx", "ms" or "off")?"""
    return {"qxx": nbr in ("qxx", "both_qxx", "linqxx"), "ms": nbr in ("ms", "both", "both_qxx"),
            "off": nbr in ("off", "both", "both_qxx")}[part]


def nbr_layout(nbr, sigma=0.5):
    """(names, kinds) of the extra inputs, in column order; kind = (field, sigma or offset) as in losses.disp_general.
    sigma: width of the local derivatives (q_xx)."""
    names, kinds = [], []
    if nbr_has(nbr, "qxx"):
        names += ["q_xx"]; kinds += [("qxx", sigma)]
    if nbr_has(nbr, "ms"):
        s = f"{NBR_SIGMA:g}".replace(".", "p")
        names += [f"h_x_s{s}", f"q_x_s{s}", f"h_xx_s{s}"]; kinds += [("hx", NBR_SIGMA), ("qx", NBR_SIGMA), ("hxx", NBR_SIGMA)]
    if nbr_has(nbr, "off"):
        for a in NBR_OFFSETS:
            t = ("p" if a > 0 else "m") + f"{abs(a):g}".replace(".", "p")
            names += [f"h_{t}", f"q_{t}"]; kinds += [("h", a), ("q", a)]
    return names, kinds


def shift(F, s):
    """F(x + s) along the last axis, s in points (fractional); NaN outside."""
    i0 = int(np.floor(s)); w = s - i0
    out = np.full(F.shape, np.nan, np.float32); n = F.shape[-1]
    lo, hi = max(0, -i0), min(n, n - i0 - 1)
    out[..., lo:hi] = (1 - w) * F[..., lo + i0:hi + i0] + w * F[..., lo + i0 + 1:hi + i0 + 1]
    return out


def load_qxx(case, sigma=0.5, x0=50.0, t0=300.0, stride=8):
    """q_xx = D_G(sigma) second derivative of q (cache v2) on the load_case points, minus c0 * q (zero-sum operator,
    as h_xx in load_case); cached as npz."""
    d = os.path.join(BASE, "data", "qxx_" + tag(sigma, x0, t0, stride)); fn = os.path.join(d, f"{case}.npz")
    if os.path.exists(fn):
        return np.load(fn)["q_xx"]
    import h5py
    with h5py.File(os.path.join(CACHE, f"{case}.h5")) as f:
        x, t = f["x"][:], f["t"][:]
        ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
        it = np.where(t >= t0 - 1e-9)[0]
        rd = lambda ds: ds[it[0]:it[-1] + 1][it - it[0]][:, ix].astype(np.float64)
        q, qxx = rd(f["q"]), rd(f["s" + f"{sigma:g}".replace(".", "p")]["q_xx"])
        dx = float(x[1] - x[0])
    out = (qxx - c0_second(sigma, dx) * q).astype(np.float32)
    os.makedirs(d, exist_ok=True)
    np.savez(fn, q_xx=out)
    return out


def nbr_columns(case, d, nbr, x0=50.0, t0=300.0, stride=8, sigma=0.5):
    """Extra input columns (list of (nt, nx) arrays, order of nbr_layout) for a load_case dict d (local sigma)."""
    cols = []
    if nbr_has(nbr, "qxx"):
        cols += [load_qxx(case, sigma, x0, t0, stride)]
    if nbr_has(nbr, "ms"):
        d1 = load_case(case, NBR_SIGMA, x0, t0, stride, "mxtw")
        cols += [d1["h_x"], d1["q_x"], d1["h_xx"]]
    if nbr_has(nbr, "off"):
        dxs = float(np.median(np.diff(d["x"])))
        for a in NBR_OFFSETS:
            cols += [shift(d["h"], a / dxs), shift(d["q"], a / dxs)]
    return cols


def load_case(case, sigma=0.5, x0=50.0, t0=300.0, stride=8, target="mxtw"):
    out = dict(_load_raw(case, sigma, x0, t0, stride))
    if target == "lumped":
        out["S"] = lumped_target(case, x0, t0, stride)
    elif target in ("mx", "tw"):
        out["S"] = single_term(case, x0, t0, stride, "delta_Mx_ML" if target == "mx" else "delta_Tw_ML")
    elif target != "mxtw":
        out["S"] = (out["S"] + extra_target(case, x0, t0, stride, target)).astype(np.float32)
    dx = float(np.median(np.diff(out["x"]))) / stride
    if sigma > 0:
        out["h_xx"] = (out["h_xx"] - c0_second(sigma, dx) * out["h"]).astype(np.float32)   # zero-sum operator
    return out


def single_term(case, x0, t0, stride, name):
    """One closure term (delta_Mx_ML or delta_Tw_ML) on the load_case points (same selection as _load_raw)."""
    import h5py
    with h5py.File(os.path.join(CACHE, f"{case}.h5")) as f:
        x, t = f["x"][:], f["t"][:]
        ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
        it = np.where(t >= t0 - 1e-9)[0]
        return f[name][it[0]:it[-1] + 1][it - it[0]][:, ix].astype(np.float32)


def _load_raw(case, sigma, x0, t0, stride):
    import h5py
    d = os.path.join(BASE, "data", tag(sigma, x0, t0, stride)); fn = os.path.join(d, f"{case}.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return {k: z[k] for k in z.files}
    with h5py.File(os.path.join(CACHE, f"{case}.h5")) as f:
        x, t = f["x"][:], f["t"][:]
        ix = np.where((x > x0) & (x < x[0] + 0.95 * (x[-1] - x[0])))[0][::stride]
        it = np.where(t >= t0 - 1e-9)[0]
        rd = lambda ds: ds[it[0]:it[-1] + 1][it - it[0]][:, ix].astype(np.float32)
        if sigma > 0:
            g = f["s" + f"{sigma:g}".replace(".", "p")]
            der = dict(h_x=rd(g["h_x"]), q_x=rd(g["q_x"]), h_xx=rd(g["h_xx"]), dF_x=rd(g["dF_x"]))
        else:   # central finite differences on the full grid, then subsample (ix stays > FD_STRIDE from the ends)
            m, D_ = FD_STRIDE, FD_STRIDE * float(x[1] - x[0])
            full = lambda ds: ds[it[0]:it[-1] + 1][it - it[0]].astype(np.float64)
            d1 = lambda a: ((a[:, ix + m] - a[:, ix - m]) / (2 * D_)).astype(np.float32)
            H, Q = full(f["h"]), full(f["q"])
            der = dict(h_x=d1(H), q_x=d1(Q), h_xx=((H[:, ix + m] - 2 * H[:, ix] + H[:, ix - m]) / D_ ** 2).astype(np.float32),
                       dF_x=d1(full(f["dF"])))
        out = dict(h=rd(f["h"]), q=rd(f["q"]), S=rd(f["delta_Mx_ML"]) + rd(f["delta_Tw_ML"]), **der)
        a = f.attrs
        out.update(Re=np.float32(a["Re"]), Ca=np.float32(a["Ca"]), beta=np.float32(a["angle_rad"]),
                   x=x[ix].astype(np.float32), t=t[it].astype(np.float32))
    os.makedirs(d, exist_ok=True)
    np.savez(fn, **out)
    return out


def pfeat(Re, Ca, beta):
    """Normalised parameter features p = (ln Re, ln Ca, beta)."""
    return np.array([(math.log(Re) - math.log(60.0)), (math.log(Ca) - math.log(0.01)) / 1.5,
                     (beta - 0.8) / 0.6], np.float32)


def flat(d):
    """(nt, nx) fields -> 1D arrays; drops points with non-finite values."""
    arr = {k: d[k].ravel() for k in FIELDS}
    ok = np.ones_like(arr["h"], bool)
    for v in arr.values():
        ok &= np.isfinite(v)
    return {k: v[ok] for k, v in arr.items()}


BURST_TAG = "w0p5_x50_st8"     # pipeline/burst/build_window_targets.py output (w = LUMPED_W, x0 = 50, stride 8)


def load_burst(case, sigma=0.5, tag_=BURST_TAG, qxx=False):
    """Burst targets of one case (docs/plans/lumped-burst-plan.md, tasks 3-4): a dict of
        h, q, h_x, q_x, h_xx   (nb, nk, nx) network inputs at every profile; h_xx with the zero-sum c0 correction
        S1                     (nb, nk, nx) one-step lumped target per profile
        Y                      (nb, nx)     window target (whole burst);  wts (nb, nk) trapezoid weights, sum 1
        x, T0, tau, Re, Ca, beta
    sigma must be one of the build's SIGMAS (0.5, 0.25)."""
    z = np.load(os.path.join(BASE, "data", "burst", tag_, f"{case}.npz"))
    s = f"_s{sigma:g}".replace(".", "p")
    out = {k: z[k] for k in ("h", "q", "S1", "Y", "wts", "x", "T0", "tau", "Re", "Ca", "beta")}
    out.update(h_x=z["h_x" + s], q_x=z["q_x" + s], h_xx=z["h_xx" + s])
    dx = float(np.median(np.diff(out["x"]))) / 8
    out["h_xx"] = (out["h_xx"] - c0_second(sigma, dx) * out["h"]).astype(np.float32)
    if qxx:   # step bursts only: build_step_targets.py --qxx, same rows; zero-sum operator as load_qxx
        zq = np.load(os.path.join(BASE, "data", "burst", "step_qxx_x50_st8", f"{case}.npz"))
        assert np.array_equal(zq["tau"], z["tau"]), f"{case}: q_xx rows do not match the targets"
        out["q_xx"] = (zq["q_xx" + s] - c0_second(sigma, dx) * out["q"]).astype(np.float32)
    return out
