"""Steady one-hump solitary waves of the ROM (Lavalle + flat-film-exact MLP closure), computed as Chakraborty et al.
(2014) compute theirs: travelling-wave equations in the frame xi = x - c t on a periodic domain, crest pinned at L/2,
h = 1 at the domain end, c an eigenvalue, the domain lengthened until c and h_m no longer change.
C2 and C5 of docs/paper-writing/09-model-evaluation.md.

Model (continuum form of rom/lavalle-cpp; the augmented capillary term of the ROM reduces exactly to h h_xxx/We on a
travelling wave once r is steady):
    h_t + q_x = 0
    q_t + d_x[q^2/h + P(h)] = (3/Re)(h - q/h^2) + h h_xxx/We + (2/Re) q_xx + A(h, q)
    P(h) = cos(b) h^2/(2 F2) + 2 Lambda^2 h^5/225,  F2 = Re sin(b)/3,  Lambda = 3,  We = Re Ca
A is what FlatMLPClosure::add_source (src/closures/structured_closure.cpp) adds to rhs_q:
    A = -scale w [N(h, q, h_x, q_x, h_xx) - N(h, h^3, 0, 0, 0)]
with the zero-sum Gaussian derivatives gauss_deriv_hN (sigma in h_N; periodic here), and, for a _sg2 config, the same
clamps, thin-film taper, q envelope and h fade as the C++ (w = 1 without a safeguard). Evaluated in double precision
(the ROM runs used fast_mlp = 1 for seeds 3-4 only; the difference is ~1e-6) and without the C++'s n0 lookup table.

Travelling wave: q = c h + K. Unknowns h_0..h_{N-1}, c, K; equations: momentum residual at every cell,
h_0 = 1, h_{N/2+1} = h_{N/2-1}. Lavalle derivatives by 4th-order central differences on the periodic grid.
Newton with a sparse Jacobian by coloured finite differences (residual i depends on h_j for |i - j| <= w).

Continuation: Lavalle wave at L0 = fac * 2 pi / k_max (Lavalle's temporal dispersion relation) from a cosine guess;
homotopy s: A -> s A from 0 to 1 at L0 for a closure; then L grows by --grow (a flat stretch is inserted at the domain
end) until |dc|/c and |dh_m|/h_m < --tolL over one step, or L > --Lmax.

Speeds: our c is scaled by u_N, Chakraborty's by 3 u_N, so c_C = c / 3.
References: C2, Chakraborty Table 2 c_inf(Fr^-2) (cubic and linear interpolation; their spread is the uncertainty);
C5, the digitised delta = 10 DNS points (datasets/reference/chakraborty2014_digitized.csv).

Usage:
  python solitary.py --model lavalle --set c2
  python solitary.py --model abl22_tgt_mxtw_osfull_seed2 --sg sg2 --set all
  python solitary.py --model lavalle --point 80 0.01 90
Writes $THINFILM_STORE/codes/ml-models/structured_closure/paper/scores/solitary/<model>[_<sg>].csv (+ profiles .npz).
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
RUNS = os.path.join(STORE, "codes/ml-models/structured_closure/runs")
OUT = os.path.join(STORE, "codes/ml-models/structured_closure/paper/scores/solitary")
DIGI = os.path.join(ROOT, "datasets/reference/chakraborty2014_digitized.csv")
LAMBDA = 3.0

# C2 cases (09-model-evaluation.md section 3): (Re, Ca, beta_deg)
C2 = [(10, 0.01, 45), (20, 0.01, 45), (40, 0.002, 45), (40, 0.04, 45), (80, 0.005, 6.4), (80, 0.01, 90),
      (120, 0.01, 45), (120, 0.02, 90), (200, 0.01, 6.4), (250, 0.01, 45)]
# C5 points: (Gamma*, Fr^-2) at delta = 10
C5 = [(193, 0.0), (193, 0.02), (193, 0.05), (193, 0.1), (193, 0.2), (193, 0.3), (3400, 0.0), (10000, 0.0)]
TABLE2 = ([0.0, 0.1, 0.2, 0.3, 0.4], [2.560, 2.235, 1.860, 1.438, 1.0])   # Chakraborty Table 2 (DNS) + threshold


# ------------------------------------------------------------------------------------------------- parameters
class Params:
    def __init__(self, Re, Ca, beta_deg):
        self.Re, self.Ca, self.beta = float(Re), float(Ca), float(beta_deg)
        self.theta = math.radians(self.beta)
        self.We = self.Re * self.Ca
        self.F2 = self.Re * math.sin(self.theta) / 3.0
        self.cosb = math.cos(self.theta)
        self.cotb = self.cosb / math.sin(self.theta)
        self.Gamma = (3 * self.Re) ** (2 / 3) / (3 * self.Ca)
        self.delta = 3 * self.Re * (3 * self.Ca) ** (1 / 3)
        self.Fr2 = self.cotb / (3 * self.Re)

    def P(self, h):
        return self.cosb * h * h / (2 * self.F2) + 2 * LAMBDA ** 2 * h ** 5 / 225.0

    def dPdh(self, h):
        return self.cosb * h / self.F2 + 2 * LAMBDA ** 2 * h ** 4 / 45.0


def match(gstar, fr2, delta=10.0):
    """(Re, Ca, beta_deg) for Gamma*, Fr^-2 and delta (as scripts/paper/digitize_chakraborty2014.py)."""
    beta = math.pi / 2
    for _ in range(200):
        gam = gstar / math.sin(beta) ** (1 / 3)
        r3 = (delta * gam ** (1 / 3)) ** (9 / 11)
        beta = math.atan2(1.0, fr2 * r3) if fr2 > 0 else math.pi / 2
    gam = gstar / math.sin(beta) ** (1 / 3)
    r3 = (delta * gam ** (1 / 3)) ** (9 / 11)
    return r3 / 3, r3 ** (2 / 3) / (3 * gam), math.degrees(beta)


def lavalle_kmax(P):
    """Wavenumbers of maximum growth and cut-off of Lavalle's linearised model about the Nusselt film."""
    Fh, Fq = -1.0 + P.dPdh(1.0), 2.0
    ks = np.linspace(1e-3, 4.0, 4000)
    g = np.empty_like(ks)
    for i, k in enumerate(ks):
        w = np.roots([-1j, 1j * Fq * k + 3 / P.Re + 2 * k * k / P.Re, 1j * k * k * Fh - 9 * k / P.Re + 1j * k ** 4 / P.We])
        g[i] = w.imag.max()
    pos = ks[g > 0]
    return ks[np.argmax(g)], (pos.max() if pos.size else float("nan"))


# ------------------------------------------------------------------------------------------------- closure
class MLP:
    """Reader and double-precision evaluator of the ROM's MLP text format (rom/lavalle-cpp/src/ml/ml_closure.cpp)."""

    def __init__(self, fn):
        t = open(fn).read().split()
        i, self.layers = 0, []
        while i < len(t):
            k = t[i]; i += 1
            if k == "targets": i += 1
            elif k == "inputs":
                n = int(t[i]); self.names = t[i + 1:i + 1 + n]; i += 1 + n
            elif k in ("x_mean", "x_std"):
                v = np.array(t[i:i + len(self.names)], float); i += len(self.names)
                setattr(self, "xm" if k == "x_mean" else "xs", v)
            elif k == "y_mean": self.ym = float(t[i]); i += 1
            elif k == "y_std": self.ys = float(t[i]); i += 1
            elif k == "layers": i += 1
            elif k == "W":
                r, c = int(t[i]), int(t[i + 1]); W = np.array(t[i + 2:i + 2 + r * c], float).reshape(r, c); i += 2 + r * c
            elif k == "b":
                r = int(t[i]); self.layers.append((W, np.array(t[i + 1:i + 1 + r], float))); i += 1 + r
            else:
                raise ValueError(f"MLP {fn}: unexpected token {k}")
        bad = [n for n in self.names if n not in ("h", "q", "h_x", "q_x", "h_xx", "q_xx", "Re", "Ca", "angle")]
        if bad:
            raise ValueError(f"MLP {fn}: unsupported inputs {bad} (neighbourhood inputs are not implemented here)")

    def __call__(self, cols):
        Z = (np.stack([cols[n] for n in self.names], 1) - self.xm) / self.xs
        for W, b in self.layers[:-1]:
            Z = np.tanh(Z @ W.T + b)
        W, b = self.layers[-1]
        return (Z @ W.T + b)[:, 0] * self.ys + self.ym


def gauss_kernel(sigma, dx, m):
    s = sigma / dx; s2 = s * s; r = int(4.0 * s + 0.5)
    j = np.arange(-r, r + 1, dtype=float)
    phi = np.exp(-0.5 * j * j / s2); phi /= phi.sum()
    c = [1.0] + [0.0] * m
    for _ in range(m):
        nc = [0.0] * (m + 1)
        for k in range(m + 1):
            if k + 1 <= m: nc[k] += (k + 1) * c[k + 1]
            if k >= 1: nc[k] += -c[k - 1] / s2
        c = nc
    K = sum(c[k] * j ** k for k in range(m + 1)) * phi * dx ** (-m)
    return K, phi, r


def conv(f, K, r):
    """o_i = sum_j K_j f_{i-j}, periodic."""
    o = np.zeros_like(f)
    for jj in range(-r, r + 1):
        o += K[jj + r] * np.roll(f, jj)
    return o


def gderiv(f, sigma, dx, m):
    """gauss_deriv_hN of the ROM (zero-sum Gaussian derivative), periodic."""
    K, phi, r = gauss_kernel(sigma, dx, m)
    o = conv(f, K, r)
    return o if m == 0 else o - K.sum() * conv(f, phi, r)


def read_kv(fn):
    kv = {}
    for line in open(fn):
        line = line.split("#")[0].strip()
        if "=" in line:
            k, v = line.split("=", 1); kv[k.strip()] = v.strip()
    return kv


class Closure:
    """FlatMLPClosure::add_source in numpy (plain and safeguarded paths)."""

    def __init__(self, cfg):
        kv = read_kv(cfg)
        self.cfg, self.mlp = cfg, MLP(kv["flat_mlp"])
        self.sigma = float(kv.get("sigma", 0.5))
        self.flat = int(kv.get("flat_subtract", 1)) != 0
        self.scale = float(kv.get("scale", 1.0))
        if "sigma2" in kv:
            raise ValueError("neighbourhood inputs (sigma2) not implemented")
        f2 = lambda k: tuple(float(x) for x in kv[k].split()) if k in kv else None
        self.clip = {n: f2("clip_" + n) for n in ("h", "dq", "h_x", "q_x", "h_xx", "q_xx")}
        self.lin_c = f2("lin_qxx_poly")   # LINQXX: S += e(Re, Ca, theta) q_xx (structured_closure.cpp)
        self.taper, self.fade = f2("taper_h"), f2("fade_h")
        self.env = None
        if "env_h" in kv:
            self.env = (np.array(f2("env_h")), np.array(f2("env_qlo")), np.array(f2("env_qhi")), float(kv["env_dq"]))
        self.safeguarded = any(self.clip[n] is not None for n in ("h", "dq", "h_x", "q_x", "h_xx")) or self.taper or self.fade or self.env is not None
        self.r = gauss_kernel(self.sigma, 0.2, 2)[2]   # updated per dx in radius()

    def radius(self, dx):
        return gauss_kernel(self.sigma, dx, 2)[2]

    def _N(self, h, q, hx, qx, hxx, P, qxx=None):
        n = h.size
        return self.mlp(dict(h=h, q=q, h_x=hx, q_x=qx, h_xx=hxx, q_xx=np.zeros(n) if qxx is None else qxx,
                             Re=np.full(n, P.Re), Ca=np.full(n, P.Ca), angle=np.full(n, P.theta)))

    def lin_e(self, P):
        """LINQXX coefficient e = sum_j c_j phi_j(p), p = (ln(Re/60), ln(Ca/0.01)/1.5, (theta - 0.8)/0.6)."""
        if self.lin_c is None:
            return 0.0
        p1, p2, p3 = math.log(P.Re / 60.0), math.log(P.Ca / 0.01) / 1.5, (P.theta - 0.8) / 0.6
        ph = (1.0, p1, p2, p3, p1 * p1, p2 * p2, p3 * p3, p1 * p2, p1 * p3, p2 * p3)
        return sum(c * f for c, f in zip(self.lin_c, ph))

    def add(self, h, q, dx, P, info=None):
        hx, qx, hxx = gderiv(h, self.sigma, dx, 1), gderiv(q, self.sigma, dx, 1), gderiv(h, self.sigma, dx, 2)
        z = np.zeros_like(h)
        qxx = gderiv(q, self.sigma, dx, 2) if (self.lin_c is not None or "q_xx" in self.mlp.names) else z
        e = self.lin_e(P)
        if not self.safeguarded:
            n0 = self._N(h, h ** 3, z, z, z, P) if self.flat else 0.0
            if info is not None:
                info["w"] = np.ones_like(h)
            return -self.scale * (self._N(h, q, hx, qx, hxx, P, qxx) - n0 + e * qxx)
        cl = lambda k, v: np.clip(v, *self.clip[k]) if self.clip[k] is not None else v
        hc = cl("h", h); qc = hc ** 3 + cl("dq", q - h ** 3)
        qxxc = cl("q_xx", qxx)
        S = self._N(hc, qc, cl("h_x", hx), cl("q_x", qx), cl("h_xx", hxx), P, qxxc)
        n0 = self._N(hc, hc ** 3, z, z, z, P) if self.flat else 0.0
        ss = lambda s: (lambda t: t * t * (3 - 2 * t))(np.clip(s, 0.0, 1.0))
        w = np.ones_like(h)
        if self.taper:
            w *= ss((h - self.taper[0]) / (self.taper[1] - self.taper[0]))
        if self.fade:
            w *= ss((self.fade[1] - h) / (self.fade[1] - self.fade[0]))
        if self.env is not None:
            eh, lo, hi, dq = self.env
            d = np.maximum.reduce([np.zeros_like(h), np.interp(h, eh, lo) - q, q - np.interp(h, eh, hi)])
            w *= ss(1.0 - d / dq)
        if info is not None:
            info["w_min"] = float(w.min()); info["w"] = w
        return -self.scale * w * (S - n0 + e * qxxc)


# ------------------------------------------------------------------------------------------------- residual
def d1(f, dx): return (-np.roll(f, -2) + 8 * np.roll(f, -1) - 8 * np.roll(f, 1) + np.roll(f, 2)) / (12 * dx)
def d2(f, dx): return (-np.roll(f, -2) + 16 * np.roll(f, -1) - 30 * f + 16 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx * dx)
def d3(f, dx):
    return (-np.roll(f, -3) + 8 * np.roll(f, -2) - 13 * np.roll(f, -1) + 13 * np.roll(f, 1) - 8 * np.roll(f, 2)
            + np.roll(f, 3)) / (8 * dx ** 3)


def rhs_q(h, q, dx, P, clo, s=1.0):
    """q_t of the model (lab frame)."""
    r = (-d1(q * q / h + P.P(h), dx) + 3.0 / P.Re * (h - q / (h * h)) + h * d3(h, dx) / P.We + 2.0 / P.Re * d2(q, dx))
    if clo is not None and s != 0.0:
        r += s * clo.add(h, q, dx, P)
    return r


def march(h, q, dx, P, clo, tmax, log=print):
    """Explicit RK4 in the lab frame until the wave is saturated (crest height and speed steady to 1e-3 over 20 time
    units) or tmax. Returns h, q, crest speed."""
    th = np.linspace(0, math.pi, 2001)
    s3 = np.max(np.abs(-2 * np.sin(3 * th) + 16 * np.sin(2 * th) - 26 * np.sin(th))) / 8 / dx ** 3
    s2 = 16.0 / 3.0 / dx ** 2
    N = h.size; xs = np.arange(N) * dx; L = N * dx

    def crest(hh):
        i = int(np.argmax(hh)); a, b, cc = hh[i - 1], hh[i], hh[(i + 1) % N]
        den = a - 2 * b + cc
        return (i + (0.5 * (a - cc) / den if den != 0 else 0.0)) * dx

    def f(h, q):
        return -d1(q, dx), rhs_q(h, q, dx, P, clo)
    t, last, hist = 0.0, None, []
    while t < tmax:
        dtf = lambda hh: 0.25 * min(2.8 / (hh.max() / P.We * s3 + 2.0 / P.Re * s2), dx / (3.0 * max(1.0, hh.max() ** 2)))
        dt = dtf(h)
        nsub = max(1, min(200, int(L / (4.0 * 3.0 * max(1.0, h.max() ** 2)) / dt)))  # crest moves < L/4 per sample
        for _ in range(nsub):
            dt = dtf(h)  # per step: a steepening wave must not outrun the capillary limit
            k1 = f(h, q); k2 = f(h + 0.5 * dt * k1[0], q + 0.5 * dt * k1[1])
            k3 = f(h + 0.5 * dt * k2[0], q + 0.5 * dt * k2[1]); k4 = f(h + dt * k3[0], q + dt * k3[1])
            h = h + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); q = q + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            t += dt
        if not np.all(np.isfinite(h)) or h.min() <= 0:
            return None, None, float("nan")
        xc = crest(h)
        if hist:  # unwrap: the crest moves far less than L between samples
            xc = hist[-1][1] + (xc - hist[-1][1] % L) % L
        hist.append((t, xc, h.max()))
        if len(hist) > 2 and hist[-1][0] - hist[0][0] > 40:
            old = [r for r in hist if r[0] <= t - 20][-1]
            prev = [r for r in hist if r[0] <= hist[-2][0] - 20]
            if prev:
                dxc = hist[-1][1] - old[1]; dxp = hist[-2][1] - prev[-1][1]
                cn, cp = dxc / (t - old[0]), dxp / (hist[-2][0] - prev[-1][0])
                if abs(cn - cp) < 1e-3 * cn and abs(hist[-1][2] - old[2]) < 1e-3 * hist[-1][2] and h.max() - h.min() > 0.05:
                    return h, q, cn
    return h, q, float("nan")


def residual(X, N, dx, P, clo, s=1.0, h0t=1.0):
    h, c, K = X[:N], X[N], X[N + 1]
    q = c * h + K
    R = (-c * d1(q, dx) + d1(q * q / h + P.P(h), dx) - 3.0 / P.Re * (h - q / (h * h))
         - h * d3(h, dx) / P.We - 2.0 / P.Re * d2(q, dx))
    if clo is not None and s != 0.0:
        R -= s * clo.add(h, q, dx, P)
    return np.concatenate([R, [h[0] - h0t, h[N // 2 + 1] - h[N // 2 - 1]]])


def jacobian(fun, X, F0, N, w):
    P = 2 * w + 1                      # N is a multiple of P (see grid()), so a colour never overlaps itself
    off = np.arange(-w, w + 1)
    rows, cols, vals = [], [], []
    for k in range(P):
        js = np.arange(k, N, P)
        dX = 1e-7 * (1.0 + np.abs(X[js]))
        Xp = X.copy(); Xp[js] += dX
        dF = fun(Xp)[:N] - F0[:N]
        rr = (js[:, None] + off[None, :]) % N
        rows.append(rr.ravel()); cols.append(np.repeat(js, P)); vals.append((dF[rr] / dX[:, None]).ravel())
    for j in (N, N + 1):               # c and K: dense columns
        e = 1e-7 * (1.0 + abs(X[j]))
        Xp = X.copy(); Xp[j] += e
        dF = (fun(Xp) - F0)[:N] / e
        rows.append(np.arange(N)); cols.append(np.full(N, j)); vals.append(dF)
    rows.append(np.array([N, N + 1, N + 1])); cols.append(np.array([0, N // 2 + 1, N // 2 - 1]))
    vals.append(np.array([1.0, 1.0, -1.0]))
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N + 2, N + 2))


def newton(fun, X, N, w, tol=1e-9, maxit=40):
    F = fun(X); nrm = np.linalg.norm(F) / math.sqrt(N)
    for it in range(maxit):
        if nrm < tol:
            return X, it, nrm
        try:
            dX = spla.splu(jacobian(fun, X, F, N, w)).solve(-F)
        except RuntimeError:
            return None, it, nrm
        lam = 1.0
        while lam >= 1 / 64:
            Xn = X + lam * dX
            if Xn[:N].min() > 0.02:
                Fn = fun(Xn); nn = np.linalg.norm(Fn) / math.sqrt(N)
                if np.isfinite(nn) and nn < (1 - 1e-4 * lam) * nrm:
                    break
            lam /= 2
        else:
            return None, it, nrm
        X, F, nrm = Xn, Fn, nn
    return (X if nrm < tol else None), maxit, nrm


def smin(fun, X, N, w, it=30):
    """Smallest singular value of the Jacobian at X by inverse iteration on J^T J (sparse LU), with the singular
    vector's grid-scale content (norm of its h-part minus its 3-point average, relative) and the location of its
    peak relative to the crest (in cells)."""
    J = jacobian(fun, X, fun(X), N, w)
    try:
        lu = spla.splu(J)
    except RuntimeError:
        return 0.0, float("nan"), 0
    v = np.random.default_rng(0).standard_normal(N + 2); v /= np.linalg.norm(v)
    for _ in range(it):
        z = lu.solve(lu.solve(v), trans="T")
        v = z / np.linalg.norm(z)
    s = 1.0 / np.linalg.norm(lu.solve(v))
    vh = v[:N]
    hf = np.linalg.norm(vh - (np.roll(vh, 1) + vh + np.roll(vh, -1)) / 3) / max(np.linalg.norm(vh), 1e-300)
    return float(s), float(hf), int(np.argmax(np.abs(vh))) - N // 2


# ------------------------------------------------------------------------------------------------- driver
def grid(L, dx, w):
    P = 2 * w + 1
    N = P * max(4, int(math.ceil(L / (dx * P))))
    N += N % 2 and P          # even N (crest at N/2)
    return N, N * dx


def summary(X, N, dx):
    h = X[:N]; hm = h.max()
    # humps = peaks of the profile smoothed over sigma = 3 (removes the front capillary ripples, wavelength ~3, which
    # can reach 2/3 of the crest height) with prominence > half the smoothed wave height; periodic
    from scipy.signal import find_peaks
    from scipy.ndimage import gaussian_filter1d
    hs = gaussian_filter1d(h, 3.0 / dx, mode="wrap")
    hr = np.roll(hs, -int(np.argmin(hs)))
    humps = int(find_peaks(np.append(hr, hr[0]), prominence=0.5 * max(hs.max() - 1.0, 1e-12))[0].size)
    return dict(c=X[N], K=X[N + 1], h_m=hm, h_min=h.min(), humps=humps)


def insert_flat(X, N, Nn):
    """Lengthen the domain: insert Nn - N cells at the domain end (between the front ripples and the back tail),
    filled by linear interpolation between the old end values; crest stays at the centre."""
    h = X[:N]; m = Nn - N
    fill = np.linspace(h[-1], h[0], m + 2)[1:-1]
    hn = np.concatenate([h, fill])
    hn = np.roll(hn, Nn // 2 - (N // 2))   # old crest at N/2 -> Nn/2
    return np.concatenate([hn, X[N:]])


def tailamp(X, N):
    """max |h - 1| over the 20 % of the box farthest from the crest (crest at N/2)."""
    m = N // 10
    return float(np.abs(np.concatenate([X[:m], X[N - m:N]]) - 1.0).max())


def lengthen(X, N, L, dx, P, clo, w, grow, Lstop, tolL=None, h0t=1.0, log=None, tag="E"):
    """Grow the domain by `grow` per step (flat stretch inserted at the domain end) until L >= Lstop, or, with tolL,
    until c and h_m change by < tolL against the state at L / 1.2 or shorter. A rejected step halves the growth
    (g - 1 -> (g - 1) / 2) down to 1 %; an accepted one restores it towards `grow`.
    Returns X, N, L, history [(L, c, h_m)], status."""
    hist = [(L, X[N], X[:N].max())]
    g = grow
    while L < Lstop:
        Nn, Ln = grid(L * g, dx, w)
        if Nn <= N:
            Nn = N + 2 * (2 * w + 1); Ln = Nn * dx
        Xs, it, nrm = newton(lambda Y: residual(Y, Nn, dx, P, clo, h0t=h0t), insert_flat(X, N, Nn), Nn, w)
        sm = summary(Xs, Nn, dx) if Xs is not None else None
        if sm is None or sm["humps"] != 1:
            why = f"Newton failed, res {nrm:.2e}" if sm is None else f"humps {sm['humps']}"
            if log: log(f"      {tag} reject L {Ln:.0f} (g {g:.3f}): {why}")
            g = 1 + (g - 1) / 2
            if g - 1 < 0.01:
                return X, N, L, hist, f"lengthening failed at L = {Ln:.0f}"
            continue
        X, N, L = Xs, Nn, Ln
        g = min(grow, 1 + 1.5 * (g - 1))
        hist.append((L, X[N], X[:N].max()))
        if log: log(f"      {tag} L {L:.0f}: c {X[N]:.4f} h_m {X[:N].max():.4f}")
        if tolL is not None:
            ref = [r for r in hist if r[0] <= L / 1.2]
            if ref:
                r = ref[-1]
                dc = abs(X[N] - r[1]) / abs(X[N]); dh = abs(X[:N].max() - r[2]) / X[:N].max()
                if dc < tolL and dh < tolL:
                    return X, N, L, hist, "converged"
    return X, N, L, hist, "Lmax reached" if tolL is not None else "ok"


def solve_point(P, clo, dx=0.2, grow=1.25, tolL=1e-3, Lmax=4000.0, fac0=4.0, facA=4.0, tmarch=3000.0, Lcont=1500.0, log=print):
    """A: Lavalle wave at L0 = fac0 * 2 pi / k_max by time-marching one localized hump (amplitude 0.5, mean 1) to a
    saturated fast solitary wave (gamma-2 family; a single mode in a short box saturates on the slow gamma-1 branch), then Newton with h_0 held
    at its marched value; R: exact rescaling to substrate 1 at (Re a^3, Ca a^2); C: continuation in (log Re, log Ca)
    to the target with h_0 = 1; D: homotopy to the closure; E: lengthen until c and h_m converge."""
    w = max(3, clo.radius(dx) if clo is not None else 3)
    km, kc = lavalle_kmax(P)
    t0 = time.time()
    fail = lambda msg, **k: dict(status=msg, k_max=km, k_c=kc, wall_s=round(time.time() - t0, 1), **k)
    # march at an easier point with the target's Gamma and beta (Re f, Ca f^(2/3), delta_0 = delta f^(11/9)),
    # then continue in (Re, Ca) to the target; fall back to smaller delta_0 if the march or Newton fails
    d0s = ([P.delta] if P.delta <= 20.0 else []) + [d for d in (15.0, 10.0, 6.0) if d < P.delta]
    X = None
    for d0 in d0s:
        f = (d0 / P.delta) ** (9 / 11)
        Pm = P if d0 == P.delta else Params(P.Re * f, P.Ca * f ** (2 / 3), P.beta)
        lam = 2 * math.pi / lavalle_kmax(Pm)[0]
        N, L = grid(fac0 * lam, dx, w)
        # march on a coarse grid (explicit capillary step ~ dx^3), then interpolate onto the Newton grid
        Nm = int(round(L / max(dx, min(0.5, lam / 40)))); dxm = L / Nm
        xm = np.arange(Nm) * dxm
        bump = np.exp(-((xm - 0.5 * L) / (0.125 * lam)) ** 2)
        hm_ = 1 + 0.5 * (bump - bump.mean())
        hm_, qm_, cm = march(hm_, hm_ ** 3, dxm, Pm, None, tmarch)
        if hm_ is None or not np.isfinite(cm):
            log(f"    A: delta_0 {Pm.delta:.2f}: time march did not saturate"); continue
        x = np.arange(N) * dx
        per = lambda f_: np.interp(x, np.append(xm, L), np.append(f_, f_[0]))
        h, q = per(hm_), per(qm_)
        sh = N // 2 - int(np.argmax(h))
        h, q = np.roll(h, sh), np.roll(q, sh)
        a = float(h[0])
        X, it, nrm = newton(lambda Y: residual(Y, N, dx, Pm, None, h0t=a),
                            np.concatenate([h, [cm, float(np.mean(q - cm * h))]]), N, w)
        if X is not None:
            break
        log(f"    A: delta_0 {Pm.delta:.2f}: Newton failed on the marched wave (march c {cm:.3f}, h_m {hm_.max():.3f})")
    if X is None:
        return fail("no start: march/Newton failed at every delta_0", L=L)
    a = float(X[0])
    log(f"    A: Re {Pm.Re:.3f} Ca {Pm.Ca:.5f} (delta {Pm.delta:.2f}), L0 {L:.1f} (2pi/k_max {lam:.1f}), march c {cm:.4f} h_m {hm_.max():.3f}; "
        f"Newton c {X[N]:.4f} h_m {X[:N].max():.3f} h_0 {a:.3f}")
    # exact rescaling (x, h ~ h_N, q ~ h_N^3): a solution with substrate a at (Re, Ca, beta) is a solution with
    # substrate 1 at (Re a^3, Ca a^2, beta), with x' = x/a, c' = c/a^2, K' = K/a^3
    Ps = Params(Pm.Re * a ** 3, Pm.Ca * a ** 2, P.beta)
    Lo = L / a
    No, L = grid(Lo, dx, w)
    xo = np.arange(N) * dx / a
    hs = np.interp(np.arange(No) * dx, np.append(xo, Lo), np.append(X[:N], X[0]) / a)
    hs = np.roll(hs, No // 2 - int(np.argmax(hs)))
    Xs0 = np.concatenate([hs, [X[N] / a ** 2, X[N + 1] / a ** 3]])
    N = No
    X, it, nrm = newton(lambda Y: residual(Y, N, dx, Ps, None, h0t=1.0), Xs0, N, w)
    if X is None:
        return fail(f"Newton failed on the rescaled wave (res {nrm:.2e})", L=L)
    log(f"    R: rescaled start Re {Ps.Re:.3f} Ca {Ps.Ca:.5f} (delta {Ps.delta:.2f}), L {L:.1f}: "
        f"c {X[N]:.4f} h_m {X[:N].max():.3f}")
    # natural continuation in (log Re, log Ca) to the target, h_0 = 1 held, box kept >= facA * 2 pi / k_max
    lr0, lc0, lr1, lc1 = math.log(Ps.Re), math.log(Ps.Ca), math.log(P.Re), math.log(P.Ca)
    t, dt, nstep = 0.0, 0.1, 0
    while t < 1.0:
        tn = min(1.0, t + dt)
        Pt = Params(math.exp(lr0 + tn * (lr1 - lr0)), math.exp(lc0 + tn * (lc1 - lc0)), P.beta)
        Lneed = facA * 2 * math.pi / lavalle_kmax(Pt)[0]
        Xt, Nt = X, N
        if Lneed > L:
            Nt, _ = grid(Lneed, dx, w)
            Xt = insert_flat(X, N, Nt)
        Xn, it, nrm = newton(lambda Y: residual(Y, Nt, dx, Pt, None, h0t=1.0), Xt, Nt, w)
        sm = summary(Xn, Nt, dx) if Xn is not None else None
        jump = sm is not None and (abs(sm["c"] - X[N]) > 0.05 * abs(X[N]) or abs(sm["h_m"] - X[:N].max()) > 0.05 * X[:N].max())
        if sm is not None and sm["humps"] == 1 and sm["h_m"] - sm["h_min"] > 0.02 and not jump:
            X, N, L, t = Xn, Nt, Nt * dx, tn
            dt = min(0.25, dt * 1.5); nstep += 1
            sv = smin(lambda Y: residual(Y, N, dx, Pt, None, h0t=1.0), X, N, w)
            log(f"      C t {t:.3f}: Re {Pt.Re:.3f} Ca {Pt.Ca:.5f} L {L:.1f}  c {X[N]:.4f} h_m {X[:N].max():.3f}"
                f"  smin {sv[0]:.3e} hf {sv[1]:.2f} at {sv[2]:+d}")
            # keep the wave isolated: lengthen while |h - 1| in the 20 % of the box farthest from the crest > 1e-3,
            # box capped at Lcont (an over-long box has a weakly damped tail mode: smin ~ 1e-4 at L ~ 4000, Newton
            # stalls); E converges c, h_m in L at the target
            while tailamp(X, N) > 1e-3 and L < min(Lmax, Lcont):
                X, N, L, _, st = lengthen(X, N, L, dx, Pt, None, w, grow, L * 1.01, log=log, tag="C-len")
                if st.startswith("lengthening failed"):
                    return fail(f"C: {st} at t = {t:.3f}", L=L)
        else:
            why = f"Newton failed, res {nrm:.2e}" if Xn is None else f"humps {sm['humps']}, range {sm['h_m'] - sm['h_min']:.3f}, c {sm['c']:.4f}, h_m {sm['h_m']:.3f}"
            log(f"      C reject t {tn:.3f}: {why}")
            dt /= 2
            if dt < 1e-3:
                sv = smin(lambda Y: residual(Y, Nt, dx, Pt, None, h0t=1.0), Xt, Nt, w)
                log(f"      C stall: last X at trial t {tn:.4f}: smin {sv[0]:.3e} hf {sv[1]:.2f} at {sv[2]:+d}")
                return fail(f"C: (Re, Ca) continuation failed at t = {t:.3f}", L=L)
    log(f"    C: L {L:.1f}, Lavalle at target ({nstep} steps): c {X[N]:.4f} h_m {X[:N].max():.3f}")
    if clo is not None:
        s, ds = 0.0, 0.25

        def dlog(tag, Xd, sd):
            fn = lambda Y: residual(Y, N, dx, P, clo, sd)
            sv = smin(fn, Xd, N, w)
            A = clo.add(Xd[:N], Xd[N] * Xd[:N] + Xd[N + 1], dx, P)
            ia = int(np.argmax(np.abs(A)))
            log(f"      D {tag} s {sd:.4f}: c {Xd[N]:.4f} h_m {Xd[:N].max():.3f}  smin {sv[0]:.3e} hf {sv[1]:.2f} at {sv[2]:+d}"
                f"  max|A| {np.abs(A[ia]):.3e} at {ia - N // 2:+d} (h {Xd[ia]:.3f})")
        while s < 1.0:
            st_ = min(1.0, s + ds)
            Xs, it, nrm = newton(lambda Y: residual(Y, N, dx, P, clo, st_), X, N, w)
            sm = summary(Xs, N, dx) if Xs is not None else None
            if sm is not None and sm["humps"] == 1:
                X, s = Xs, st_; ds = min(0.5, ds * 1.5)
                dlog("ok", X, s)
            else:
                why = f"Newton failed after {it} its, res {nrm:.2e}" if sm is None else f"humps {sm['humps']}, c {sm['c']:.4f}, h_m {sm['h_m']:.3f}"
                log(f"      D reject s {st_:.4f}: {why}")
                ds /= 2
                if ds < 1 / 1024:
                    dlog("stall (last accepted X, trial s)", X, st_)
                    return fail(f"D: homotopy failed at s = {s:.3f}", L=L)
        log(f"    D: closure on: c {X[N]:.4f} h_m {X[:N].max():.3f}")
    X, N, L, hist, status = lengthen(X, N, L, dx, P, clo, w, grow, Lmax, tolL=tolL, log=log)
    out = summary(X, N, dx)
    info = {}
    if clo is not None:
        clo.add(X[:N], X[N] * X[:N] + X[N + 1], dx, P, info)
    out.update(status=status, L=L, N=N, dx=dx, k_max=km, k_c=kc, nL=len(hist), wall_s=round(time.time() - t0, 1),
               dc_last=(abs(hist[-1][1] - hist[-2][1]) / abs(hist[-1][1]) if len(hist) > 1 else float("nan")),
               res=float(np.linalg.norm(residual(X, N, dx, P, clo)) / math.sqrt(N)), **info)
    hp = X[:N]
    if out["status"] in ("converged", "Lmax reached") and (X[N] < 3.0 or 1.0 - hp.min() > hp.max() - 1.0):
        out["status"] = "slow branch (c < 3 or trough deeper than crest)"
    out["profile"] = X[:N].copy()
    return out


def c5_refs():
    """delta = 10 DNS (c, h_m) for the C5 points from the digitised curves."""
    rows = list(csv.DictReader(open(DIGI)))

    def at(fig, x, gamma):
        pts = sorted((float(r["x"]), float(r["y"])) for r in rows
                     if r["figure"] == fig and r["source"] == "DNS" and int(float(r["gamma"])) == gamma)
        xs, ys = np.array(pts).T
        return float(np.interp(x, xs, ys))
    ref = {}
    for g, fr in C5:
        ref[(g, fr)] = (at("3a", 10.0, g), at("3b", 10.0, g)) if fr == 0 else (at("12a", fr, g), at("12b", fr, g))
    return ref


def c2_ref(fr2):
    from scipy.interpolate import CubicSpline
    x, y = TABLE2
    cub, lin = float(CubicSpline(x, y)(fr2)), float(np.interp(fr2, x, y))
    return cub, abs(cub - lin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lavalle", help="'lavalle' or a run name under runs/")
    ap.add_argument("--sg", default="sg2", choices=["sg2", "none"], help="safeguarded (_sg2) or plain ROM config")
    ap.add_argument("--set", default="all", choices=["c2", "c5", "all"])
    ap.add_argument("--point", nargs=3, type=float, metavar=("RE", "CA", "BETA"), help="one point instead of a set")
    ap.add_argument("--dx", type=float, default=0.2)
    ap.add_argument("--grow", type=float, default=1.25)
    ap.add_argument("--tolL", type=float, default=1e-3)
    ap.add_argument("--Lmax", type=float, default=4000.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    clo = None
    if a.model != "lavalle":
        cfg = os.path.join(RUNS, a.model, "rom", "sc_flatmlp_sg2.txt" if a.sg == "sg2" else "sc_flatmlp.txt")
        clo = Closure(cfg)
    tag = a.model + ("" if a.model == "lavalle" else f"_{a.sg}")
    pts = []
    if a.point:
        pts.append(("point", None, None, *a.point))
    else:
        if a.set in ("c2", "all"):
            pts += [("c2", None, None, *p) for p in C2]
        if a.set in ("c5", "all"):
            pts += [("c5", g, fr, *match(g, fr)) for g, fr in C5]
    refs = c5_refs() if any(p[0] == "c5" for p in pts) else {}
    os.makedirs(OUT, exist_ok=True)
    fn = a.out or os.path.join(OUT, tag + (f"_point" if a.point else "") + ".csv")
    rows, prof = [], {}
    print(f"{tag}: {len(pts)} points, dx {a.dx}, grow {a.grow}, tolL {a.tolL}, Lmax {a.Lmax}", flush=True)
    for st, g, fr, Re, Ca, beta in pts:
        P = Params(Re, Ca, beta)
        print(f"  [{st}] Re {Re:.2f} Ca {Ca:.5f} beta {beta:.1f}  Gamma {P.Gamma:.0f} delta {P.delta:.1f} "
              f"Fr-2 {P.Fr2:.4f}", flush=True)
        r = solve_point(P, clo, a.dx, a.grow, a.tolL, a.Lmax, log=lambda s: print(s, flush=True))
        row = dict(model=a.model, sg=(a.sg if clo else ""), set=st, Gamma_star=g or "", Re=Re, Ca=Ca, beta=beta,
                   Gamma=P.Gamma, delta=P.delta, Fr2=P.Fr2)
        if st == "c2" or st == "point":
            ref_c, ref_du = c2_ref(P.Fr2); row.update(ref="Table2 c_inf", ref_c=ref_c, ref_c_unc=ref_du, ref_hm="")
        else:
            row.update(ref="delta=10 DNS (digitised)", ref_c=refs[(g, fr)][0], ref_c_unc="", ref_hm=refs[(g, fr)][1])
        p = r.pop("profile", None)
        row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
        if "c" in r:
            row["c_C"] = r["c"] / 3.0
            row["err_c"] = row["c_C"] / row["ref_c"] - 1.0
            row["err_hm"] = (r["h_m"] / row["ref_hm"] - 1.0) if row["ref_hm"] != "" else ""
            prof[f"{st}_Re{Re:.2f}_Ca{Ca:.5f}_b{beta:.1f}"] = p
            print(f"    {r['status']}: L {r['L']:.0f} c {r['c']:.4f} (c/3 {row['c_C']:.4f}, ref {row['ref_c']:.4f}, "
                  f"err {row['err_c']:+.3f})  h_m {r['h_m']:.3f}"
                  + (f" (ref {row['ref_hm']:.3f}, err {row['err_hm']:+.3f})" if row["err_hm"] != "" else "")
                  + (f"  w_min {r['w_min']:.2f}" if "w_min" in r else "") + f"  {r['wall_s']:.0f}s", flush=True)
        else:
            print(f"    FAILED: {r['status']}", flush=True)
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(fn, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(fn.replace(".csv", "_profiles.npz"), **prof)
    print("wrote", fn)


if __name__ == "__main__":
    main()
