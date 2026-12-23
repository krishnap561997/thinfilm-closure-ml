"""Train the structured closure V1 (plan tasks C.1/C.2) on cache v2.

Loss = sum over training cases (equal weight per case) of mean (S_pred - S)^2 / rms_c(S)^2
     + lam_lin * mean over training cases [ mean r_j^2 + r_D^2 ]          (L2; lam_lin = 0 is L0)
     + lam_F  * per-case-normalised mean (d_x F - dF_x)^2                 (anchor of the flux part)
     + lam_P  * mean over random whole snapshots of r^2, r = sum_x (S_pred - S) q' / sum_x |S q'|
                (power of the closure into the waves; q' = q - <q>_x; 17 Nov oracle diagnosis)
r_j, r_D: losses.dispersion_residual against os_dispersion.json.

--target burst (docs/plans/lumped-burst-plan.md, task 4; data from pipeline/burst/build_window_targets.py):
Loss = lam_one * [per-case-normalised mean (S_theta(u(tau_k)) - S1_k)^2]   one-step term, every one_every-th profile
     + lam_win * [per-case-normalised mean (sum_k w_k S_theta(u(tau_k)) - Y)^2]   window term (whole burst, 2Δ = 0.99;
                  trapezoid weights w_k over every win_every-th profile)
     + lam_lin * OS term (as above).
Evaluation cases have no bursts: they are evaluated against the 2D-record lumped target (target lumped).
Early stopping (--val_bursts m --patience P): every m-th burst of each training case is withheld as a validation
set; training stops after P validation checks without improvement and keeps the best-validation weights. The
evaluation (held-out) cases are never used for stopping.

--nbr {ms,off,both,qxx,both_qxx} (--model mlp, 2D-record targets; docs/plans/nbr-inputs-rom-plan.md): neighbourhood inputs
(data.nbr_layout) between h_xx and Re; the OS term then uses the general linearisation (losses.lin_loss_g).

Output: $THINFILM_STORE/codes/ml-models/structured_closure/runs/<name>/
    model.pt, config.json, metrics.json (per-case NRMSE, linear errors, (a,b,c,d), min discriminant), log.txt
Usage: python train.py --name NAME [--sigma 0.5] [--lam_lin 1] [--lam_F 0] [--seed 0] [--epochs 100]
       [--cases A B --heldout C]   (smoke tests)
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D          # noqa: E402
from model import StructuredV1, FlatExactMLP      # noqa: E402
from losses import dispersion_residual, disp_F, stack_targets, disp_general, long_wave, lin_loss_g  # noqa: E402


def xk(T, sl):
    """Extra-input keyword for model calls: {} without neighbourhood inputs (V1 and the base MLP keep their call)."""
    return {"ex": T["ex"][sl]} if "ex" in T else {}


def build(cases, a, dev):
    """Concatenate cases into flat tensors with per-point case index."""
    keys = D.FIELDS + ("qp",)
    cols = {k: [] for k in keys}; idx = []; meta = []; sids = []; soff = 0; srange = []
    for i, c in enumerate(cases):
        d = D.load_case(c, a.sigma, a.x0, a.t0, a.stride, a.target)
        d["qp"] = d["q"] - d["q"].mean(1, keepdims=True)          # q' per snapshot (power diagnostics)
        nt, nx = d["h"].shape
        arr = {k: d[k].ravel() for k in keys}
        if a.nbr != "none":
            arr["ex"] = np.stack([v.ravel() for v in D.nbr_columns(c, d, a.nbr, a.x0, a.t0, a.stride, a.sigma)], 1)
        ok = np.ones(nt * nx, bool)
        for v in arr.values():
            ok &= np.isfinite(v) if v.ndim == 1 else np.isfinite(v).all(1)
        f = {k: v[ok] for k, v in arr.items()}
        for k in arr:
            cols.setdefault(k, []).append(f[k])
        sids.append(np.repeat(np.arange(nt), nx)[ok] + soff); srange.append((soff, soff + nt)); soff += nt
        idx.append(np.full(len(f["h"]), i, np.int64))
        Re, Ca, beta = float(d["Re"]), float(d["Ca"]), float(d["beta"])
        meta.append(dict(case=c, Re=Re, Ca=Ca, beta=beta, cotb=1 / math.tan(beta), We=Re * Ca, n=len(f["h"]),
                         rmsS=float(np.sqrt(np.mean(f["S"] ** 2))), rmsF=float(np.sqrt(np.mean(f["dF_x"] ** 2))),
                         p=D.pfeat(Re, Ca, beta)))
    T = {k: torch.tensor(np.concatenate(v), device=dev) for k, v in cols.items()}
    T["idx"] = torch.tensor(np.concatenate(idx), device=dev)
    sid = np.concatenate(sids)
    T["sid"] = torch.tensor(sid, device=dev)
    T["s_start"] = torch.tensor(np.searchsorted(sid, np.arange(soff)), device=dev)
    T["s_end"] = torch.tensor(np.searchsorted(sid, np.arange(soff), side="right"), device=dev)
    T["s_range"] = srange
    pc = lambda key: torch.tensor([m[key] for m in meta], dtype=torch.float32, device=dev)
    C = dict(Re=pc("Re"), cotb=pc("cotb"), p=torch.tensor(np.stack([m["p"] for m in meta]), device=dev),
             wS=pc("rmsS") ** -2 / pc("n"), wF=pc("rmsF") ** -2 / pc("n"))
    return T, C, meta


BURST_KEYS = ("h", "q", "h_x", "q_x", "h_xx", "S1", "Y", "wts", "tau", "T0")     # load_burst arrays with burst axis 0


def build_burst(cases, a, dev, part=None):
    """Burst data (data.load_burst). T: one-step points (every one_every-th profile), in the layout of build()
    (S = S1, dF_x = 0), so evaluate() works unchanged. W: window samples (case, burst, x) with the flat profile
    stack P they gather from: profile k of sample n is P[start_n + k * nx_n].
    part "train" / "val" (with a.val_bursts = m > 0): every m-th burst of each case (b % m == m - 1) is the
    validation set, the others the training set; None: all bursts."""
    keys = ("h", "q", "h_x", "q_x", "h_xx")
    cols = {k: [] for k in D.FIELDS + ("qp",)}; idx = []; meta = []
    P = {k: [] for k in keys}; wst, wnx, wY, wid, wb, wts = [], [], [], [], [], []; poff = 0; boff = 0
    for i, c in enumerate(cases):
        d = D.load_burst(c, a.sigma, a.burst_tag, qxx=a.nbr != "none")
        if part is not None:
            b_all = np.arange(d["h"].shape[0]); sel = (b_all % a.val_bursts == a.val_bursts - 1) == (part == "val")
            d.update({k: d[k][sel] for k in BURST_KEYS})
        nb, nk, nx = d["h"].shape
        ks = np.unique(np.r_[np.arange(0, nk, a.win_every), nk - 1])
        for k in keys:
            P[k].append(d[k][:, ks].reshape(-1))
        tau = d["tau"][:, ks]; wk = np.zeros_like(tau); dt_ = np.diff(tau, axis=1)
        wk[:, :-1] += dt_ / 2; wk[:, 1:] += dt_ / 2
        if wk.shape[1] == 1:   # one profile per burst (step bursts, build_step_targets.py): weight 1
            wk[:] = 1.0
        wts.append(wk / wk.sum(1, keepdims=True))
        b_, x_ = np.meshgrid(np.arange(nb), np.arange(nx), indexing="ij")
        wst.append((poff + b_ * len(ks) * nx + x_).ravel()); wnx.append(np.full(nb * nx, nx))
        wY.append(d["Y"].ravel()); wid.append(np.full(nb * nx, i)); wb.append((boff + b_).ravel())
        poff += nb * len(ks) * nx; boff += nb
        o = slice(None, None, a.one_every)
        f = {k: d[k][:, o].reshape(-1) for k in keys}
        f["S"] = d["S1"][:, o].reshape(-1)
        f["qp"] = (d["q"][:, o] - d["q"][:, o].mean(-1, keepdims=True)).reshape(-1)
        f["dF_x"] = np.zeros_like(f["S"])
        if a.nbr != "none":   # qxx / linqxx: one extra column
            f["ex"] = d["q_xx"][:, o].reshape(-1, 1)
        ok = np.ones(len(f["S"]), bool)
        for v in f.values():
            ok &= np.isfinite(v) if v.ndim == 1 else np.isfinite(v).all(1)
        for k in f:
            cols.setdefault(k, []).append(f[k][ok])
        idx.append(np.full(int(ok.sum()), i, np.int64))
        Re, Ca, beta = float(d["Re"]), float(d["Ca"]), float(d["beta"])
        meta.append(dict(case=c, Re=Re, Ca=Ca, beta=beta, cotb=1 / math.tan(beta), We=Re * Ca, n=int(ok.sum()),
                         nW=nb * nx, nbursts=nb, rmsS=float(np.sqrt(np.mean(f["S"][ok] ** 2))),
                         rmsY=float(np.sqrt(np.mean(d["Y"] ** 2))), rmsF=1.0, p=D.pfeat(Re, Ca, beta)))
    tt = lambda v, dt=None: torch.tensor(np.concatenate(v), device=dev, dtype=dt)
    T = {k: tt(v) for k, v in cols.items()}
    T["idx"] = tt(idx)
    W = {k: tt(v) for k, v in P.items()}
    W.update(start=tt(wst, torch.int64), nx=tt(wnx, torch.int64), Y=tt(wY), idx=tt(wid, torch.int64),
             bid=tt(wb, torch.int64), wts=tt(wts, torch.float32))
    pc = lambda key: torch.tensor([m[key] for m in meta], dtype=torch.float32, device=dev)
    C = dict(Re=pc("Re"), cotb=pc("cotb"), p=torch.tensor(np.stack([m["p"] for m in meta]), device=dev),
             wS=pc("rmsS") ** -2 / pc("n"), wF=pc("rmsF") ** -2 / pc("n"), wY=pc("rmsY") ** -2 / pc("nW"))
    return T, C, meta, W


def window_loss(model, W, C, ncase, B):
    """Per-case-normalised mean (sum_k w_k S_theta(u(tau_k)) - Y)^2 over B random window samples."""
    NW, nk = len(W["Y"]), W["wts"].shape[1]
    n = torch.randint(0, NW, (B,), device=W["Y"].device)
    j = (W["start"][n, None] + torch.arange(nk, device=n.device)[None, :] * W["nx"][n, None]).reshape(-1)
    i = W["idx"][n]; ir = i.repeat_interleave(nk)
    S, _ = model(W["h"][j], W["q"][j], W["h_x"][j], W["q_x"][j], W["h_xx"][j], C["p"][ir], C["Re"][ir], C["cotb"][ir])
    Yh = (S.view(B, nk) * W["wts"][W["bid"][n]]).sum(1)
    return (C["wY"][i] * (Yh - W["Y"][n]) ** 2).sum() * NW / (ncase * B)


@torch.no_grad()
def evaluate_window(model, W, C, meta, B=4096):
    """Per-case window NRMSE: rms(sum_k w_k S_theta - Y) / rms(Y) over all window samples."""
    nk, NW = W["wts"].shape[1], len(W["Y"]); se = torch.zeros(len(meta), dtype=torch.float64, device=W["Y"].device)
    for s0 in range(0, NW, B):
        n = torch.arange(s0, min(s0 + B, NW), device=W["Y"].device)
        j = (W["start"][n, None] + torch.arange(nk, device=n.device)[None, :] * W["nx"][n, None]).reshape(-1)
        i = W["idx"][n]; ir = i.repeat_interleave(nk)
        with torch.enable_grad():
            S, _ = model(W["h"][j], W["q"][j], W["h_x"][j], W["q_x"][j], W["h_xx"][j], C["p"][ir], C["Re"][ir], C["cotb"][ir])
        Yh = (S.detach().view(len(n), nk) * W["wts"][W["bid"][n]]).sum(1)
        se.index_add_(0, i, ((Yh - W["Y"][n]) ** 2).double())
    return {m["case"]: float(torch.sqrt(se[j] / m["nW"]) / m["rmsY"]) for j, m in enumerate(meta)}


OS_FILE = "os_dispersion.json"   # --os_file (14 Dec: os_dispersion_full.json, band up to 0.95 omega_c)


def os_targets(meta, dev):
    js = json.load(open(os.path.join(D.BASE, OS_FILE)))
    out = []
    for m in meta:
        r = js[m["case"]]
        if "error" in r:
            raise RuntimeError(f"no OS dispersion for {m['case']}: {r['error']}")
        out.append(dict(omega=torch.tensor(r["omega"], dtype=torch.float64, device=dev),
                        k=torch.tensor(np.array(r["k_re"]) + 1j * np.array(r["k_im"]), dtype=torch.complex128, device=dev),
                        Re=m["Re"], We=m["We"], cotb=m["cotb"], D_os=r["D_os"]))
    return out


def lin_double(L):
    return {k: v.double() for k, v in L.items()}


def lin_loss(model, C, tgs, sigma):
    """Batched over cases: mean over cases of [mean r_j^2 + r_D^2]; tgs = stack_targets(tg)."""
    if getattr(model, "n_ex", 0):
        return lin_loss_g(model.linear_g(C["p"]).double(), model.lay, tgs)
    L = {k: v.double()[:, None] for k, v in model.linear(C["p"], C["Re"], C["cotb"]).items()}
    r, rD = dispersion_residual(L, tgs, sigma)
    return (r ** 2).mean(-1).mean() + (rD ** 2).mean()


def power_loss(model, T, C, nsnap, gen=None):
    """Relative power error of whole snapshots, nsnap random snapshots per case:
    r = sum_x (S_pred - S) q' / sum_x |S q'|;  returns mean r^2."""
    picks = torch.cat([torch.randint(lo, hi, (nsnap,), device=T["h"].device) for lo, hi in T["s_range"]])
    st, en = T["s_start"][picks], T["s_end"][picks]
    lens = en - st
    loc = torch.repeat_interleave(torch.arange(len(picks), device=st.device), lens)
    pts = torch.repeat_interleave(st, lens) + (torch.arange(int(lens.sum()), device=st.device)
                                               - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens))
    i = T["idx"][pts]
    S, _ = model(T["h"][pts], T["q"][pts], T["h_x"][pts], T["q_x"][pts], T["h_xx"][pts], C["p"][i], C["Re"][i], C["cotb"][i],
                 **xk(T, pts))
    num = torch.zeros(len(picks), device=S.device).index_add_(0, loc, (S - T["S"][pts]) * T["qp"][pts])
    den = torch.zeros(len(picks), device=S.device).index_add_(0, loc, (T["S"][pts] * T["qp"][pts]).abs())
    return ((num / den) ** 2).mean()


def roots(model, C, tg, sigma, i, it=8):
    """Newton from the OS roots onto the augmented relation; returns growth and k_r errors (B.8 scaling)."""
    if getattr(model, "n_ex", 0):
        with torch.enable_grad():
            g = model.linear_g(C["p"][i:i + 1]).detach().double()
        t = tg[i]; k = t["k"].clone()[None, :]
        F = lambda kk: disp_general(kk, t["omega"], t["Re"], t["We"], t["cotb"], g, model.lay)  # noqa: E731
        for _ in range(it):
            eps = 1e-6 * k.abs()
            k = k - F(k) / ((F(k + eps) - F(k - eps)) / (2 * eps))
        k = k[0]
        ki = (k.imag - t["k"].imag).abs().max() / t["k"].imag.abs().max()
        kr = ((k.real - t["k"].real) / t["k"].real).abs().max()
        a_, b_, c_ = (float(v[0]) for v in long_wave(g, model.lay))
        Dg = (3.6 - 3 * t["cotb"] / t["Re"] - b_ - 3 * c_) / (3 / t["Re"] + a_)
        nan = float("nan")
        L = dict(a=a_, b=b_, c=c_, d=nan, kap=nan, g1=nan, g2=nan, g3=nan, Fh=nan, Fq=nan)
        return float(ki), float(kr), L, float(Dg)
    with torch.enable_grad():
        L = {k: v.detach() for k, v in lin_double(model.linear(C["p"][i], C["Re"][i], C["cotb"][i])).items()}
    t = tg[i]; k = t["k"].clone()
    for _ in range(it):
        eps = 1e-6 * k.abs()
        F0 = disp_F(k, t["omega"], t["Re"], t["We"], t["cotb"], L, sigma)
        dF = (disp_F(k + eps, t["omega"], t["Re"], t["We"], t["cotb"], L, sigma)
              - disp_F(k - eps, t["omega"], t["Re"], t["We"], t["cotb"], L, sigma)) / (2 * eps)
        k = k - F0 / dF
    ki = (k.imag - t["k"].imag).abs().max() / t["k"].imag.abs().max()
    kr = ((k.real - t["k"].real) / t["k"].real).abs().max()
    Dg = float((3.6 - 3 * t["cotb"] / t["Re"] - L["b"] - 3 * L["c"]) / (3 / t["Re"] + L["a"]))
    return float(ki), float(kr), {n: float(L[n]) for n in ("a", "b", "c", "d", "kap", "g1", "g2", "g3", "Fh", "Fq")}, Dg


def evaluate(model, T, C, meta, chunk=1 << 17):
    """Per-case NRMSE of S (rms-normalised) and of the flux part against dF_x; min discriminant."""
    n = len(meta); se = torch.zeros(n, dtype=torch.float64, device=T["h"].device); sf = torch.zeros_like(se)
    pn, pd, pt = torch.zeros_like(se), torch.zeros_like(se), torch.zeros_like(se)
    dmin = torch.full((n,), float("inf"), dtype=torch.float64, device=T["h"].device)   # amin with include_self
    for s in range(0, len(T["h"]), chunk):
        sl = slice(s, s + chunk); i = T["idx"][sl]
        with torch.enable_grad():
            S, fl = model(T["h"][sl], T["q"][sl], T["h_x"][sl], T["q_x"][sl], T["h_xx"][sl], C["p"][i], C["Re"][i], C["cotb"][i],
                          **xk(T, sl))
            disc = model.discriminant(T["h"][sl], T["q"][sl], C["p"][i], C["Re"][i], C["cotb"][i])
        se.index_add_(0, i, ((S.detach() - T["S"][sl]) ** 2).double())
        sf.index_add_(0, i, ((fl.detach() - T["dF_x"][sl]) ** 2).double())
        qp = T["qp"][sl].double(); Sd = T["S"][sl].double()
        pn.index_add_(0, i, (S.detach().double() - Sd) * qp); pd.index_add_(0, i, (Sd * qp).abs()); pt.index_add_(0, i, Sd * qp)
        dmin.index_reduce_(0, i, disc.detach().double(), "amin", include_self=True)
    out = {}
    for j, m in enumerate(meta):
        out[m["case"]] = dict(nrmse=float(torch.sqrt(se[j] / m["n"]) / m["rmsS"]),
                              flux_vs_dFx=float(torch.sqrt(sf[j] / m["n"]) / m["rmsF"]), min_disc=float(dmin[j]),
                              pow_err=float(pn[j] / pd[j]), pow_dns=float(pt[j] / pd[j]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--lam_lin", type=float, default=1.0)
    ap.add_argument("--os_file", default="os_dispersion.json", help="OS targets under D.BASE (os_dispersion.py --out)")
    ap.add_argument("--lam_F", type=float, default=0.0)
    ap.add_argument("--lam_P", type=float, default=0.0, help="weight of the whole-snapshot power penalty")
    ap.add_argument("--pow_snaps", type=int, default=2, help="snapshots per case per step for the power penalty")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1 << 15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--no_g3", action="store_true")
    ap.add_argument("--model", choices=["v1", "mlp"], default="v1", help="v1: structured V1; mlp: flat-film-exact source MLP")
    ap.add_argument("--mlp_width", type=int, default=64)
    ap.add_argument("--mlp_depth", type=int, default=2)
    ap.add_argument("--nbr", choices=D.NBR, default="none",
                    help="--model mlp: neighbourhood inputs (data.nbr_layout): sigma-1 derivatives (ms), h and q at "
                         "x +- 1, 2, 3 (off), or both; qxx: + q_xx at the local sigma; both_qxx: both + q_xx; none = the 8 local inputs")
    ap.add_argument("--target", choices=D.TARGETS + ("burst",), default="mxtw", help="training target S (data.TARGETS, or burst)")
    ap.add_argument("--inputs", choices=list(FlatExactMLP.INPUT_SETS), default="all",
                    help="--model mlp ablation (12 Dec): local inputs kept (all | no_hxx | h_hx)")
    ap.add_argument("--no_flat", action="store_true",
                    help="--model mlp ablation (12 Dec): no flat-film subtraction (plain MLP); requires --lam_lin 0")
    ap.add_argument("--burst_tag", default=D.BURST_TAG, help="burst: target directory under data/burst "
                    "(step_<var>_w0p5_x50_st8: step bursts, pipeline/burst/build_step_targets.py)")
    ap.add_argument("--lam_win", type=float, default=1.0, help="burst: weight of the window term")
    ap.add_argument("--lam_one", type=float, default=0.1, help="burst: weight of the one-step term")
    ap.add_argument("--one_every", type=int, default=10, help="burst: one-step term on every n-th profile")
    ap.add_argument("--win_every", type=int, default=1, help="burst: window quadrature on every n-th profile")
    ap.add_argument("--win_batch", type=int, default=2048, help="burst: window samples per step")
    ap.add_argument("--x0", type=float, default=50.0)
    ap.add_argument("--t0", type=float, default=300.0)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cases", nargs="*", help="training cases (default: development split)")
    ap.add_argument("--drop", nargs="+", default=[], help="development cases to leave out of training (data.split(drop=...))")
    ap.add_argument("--extended", action="store_true", help="train on the extended development split (data.split(extended=True), 25 cases)")
    ap.add_argument("--heldout", nargs="*", help="evaluation cases (default: held-out split)")
    ap.add_argument("--lin_cases", choices=["train", "os"], default="os",
                    help="where L2 is imposed: the training cases only, or every case of os_dispersion.json "
                         "(OS case table) except those with the parameters of an evaluation case")
    ap.add_argument("--val_every", type=int, default=10)
    ap.add_argument("--val_bursts", type=int, default=0,
                    help="burst: hold out every n-th burst of each training case as a validation set (0: none)")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stop after this many validation checks (every val_every epochs) without a relative "
                         "improvement of min_delta in the validation loss; needs --val_bursts (0: off). With a "
                         "validation set the best-validation weights are restored at the end")
    ap.add_argument("--min_delta", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_minutes", type=float, default=0, help="stop training after this wall time (0: off)")
    a = ap.parse_args()
    global OS_FILE; OS_FILE = a.os_file
    if (a.val_bursts or a.patience) and a.target != "burst":
        ap.error("--val_bursts / --patience: only with --target burst (held-out bursts are the validation set)")
    if a.patience and not a.val_bursts:
        ap.error("--patience needs --val_bursts")
    if (a.inputs != "all" or a.no_flat) and a.model != "mlp":
        ap.error("--inputs / --no_flat: only with --model mlp")
    if a.no_flat and a.lam_lin != 0:
        ap.error("--no_flat: the OS penalty linearises about the flat film, which is then not an equilibrium; use --lam_lin 0")
    if a.nbr != "none" and a.model != "mlp":
        ap.error("--nbr: only with --model mlp")
    if a.nbr != "none" and a.target == "burst" and (a.nbr not in ("qxx", "linqxx") or a.lam_win or a.val_bursts):
        ap.error("--nbr with --target burst: only qxx / linqxx on step bursts, with --lam_win 0 and no --val_bursts")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.device == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    dev = torch.device(a.device)
    run = os.path.join(D.BASE, "runs", a.name); os.makedirs(run, exist_ok=True)
    logf = open(os.path.join(run, "log.txt"), "w")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    dcases, hcases = D.split(extended=a.extended, drop=a.drop)
    dcases = a.cases or dcases; hcases = a.heldout if a.heldout is not None else hcases
    t0 = time.time()
    burst = a.target == "burst"
    if burst:
        # dev cases without burst targets (Re080 Ca0.01 b45: excluded from the bursts, decisions.md 7 Dec) are left out
        bdir = os.path.join(D.BASE, "data", "burst", a.burst_tag)
        miss = [c for c in dcases if not os.path.exists(os.path.join(bdir, f"{c}.npz"))]
        dcases = [c for c in dcases if c not in miss]
        if miss:
            log(f"burst: no targets for {', '.join(miss)}; left out of training")
        split_ = "train" if a.val_bursts else None
        T, C, meta, W = build_burst(dcases, a, dev, split_)
        if a.val_bursts:
            TV, CV, metaV, WV = build_burst(dcases, a, dev, "val")
        aH = argparse.Namespace(**{**vars(a), "target": "lumped"})
    else:
        T, C, meta = build(dcases, a, dev); aH = a
    TH, CH, metaH = build(hcases, aH, dev) if hcases else (None, None, [])
    tg, tgH = os_targets(meta, dev), os_targets(metaH, dev)
    if a.lin_cases == "os":
        js = json.load(open(os.path.join(D.BASE, OS_FILE)))
        key = lambda Re, Ca, bdeg: (round(Re, 2), round(Ca, 5), round(bdeg, 1))      # cache attrs are float32
        hold = {key(m["Re"], m["Ca"], math.degrees(m["beta"])) for m in metaH}
        lmeta = []
        for c, r in sorted(js.items()):
            if "error" in r or key(r["Re"], r["Ca"], r["beta_deg"]) in hold:
                continue
            b = math.radians(r["beta_deg"])
            lmeta.append(dict(case=c, Re=r["Re"], Ca=r["Ca"], beta=b, cotb=1 / math.tan(b), We=r["Re"] * r["Ca"],
                              p=D.pfeat(r["Re"], r["Ca"], b)))
        tgL = os_targets(lmeta, dev)
        CL = dict(Re=torch.tensor([m["Re"] for m in lmeta], dtype=torch.float32, device=dev),
                  cotb=torch.tensor([m["cotb"] for m in lmeta], dtype=torch.float32, device=dev),
                  p=torch.tensor(np.stack([m["p"] for m in lmeta]), device=dev))
    else:
        tgL, CL = tg, C
    tgs = stack_targets(tgL)
    log(f"L2 imposed at {len(tgL)} parameter points ({a.lin_cases})")
    N = len(T["h"])
    if burst:
        log(f"burst: {sum(m['nbursts'] for m in meta)} bursts, {len(W['Y'])} window samples x {W['wts'].shape[1]} profiles; "
            f"one-step points every {a.one_every}th profile; lam_one {a.lam_one}, lam_win {a.lam_win}")
        if a.val_bursts:
            log(f"validation: every {a.val_bursts}th burst, {sum(m['nbursts'] for m in metaV)} bursts; "
                f"patience {a.patience} checks x {a.val_every} epochs, min_delta {a.min_delta}")
    log(f"{a.name}: {len(dcases)} training cases, {N} points; {len(hcases)} eval cases; device {dev}, "
        f"threads {torch.get_num_threads()}; data {time.time() - t0:.0f}s")
    json.dump(dict(vars(a), train_cases=dcases, eval_cases=hcases, n_points=N), open(os.path.join(run, "config.json"), "w"), indent=1)
    if a.model == "mlp":
        model = FlatExactMLP(a.mlp_width, a.mlp_depth, a.nbr, a.sigma, a.inputs, not a.no_flat).to(dev)
        Re_, Ca_, ang_ = FlatExactMLP.raw(C["p"][T["idx"]])
        X = torch.cat([torch.stack([T["h"], T["q"], T["h_x"], T["q_x"], T["h_xx"]], 1)]
                      + ([T["ex"].to(T["h"].dtype)] if "ex" in T else []) + [torch.stack([Re_, Ca_, ang_], 1)], 1)
        model.set_scales(X, torch.sqrt((T["S"] ** 2).mean()))
        del X
    else:
        model = StructuredV1(a.width, a.depth, use_g3=not a.no_g3).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    nb = math.ceil(N / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * nb, pct_start=0.05)
    ncase = len(meta); te = time.time(); hist = []
    val = bool(burst and a.val_bursts)
    best = dict(loss=float("inf"), ep=0, state=None); bad = 0

    def val_loss():
        """Validation objective on the held-out bursts: lam_one mean_c NRMSE_1^2 + lam_win mean_c NRMSE_win^2
        + lam_lin OS term (exact, over every validation sample)."""
        e1 = evaluate(model, TV, CV, metaV); ew = evaluate_window(model, WV, CV, metaV)
        l1 = float(np.mean([v["nrmse"] ** 2 for v in e1.values()])); lw = float(np.mean([v ** 2 for v in ew.values()]))
        with torch.enable_grad():
            lL = float(lin_loss(model, CL, tgs, a.sigma)) if a.lam_lin > 0 else 0.0
        return a.lam_one * l1 + a.lam_win * lw + a.lam_lin * lL, l1, lw
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N, device=dev); acc = np.zeros(4)
        for b in range(nb):
            sl = perm[b * a.batch:(b + 1) * a.batch]; i = T["idx"][sl]
            S, fl = model(T["h"][sl], T["q"][sl], T["h_x"][sl], T["q_x"][sl], T["h_xx"][sl], C["p"][i], C["Re"][i], C["cotb"][i],
                          **xk(T, sl))
            scale = N / (ncase * len(sl))
            lS = (C["wS"][i] * (S - T["S"][sl]) ** 2).sum() * scale
            loss = a.lam_one * lS if burst else lS
            lW = window_loss(model, W, C, ncase, a.win_batch) if burst and a.lam_win > 0 else torch.zeros((), device=dev)
            loss = loss + a.lam_win * lW
            lL = lin_loss(model, CL, tgs, a.sigma) if a.lam_lin > 0 else torch.zeros((), device=dev)
            loss = loss + a.lam_lin * lL
            lF = (C["wF"][i] * (fl - T["dF_x"][sl]) ** 2).sum() * scale if a.lam_F > 0 else torch.zeros((), device=dev)
            loss = loss + a.lam_F * lF
            lP = power_loss(model, T, C, a.pow_snaps) if a.lam_P > 0 else torch.zeros((), device=dev)
            loss = loss + a.lam_P * lP
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            acc += [lS.item(), lL.item(), lP.item(), lW.item()]
        acc /= nb
        msg = f"ep {ep:4d}  S {acc[0]:.4f}  lin {acc[1]:.2e}  P {acc[2]:.2e}  {(time.time() - te) / ep:.1f}s/ep"
        if burst:
            msg = msg.replace("  lin", f"  win {acc[3]:.4f}  lin")
        h_ = dict(ep=ep, S=acc[0], lin=acc[1], P=acc[2], win=acc[3]); stop = False
        if ep % a.val_every == 0 or ep == a.epochs:
            if val:
                vl, v1, vw = val_loss(); h_.update(val=vl, val_one=v1, val_win=vw)
                if vl < best["loss"] * (1 - a.min_delta):
                    best.update(loss=vl, ep=ep, state={k: v.detach().clone() for k, v in model.state_dict().items()}); bad = 0
                else:
                    bad += 1
                stop = bool(a.patience) and bad >= a.patience
                msg += f"  | val {vl:.4f} (one {v1:.4f} win {vw:.4f}){' *' if best['ep'] == ep else ''}"
            ev = evaluate(model, TH, CH, metaH) if metaH else {}
            msg += f"  | eval NRMSE mean {np.mean([v['nrmse'] for v in ev.values()]):.4f}" if ev else ""
        log(msg); hist.append(h_)
        if stop:
            log(f"early stop at epoch {ep}: no validation improvement in {a.patience} checks"); break
        if a.max_minutes and (time.time() - te) > 60 * a.max_minutes:
            log(f"stopping at epoch {ep}: max_minutes reached"); break
    if val and best["state"] is not None:
        model.load_state_dict(best["state"])
        log(f"restored the best-validation weights (epoch {best['ep']}, val {best['loss']:.4f})")
    torch.save(model.state_dict(), os.path.join(run, "model.pt"))
    # final metrics
    M = dict(train=evaluate(model, T, C, meta), eval=evaluate(model, TH, CH, metaH) if metaH else {},
             s_per_epoch=(time.time() - te) / max(1, len(hist)), history=hist)
    if val:
        M.update(best_epoch=best["ep"], best_val=best["loss"], val=evaluate(model, TV, CV, metaV),
                 val_window_nrmse=evaluate_window(model, WV, CV, metaV))
        log("window NRMSE (val):   " + "  ".join(f"{c} {v:.3f}" for c, v in M["val_window_nrmse"].items()))
    if burst and a.nbr == "none":
        M["train_window_nrmse"] = evaluate_window(model, W, C, meta)
        log("window NRMSE (train): " + "  ".join(f"{c} {v:.3f}" for c, v in M["train_window_nrmse"].items()))
    for part, mt, cc, tt in (("train", meta, C, tg), ("eval", metaH, CH, tgH)):
        for j, m in enumerate(mt):
            ki, kr, L, Dg = roots(model, cc, tt, a.sigma, j)
            M[part][m["case"]].update(lin_err_ki=ki, lin_err_kr=kr, D=Dg, D_os=tt[j]["D_os"], **L)
    json.dump(M, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    log(f"{'case':24s} {'part':5s} {'NRMSE':>6s} {'powerr':>7s} {'powDNS':>7s} {'mindisc':>8s} {'ki_err':>6s} {'kr_err':>6s} {'D/D_os':>6s}   a       b       c       d")
    for part in ("train", "eval"):
        for c, v in M[part].items():
            log(f"{c:24s} {part:5s} {v['nrmse']:6.3f} {v['pow_err']:+7.4f} {v['pow_dns']:+7.4f} {v['min_disc']:8.2e} {v['lin_err_ki']:6.3f} "
                f"{v['lin_err_kr']:6.3f} {v['D'] / v['D_os']:6.3f}  {v['a']:+.4f} {v['b']:+.3f} {v['c']:+.3f} {v['d']:+.3f}")
    log(f"done: {time.time() - t0:.0f}s total, {M['s_per_epoch']:.1f} s/epoch")


if __name__ == "__main__":
    main()
