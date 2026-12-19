"""Structured closure, variant V1 (docs/plans/structured-closure-os-plan.md section 3.2).

    d_t q + d_x[ Phi q^2/h + P_Lav(h) + dP(h) ] = kappa (Q - q)/h^2 + (1/We) h h_xxx + (2/Re) q_xx
    Q = h^3 (1 + g1 h_x + g2 q_x + g3 h_xx)

so the correction to Lavalle (the ROM adds -S) is
    S = d_x[(Phi - 1) q^2/h + dP] - [kappa (Q - q) - (3/Re)(h^3 - q)] / h^2.

All coefficient functions depend on (h; p), p = (ln Re, ln Ca, beta) normalised (data.pfeat):
    Phi   = 1 + softplus(N_Phi),  N_Phi non-decreasing in h (non-negative weights on the h path)
    P_tot' = P_Lav'(h) exp(N_s) > 0,  dP' = P_tot' - P_Lav'      (so V1 is hyperbolic for every state)
    kappa = (3/Re) exp(N_kappa)
    g1, g2, g3 free.
Lavalle is the zero of every network at initialisation (Phi - 1 ~ 2.5e-3).
P_Lav(h) = 2 Lambda^2 h^5/225 + (3 cot b / (2 Re)) h^2, Lambda = 3 (docs/equations.md sec. 3).

The uniform film (h const, q = h^3, zero gradients) gives S = 0 for any weights.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PHI0 = -6.0          # softplus(-6) = 2.5e-3: Phi starts next to 1


class FreeNet(nn.Module):
    def __init__(self, width=32, depth=2, nin=4):
        super().__init__()
        layers, n = [], nin
        for _ in range(depth):
            layers += [nn.Linear(n, width), nn.Tanh()]; n = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(n, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, h, p):
        return self.out(self.body(torch.cat([h[:, None], p], 1)))[:, 0]


class MonoNet(nn.Module):
    """Output non-decreasing in h: h enters through non-negative weights, all later weights are
    non-negative and the activations are monotone; p enters the first layer freely."""
    def __init__(self, width=32, depth=2, npar=3, bias0=PHI0):
        super().__init__()
        self.wh = nn.Parameter(torch.randn(width) * 0.5 - 1.0)        # softplus -> >= 0
        self.wp = nn.Linear(npar, width)
        self.hidden = nn.ParameterList([nn.Parameter(torch.randn(width, width) * 0.3 - 2.0) for _ in range(depth - 1)])
        self.hb = nn.ParameterList([nn.Parameter(torch.zeros(width)) for _ in range(depth - 1)])
        self.wo = nn.Parameter(torch.full((width,), -6.0))
        self.bo = nn.Parameter(torch.tensor(bias0))

    def forward(self, h, p):
        z = torch.tanh(F.softplus(self.wh)[None, :] * h[:, None] + self.wp(p))
        for W, b in zip(self.hidden, self.hb):
            z = torch.tanh(z @ F.softplus(W).T + b)
        return z @ F.softplus(self.wo) + self.bo


def plav_h(h, Re, cotb):
    return 0.4 * h ** 4 + 3.0 * cotb / Re * h


class StructuredV1(nn.Module):
    def __init__(self, width=32, depth=2, use_g3=True):
        super().__init__()
        self.phi = MonoNet(width, depth)
        self.ns = FreeNet(width, depth)
        self.nk = FreeNet(width, depth)
        self.g1, self.g2 = FreeNet(width, depth), FreeNet(width, depth)
        self.g3 = FreeNet(width, depth) if use_g3 else None

    def coeffs(self, h, p, Re, cotb):
        """Coefficient functions and Phi_h (autograd) at states h with features p."""
        h = h.detach().requires_grad_(True) if not h.requires_grad else h
        Phi = 1.0 + F.softplus(self.phi(h, p))
        Phi_h = torch.autograd.grad(Phi.sum(), h, create_graph=True)[0]
        pl = plav_h(h, Re, cotb)
        dPh = pl * (torch.exp(self.ns(h, p)) - 1.0)
        kap = 3.0 / Re * torch.exp(self.nk(h, p))
        g1, g2 = self.g1(h, p), self.g2(h, p)
        g3 = self.g3(h, p) if self.g3 is not None else torch.zeros_like(h)
        return dict(Phi=Phi, Phi_h=Phi_h, dPh=dPh, kap=kap, g1=g1, g2=g2, g3=g3, plav_h=pl)

    def forward(self, h, q, hx, qx, hxx, p, Re, cotb):
        """Returns S and its flux part d_x F (chain rule with the filtered gradients)."""
        c = self.coeffs(h, p, Re, cotb)
        Fh = c["Phi_h"] * q * q / h - (c["Phi"] - 1.0) * q * q / (h * h) + c["dPh"]
        Fq = 2.0 * (c["Phi"] - 1.0) * q / h
        flux = Fh * hx + Fq * qx
        Q = h ** 3 * (1.0 + c["g1"] * hx + c["g2"] * qx + c["g3"] * hxx)
        relax = (c["kap"] * (Q - q) - 3.0 / Re * (h ** 3 - q)) / (h * h)
        return flux - relax, flux

    def linear(self, p, Re, cotb):
        """Linear coefficients at the Nusselt state h = q = 1.  p: (n, 3) or (3,); Re, cotb: (n,) or scalars.
        Returns tensors of shape (n,) (or scalars for a single case)."""
        single = p.dim() == 1
        P = p[None, :] if single else p
        h = torch.ones(P.shape[0], dtype=P.dtype, device=P.device, requires_grad=True)
        c = self.coeffs(h, P, Re, cotb)
        Fh = c["Phi_h"] - (c["Phi"] - 1.0) + c["dPh"]
        Fq = 2.0 * (c["Phi"] - 1.0)
        out = dict(Fh=Fh, Fq=Fq, kap=c["kap"], g1=c["g1"], g2=c["g2"], g3=c["g3"], a=c["kap"] - 3.0 / Re,
                   b=Fh - c["kap"] * c["g1"], c=Fq - c["kap"] * c["g2"], d=-c["kap"] * c["g3"])
        return {k: v[0] for k, v in out.items()} if single else out

    def discriminant(self, h, q, p, Re, cotb):
        """Flux-Jacobian discriminant 4u^2[Phi(Phi-1) + h Phi_h] + 4 P_tot' (>= 0 for V1)."""
        c = self.coeffs(h, p, Re, cotb)
        u = q / h
        return 4 * u * u * (c["Phi"] * (c["Phi"] - 1) + h * c["Phi_h"]) + 4 * (c["plav_h"] + c["dPh"])


# ---------------------------------------------------------------------------------------------------------
class FlatExactMLP(nn.Module):
    """Flat-film-exact source closure (progress tracker "Next options", option 2):
        S = N(h, q, h_x, q_x, h_xx, Re, Ca, angle) - N(h, h^3, 0, 0, 0, Re, Ca, angle)
    so S = 0 on every flat film for any weights (S0 = e = 0).  N has exactly the layout of the ROM's MLP class
    (rom/lavalle-cpp/src/ml/ml_closure.cpp): inputs standardised by x_mean/x_std, tanh hidden layers, linear
    output times y_std.  The gradients are D_G(sigma) (zero-sum), all filtered, so in the dispersion relation the
    closure's b, c, d carry the filter factor (losses.disp_F keys bf, cf, df).  The ROM flux stays Lavalle's.
    Parameters are recovered from the features p of data.pfeat (invertible)."""
    NAMES = ["h", "q", "h_x", "q_x", "h_xx", "Re", "Ca", "angle"]

    INPUT_SETS = {"all": None, "no_hxx": (0, 1, 2, 3), "h_hx": (0, 2)}   # ablation (12 Dec): local inputs kept

    def __init__(self, width=64, depth=2, nbr="none", sigma=0.5, inputs="all", flat=True):
        """nbr != "none" (data.NBR): extra neighbourhood inputs (data.nbr_layout) between h_xx and Re; sigma is the
        width of the local derivatives (for the general linearisation only).
        inputs (ablation, 12 Dec): "all", "no_hxx" (h, q, h_x, q_x) or "h_hx" (h, h_x); dropped local inputs are
        multiplied by 0 after standardisation (buffer `mask`; export_mlp folds it into the first layer, so the ROM is
        unchanged). flat=False (ablation "no constraint"): S = N(h, q, ...) without the flat-film subtraction."""
        super().__init__()
        self.inputs, self.flat = inputs, flat
        import data as D
        en, ek = D.nbr_layout(nbr, sigma)
        self.nbr, self.n_ex = nbr, len(en)
        self.NAMES = FlatExactMLP.NAMES[:5] + en + FlatExactMLP.NAMES[5:]
        self.lay = [("h", 0.0), ("q", 0.0), ("hx", sigma), ("qx", sigma), ("hxx", sigma)] + ek + \
                   [("Re", 0), ("Ca", 0), ("ang", 0)]
        nin = len(self.NAMES)
        self.register_buffer("xm", torch.zeros(nin)); self.register_buffer("xs", torch.ones(nin))
        self.register_buffer("ys", torch.ones(()))
        keep = FlatExactMLP.INPUT_SETS[inputs]
        self.linq = nbr == "linqxx"
        if keep is not None or self.linq:   # only registered when used, so older checkpoints load unchanged
            mk = torch.ones(nin)
            for j in range(5):
                if keep is not None and j not in keep: mk[j] = 0.0
            if self.linq:
                mk[5] = 0.0   # linqxx: q_xx (column 5) is not a network input
            self.register_buffer("mask", mk)
        if self.linq:   # e(p) = sum_j c_j phi_j(p), phi = 1, p1, p2, p3, p1^2, p2^2, p3^2, p1 p2, p1 p3, p2 p3 (p = data.pfeat)
            self.lin_qxx = nn.Parameter(torch.zeros(10))
        layers, n = [], nin
        for _ in range(depth):
            layers += [nn.Linear(n, width), nn.Tanh()]; n = width
        self.body = nn.Sequential(*layers); self.out = nn.Linear(n, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    @staticmethod
    def raw(p):
        return 60.0 * torch.exp(p[:, 0]), 0.01 * torch.exp(1.5 * p[:, 1]), 0.8 + 0.6 * p[:, 2]

    def Nx(self, x):
        """N of raw input rows x (n, nin), columns in NAMES order (linqxx: plus e(p) q_xx)."""
        z = (x - self.xm) / self.xs
        if hasattr(self, "mask"): z = z * self.mask
        y = self.out(self.body(z))[:, 0] * self.ys
        if getattr(self, "linq", False):
            y = y + self.e_qxx(x[:, -3], x[:, -2], x[:, -1]) * x[:, 5]
        return y

    @staticmethod
    def phi(Re, Ca, ang):
        """Quadratic features of p = data.pfeat(Re, Ca, ang) (ang in radians)."""
        p1 = torch.log(Re) - math.log(60.0); p2 = (torch.log(Ca) - math.log(0.01)) / 1.5; p3 = (ang - 0.8) / 0.6
        o = torch.ones_like(p1)
        return torch.stack([o, p1, p2, p3, p1 * p1, p2 * p2, p3 * p3, p1 * p2, p1 * p3, p2 * p3], -1)

    def e_qxx(self, Re, Ca, ang):
        """Coefficient of the linear q_xx term (linqxx)."""
        return self.phi(Re, Ca, ang) @ self.lin_qxx.to(Re.dtype)

    def N(self, h, q, hx, qx, hxx, Re, Ca, ang):
        return self.Nx(torch.stack([h, q, hx, qx, hxx, Re, Ca, ang], 1))

    def flat_rows(self, x):
        """Flat reference of input rows x: local h, h^3 for every q (local or offset), every derivative 0."""
        h = x[:, 0]; cols = []
        for j, (kind, _) in enumerate(self.lay):
            cols.append(h if kind == "h" else h ** 3 if kind == "q" else x[:, j] if kind in ("Re", "Ca", "ang")
                        else torch.zeros_like(h))
        return torch.stack(cols, 1)

    def forward(self, h, q, hx, qx, hxx, p, Re, cotb, ex=None):
        Re_, Ca, ang = self.raw(p)
        if self.n_ex:
            x = torch.cat([torch.stack([h, q, hx, qx, hxx], 1), ex.to(h.dtype), torch.stack([Re_, Ca, ang], 1)], 1)
            S = self.Nx(x) - (self.Nx(self.flat_rows(x)) if self.flat else 0.0)
            return S, torch.zeros_like(S)
        z = torch.zeros_like(h)
        S = self.N(h, q, hx, qx, hxx, Re_, Ca, ang)
        if self.flat: S = S - self.N(h, h ** 3, z, z, z, Re_, Ca, ang)
        return S, torch.zeros_like(S)

    def linear_g(self, p):
        """g_j = dS/du_j at h = q = 1 (every derivative 0) for parameter features p (n, 3); columns as self.lay."""
        Re_, Ca, ang = self.raw(p)
        n = p.shape[0]
        x0 = torch.zeros(n, len(self.lay), dtype=p.dtype, device=p.device)
        for j, (kind, _) in enumerate(self.lay):
            if kind in ("h", "q"):
                x0[:, j] = 1.0
        x0[:, -3] = Re_; x0[:, -2] = Ca; x0[:, -1] = ang
        x0 = x0.detach().requires_grad_(True)
        S = self.Nx(x0) - self.Nx(self.flat_rows(x0))
        return torch.autograd.grad(S.sum(), x0, create_graph=True)[0]

    def linear(self, p, Re, cotb):
        if self.n_ex:
            raise NotImplementedError("FlatExactMLP with neighbourhood inputs: use linear_g and losses.lin_loss_g")
        single = p.dim() == 1
        P = p[None, :] if single else p
        n = P.shape[0]
        mk = lambda v: torch.full((n,), v, dtype=P.dtype, device=P.device, requires_grad=True)
        h, q, hx, qx, hxx = mk(1.0), mk(1.0), mk(0.0), mk(0.0), mk(0.0)
        S, _ = self.forward(h, q, hx, qx, hxx, P, Re, cotb)
        a, bf, cf, df = torch.autograd.grad(S.sum(), (q, hx, qx, hxx), create_graph=True)
        z = torch.zeros_like(a)
        out = dict(Fh=z, Fq=z, kap=z, g1=z, g2=z, g3=z, a=a, b=bf, c=cf, d=df, bf=bf, cf=cf, df=df)
        return {k: v[0] for k, v in out.items()} if single else out

    def discriminant(self, h, q, p, Re, cotb):
        u = q / h
        return 4 * plav_h(h, Re, cotb) + 0 * u          # flux unchanged: Lavalle (Phi = 1)

    def set_scales(self, X, ys):
        """X: (n, nin) raw inputs of the training data; ys: output scale (rms of S)."""
        self.xm.copy_(X.mean(0)); self.xs.copy_(X.std(0).clamp_min(1e-6)); self.ys.fill_(float(ys))


def load_run(run_dir, dtype=torch.float64):
    """Model of a training run directory (config.json + model.pt), in double precision on CPU."""
    import json, os
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if cfg.get("model", "v1") == "mlp":
        m = FlatExactMLP(cfg.get("mlp_width", 64), cfg.get("mlp_depth", 2), cfg.get("nbr", "none"), cfg.get("sigma", 0.5),
                         cfg.get("inputs", "all"), not cfg.get("no_flat", False))
    else:
        m = StructuredV1(cfg["width"], cfg["depth"], use_g3=not cfg["no_g3"])
    m.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu"))
    return m.to(dtype), cfg
