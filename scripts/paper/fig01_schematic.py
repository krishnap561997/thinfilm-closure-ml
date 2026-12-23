"""Figure 1: (a) falling film on an incline (h(x, t), q(x, t), beta, g, x along the wall); (b) workflow: DNS ->
filtered depth-integrated fields -> paired closure target S = -(dM_x + dT_w) -> constrained MLP -> ROM with safeguard -> tests."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from style import apply, save, W1, panel, BLUE, ORANGE, GREY

def box(ax, x, y, w, h, text, fc, fs=7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fc, ec="0.25", lw=0.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.7, color="0.2"))


def main():
    apply()
    fig = plt.figure(figsize=(W1, 2.5))
    a = fig.add_axes([0.0, 0.05, 0.40, 0.9]); b = fig.add_axes([0.42, 0.0, 0.58, 1.0])
    # (a) film on a wall inclined at beta to the horizontal; x along the wall, y normal to it
    beta = np.deg2rad(25); c, s_ = np.cos(beta), np.sin(beta)
    def T(px, py):  # wall frame -> page, wall starts at (0, Y0) and descends to the right
        return px * c - py * (-s_) * 0 + py * s_ * 1.0, 4.2 - px * s_ + py * c
    x = np.linspace(0, 10, 500)
    h = 0.6 + 0.9 * np.exp(-((x - 6.0) / 1.1) ** 2) * (1 + 0.8 * np.tanh(1.5 * (x - 6.0))) / 1.8
    h = 0.6 + 0.75 * np.exp(-((x - 6.0) / 1.0) ** 2 * np.where(x > 6.0, 6.0, 1.0)) \
        - 0.12 * np.exp(-((x - 6.9) / 0.25) ** 2) + 0.05 * np.sin(2 * np.pi * x / 1.3) * np.clip(x / 4.0, 0, 1) * (x < 4.2)
    wx, wy = T(np.r_[x, x[::-1]], np.r_[np.zeros_like(x), -0.3 * np.ones_like(x)])
    a.add_patch(Polygon(np.c_[wx, wy], closed=True, fc="0.85", ec="0.3", lw=0.6, hatch="////"))
    fx, fy = T(np.r_[x, x[::-1]], np.r_[h, np.zeros_like(x)])
    a.add_patch(Polygon(np.c_[fx, fy], closed=True, fc="#cfe2f8", ec="none"))
    sx, sy = T(x, h); a.plot(sx, sy, color=BLUE, lw=1.0)
    # x and y axes at the inlet end
    o = np.array(T(0.4, -0.3)); ex = np.array([c, -s_]) * 1.5; ey = np.array([s_, c]) * 1.2
    arrow(a, o - ey * 0.0 + np.array([0, -0.15]) , o + ex + np.array([0, -0.15])); a.text(*(o + ex + np.array([0.05, -0.55])), r"$x$")
    # h(x,t) double arrow at the crest
    xc = x[np.argmax(h)]; p0 = T(xc, 0.0); p1 = T(xc, h.max())
    a.annotate("", p1, p0, arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))
    a.text(p1[0] + 0.15, p1[1] + 0.05, r"$h(x,t)$", fontsize=8)
    # q(x,t) arrow inside the film, label above the surface
    q0, q1 = T(1.4, 0.3), T(3.0, 0.3); arrow(a, q0, q1)
    qa = T(1.6, 0.95); a.text(qa[0], qa[1], r"$q(x,t)$", fontsize=8)
    # gravity
    arrow(a, (8.6, 4.4), (8.6, 3.3)); a.text(8.75, 3.75, r"$g$")
    # beta at the lower end: horizontal ground line and the wall underside
    e = np.array(T(10.0, -0.3)); a.plot([e[0] - 3.2, e[0] + 0.3], [e[1], e[1]], color="0.3", lw=0.6)
    th = np.linspace(np.pi - beta, np.pi, 30); r = 2.0
    a.plot(e[0] + r * np.cos(th), e[1] + r * np.sin(th), color="0.3", lw=0.6)
    a.text(e[0] - r - 0.55, e[1] + 0.12, r"$\beta$")
    a.set_xlim(-0.3, 10.0); a.set_ylim(-0.6, 5.2); a.set_aspect("equal"); a.axis("off"); panel(a, "a", x=0.06, y=0.95)
    # (b) workflow
    b.set_xlim(0, 1); b.set_ylim(-0.03, 0.97); b.axis("off")
    W, H = 0.42, 0.17
    box(b, 0.25, 0.86, W, H, "two-phase DNS\n22 training cases", "#eeeeee")
    box(b, 0.25, 0.60, W, H, r"depth-integrate" + "\n" + r"$\to h,\ q,\ \int u^2\,\mathrm{d}y,\ \tau_w$", "#eeeeee")
    box(b, 0.25, 0.34, W, H, r"closure target" + "\n" + r"$S=-(\Delta M_x+\Delta T_w)$", "#fde3d6")
    box(b, 0.25, 0.08, W, H, r"$S=\mathrm{MLP}(h,q,h_x,q_x,h_{xx};\mathbf{p})$" + "\n" + r"$+\,e(\mathbf{p})\,q_{xx}$, $\mathbf{p}=(\mathit{Re},\mathit{Ca},\beta)$", "#d6e6fa", fs=6.2)
    box(b, 0.76, 0.08, W, H, r"flat-film exact," + "\n" + r"OS penalty, full band", "#d6e6fa")
    box(b, 0.76, 0.34, W, H, r"ROM: Lavalle $+\,S$" + "\n" + r"safeguard", "#d6e6fa")
    box(b, 0.76, 0.66, W, 0.3, r"tests" + "\n" + r"OS dispersion" + "\n" + r"periodic waves" + "\n" + "broadband (held out)", "#e3f1e3")
    for p, q in (((0.25, 0.77), (0.25, 0.69)), ((0.25, 0.51), (0.25, 0.43)), ((0.25, 0.25), (0.25, 0.17)),
                 ((0.46, 0.08), (0.55, 0.08)), ((0.76, 0.17), (0.76, 0.25)), ((0.76, 0.43), (0.76, 0.51))):
        arrow(b, p, q)
    panel(b, "b", x=-0.01, y=0.93)
    save(fig, "fig01_schematic")


if __name__ == "__main__":
    main()
