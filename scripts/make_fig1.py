"""Fig. 1 (round 2): computational scheme of the trolley - two-rope - beam system, redrawn as a vector line
drawing with three views:
  (a) oblique view with the fixed frame OXYZ and the frame Cxyz moving with the trolley,
  (b) vertical longitudinal plane X-Z (planar motion): swing angle phi, alpha = x_CoM / l, forces F and F_d,
  (c) horizontal plane X-Y (plan view): x_CoM, y_CoM and theta.
x_CoM is measured along x (parallel to X, the rail direction) and y_CoM along y (parallel to Y), as in
Sect. 2.1.1 and in the plant (sim/plant.py: x_CoM = X - x_T, y_CoM = Y). Displacements are exaggerated.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Arc, FancyArrowPatch

FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 11,
                     'savefig.dpi': 400})
LW, LWT, LWD = 1.5, 0.8, 1.1          # main lines, thin lines (dimensions), dashed lines
FS, FSS = 12.5, 11                    # label font sizes
GREY = '0.45'


def arrow(ax, p, q, lw=LWT, color='k', ms=9, style='-|>', **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, **kw))


def dim(ax, p, q, label, off=(0, 0), lpos=0.5, rot=0, fs=FSS, ha='center', va='center', color='k'):
    """Dimension line with arrows at both ends and a label at the fraction lpos (offset off)."""
    arrow(ax, p, q, style='<|-|>', color=color, ms=8)
    x = p[0] + lpos * (q[0] - p[0]) + off[0]
    y = p[1] + lpos * (q[1] - p[1]) + off[1]
    ax.text(x, y, label, fontsize=fs, rotation=rot, ha=ha, va=va, color=color,
            bbox=dict(fc='white', ec='none', pad=0.6))


def line(ax, pts, **kw):
    pts = np.asarray(pts, float)
    kw.setdefault('color', 'k')
    kw.setdefault('lw', LW)
    ax.plot(pts[:, 0], pts[:, 1], solid_capstyle='butt', **kw)


def hatch_rail(ax, x0, x1, y, h=0.18, step=0.22):
    line(ax, [(x0, y), (x1, y)], lw=LW)
    for x in np.arange(x0 + 0.05, x1, step):
        line(ax, [(x, y), (x + h * 0.7, y + h)], lw=0.6)


# ---------------------------------------------------------------------------------------------
# (a) oblique view
# ---------------------------------------------------------------------------------------------
K_OBL, BETA = 0.75, np.radians(38.0)


def P(X, Y, Z):
    return np.array([X + K_OBL * Y * np.cos(BETA), Z + K_OBL * Y * np.sin(BETA)])


def panel_a(ax):
    a, l, xT = 2.2, 6.0, 4.0
    zb = -l                               # beam rope-attachment level
    xc, yc, th = 1.25, 2.9, np.radians(17.0)
    # fixed frame OXYZ
    O = P(0, 0, 0)
    arrow(ax, O, P(8.9, 0, 0), lw=LWT, ms=10, ls=(0, (5, 3)))
    arrow(ax, O, P(0, 0, 1.75), lw=LWT, ms=10, ls=(0, (5, 3)))
    arrow(ax, O, P(0, 1.9, 0), lw=LWT, ms=10, ls=(0, (5, 3)))
    ax.text(*(O + (-0.15, -0.38)), 'O', fontsize=FS, ha='center')
    ax.text(*(P(8.9, 0, 0) + (0.05, -0.42)), '$X$', fontsize=FS, ha='center')
    ax.text(*(P(0, 0, 1.75) + (-0.33, -0.12)), '$Z$', fontsize=FS)
    ax.text(*(P(0, 1.9, 0) + (0.06, 0.05)), '$Y$', fontsize=FS)
    # traverse (trolley) DE
    bar = [P(xT - a - 0.35, 0, 0), P(xT + a + 0.35, 0, 0), P(xT + a + 0.35, 0, 0.42), P(xT - a - 0.35, 0, 0.42)]
    ax.add_patch(Polygon(bar, closed=True, fc='0.93', ec='k', lw=LW))
    E, D, K = P(xT - a, 0, 0), P(xT + a, 0, 0), P(xT, 0, 0.21)
    for pt in (E, D):
        ax.add_patch(Circle(pt + (0, -0.08), 0.08, fc='white', ec='k', lw=LWT))
    ax.add_patch(Circle(K, 0.09, fc='white', ec='k', lw=LWT))
    ax.text(*(E + (-0.05, 0.62)), '$E$', fontsize=FS, ha='center')
    ax.text(*(D + (0.05, 0.62)), '$D$', fontsize=FS, ha='center')
    ax.text(*(K + (0.22, 0.30)), '$K$', fontsize=FS)
    # drive force F
    arrow(ax, P(xT + a + 0.4, 0, 0.21), P(xT + a + 1.55, 0, 0.21), lw=1.3, ms=12)
    ax.text(*(P(xT + a + 1.0, 0, 0.21) + (0.0, 0.18)), '$F$', fontsize=FS, ha='center', va='bottom')
    # x_T dimension
    yd = 1.95
    line(ax, [P(xT, 0, 0.45), P(xT, 0, yd + 0.15)], lw=LWT)
    dim(ax, P(0, 0, yd), P(xT, 0, yd), r'$x_\mathrm{T}$', off=(0, 0.26))
    # beam AB at rest and ropes
    A, B, C = P(xT - a, 0, zb), P(xT + a, 0, zb), P(xT, 0, zb)
    beam = [P(xT - a - 0.35, 0, zb), P(xT + a + 0.35, 0, zb), P(xT + a + 0.35, 0, zb - 0.38), P(xT - a - 0.35, 0, zb - 0.38)]
    ax.add_patch(Polygon(beam, closed=True, fc='0.93', ec='k', lw=LW))
    line(ax, [E + (0, -0.16), A], lw=LW)
    line(ax, [D + (0, -0.16), B], lw=LW)
    for pt in (A, B):
        ax.add_patch(Circle(pt, 0.07, fc='white', ec='k', lw=LWT, zorder=4))
    ax.add_patch(Circle(C, 0.07, fc='k', ec='k', lw=LWT, zorder=5))
    ax.text(*(A + (-0.05, -0.82)), '$A$', fontsize=FS, ha='center')
    ax.text(*(B + (0.05, -0.82)), '$B$', fontsize=FS, ha='center')
    ax.text(*(C + (-0.42, -0.80)), '$C$', fontsize=FS, ha='center')
    ax.text(*(P(xT - a, 0, -l / 2) + (-0.38, 0)), '$l$', fontsize=FS, ha='center')
    ax.text(*(P(xT + a, 0, -l / 2) + (0.36, 0)), '$l$', fontsize=FS, ha='center')
    # KC axis
    line(ax, [K + (0, -0.1), C], lw=LWT, ls=(0, (8, 3, 1.5, 3)), color=GREY)
    # moving frame Cxyz (origin C, axes parallel to X, Y, Z)
    arrow(ax, C, P(xT + 4.6, 0, zb), lw=LWT, ms=9)
    arrow(ax, C, P(xT, 5.6, zb), lw=LWT, ms=9)
    arrow(ax, C, P(xT, 0, zb + 1.9), lw=LWT, ms=9)
    ax.text(*(P(xT + 4.6, 0, zb) + (0.0, -0.40)), '$x$', fontsize=FS, ha='center')
    ax.text(*(P(xT, 5.6, zb) + (0.10, -0.05)), '$y$', fontsize=FS)
    ax.text(*(P(xT, 0, zb + 1.9) + (-0.38, -0.25)), '$z$', fontsize=FS)
    # displaced beam (centre C1, rotated by theta about the vertical) and ropes, dashed
    e = np.array([np.cos(th), np.sin(th)])
    n = np.array([-np.sin(th), np.cos(th)])
    c1 = np.array([xT + xc, yc])
    w = 0.32
    corners = [c1 - (a + 0.35) * e - w * n, c1 + (a + 0.35) * e - w * n, c1 + (a + 0.35) * e + w * n,
               c1 - (a + 0.35) * e + w * n]
    A1, B1 = c1 - a * e, c1 + a * e
    pA1, pB1 = P(A1[0], A1[1], zb), P(B1[0], B1[1], zb)
    line(ax, [E + (0, -0.16), pA1], lw=LWD, ls=(0, (5, 3)))
    line(ax, [D + (0, -0.16), pB1], lw=LWD, ls=(0, (5, 3)))
    # displaced beam, drawn by its axis A1B1 (extended by the beam overhang)
    line(ax, [P(*(c1 - (a + 0.35) * e), zb), P(*(c1 + (a + 0.35) * e), zb)], lw=2.6, ls=(0, (4, 2.5)))
    for pt in (pA1, pB1):
        ax.add_patch(Circle(pt, 0.07, fc='white', ec='k', lw=LWT, zorder=6))
    C1 = P(c1[0], c1[1], zb)
    ax.add_patch(Circle(C1, 0.075, fc='k', ec='k', zorder=6))
    ax.text(*(C1 + (-0.05, 0.42)), '$C_1$', fontsize=FS, ha='center')
    # horizontal displacement of the centre of mass, decomposed in the plane through C:
    # x_CoM along x (parallel to X), then y_CoM along y (parallel to Y)
    Px = P(xT + xc, 0, zb)
    arrow(ax, C, Px, lw=1.6, ms=10, color='k', zorder=5)
    arrow(ax, Px, C1, lw=1.6, ms=10, color='k', zorder=5)
    ax.text(*(0.5 * (C + Px) + (0.22, -0.80)), r'$x_\mathrm{CoM}$', fontsize=FSS, ha='center',
            bbox=dict(fc='white', ec='none', pad=0.4))
    ax.text(*(0.5 * (Px + C1) + (0.42, -0.22)), r'$y_\mathrm{CoM}$', fontsize=FSS, ha='left',
            bbox=dict(fc='white', ec='none', pad=0.4))
    line(ax, [P(xT, yc, zb), C1], lw=LWT, ls=':', color='k')
    # theta between a line through C1 parallel to x and the beam axis
    r = 2.3
    line(ax, [C1, P(c1[0] + 2.9, c1[1], zb)], lw=LWT, ls=(0, (2, 2)))
    tt = np.linspace(0, th, 30)
    arc = np.array([P(c1[0] + r * np.cos(t), c1[1] + r * np.sin(t), zb) for t in tt])
    ax.plot(arc[:, 0], arc[:, 1], color='k', lw=1.0)
    ax.text(*(P(c1[0] + r + 0.1, c1[1] + 0.35, zb) + (0.12, 0.0)), r'$\theta$', fontsize=FS, va='center')
    # 2a
    z2 = zb - 1.95
    line(ax, [A + (0, -0.42), P(xT - a, 0, z2 - 0.12)], lw=LWT)
    line(ax, [B + (0, -0.42), P(xT + a, 0, z2 - 0.12)], lw=LWT)
    dim(ax, P(xT - a, 0, z2), P(xT + a, 0, z2), '$2a$', off=(0, -0.32))
    ax.set_xlim(-0.6, 10.9)
    ax.set_ylim(zb - 2.6, 2.75)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_anchor('N')
    ax.text(0.0, 1.0, '(a)', transform=ax.transAxes, fontsize=FS, va='top')


# ---------------------------------------------------------------------------------------------
# (b) vertical longitudinal plane X-Z
# ---------------------------------------------------------------------------------------------
def panel_b(ax):
    a, l, xT = 2.2, 6.0, 0.0
    phi = np.radians(17.0)
    # rail and trolley (traverse DE) with wheels
    hatch_rail(ax, xT - a - 1.0, xT + a + 1.6, 0.68)
    body = [(xT - a - 0.35, 0), (xT + a + 0.35, 0), (xT + a + 0.35, 0.42), (xT - a - 0.35, 0.42)]
    ax.add_patch(Polygon(body, closed=True, fc='0.93', ec='k', lw=LW))
    for xw in (xT - a + 0.2, xT + a - 0.2):
        ax.add_patch(Circle((xw, 0.555), 0.125, fc='white', ec='k', lw=LWT))
    E, D, K = np.array([xT - a, 0.0]), np.array([xT + a, 0.0]), np.array([xT, 0.0])
    ax.text(*(E + (-0.42, -0.42)), '$E$', fontsize=FS, ha='center')
    ax.text(*(D + (0.45, -0.42)), '$D$', fontsize=FS, ha='center')
    ax.add_patch(Circle(K, 0.075, fc='white', ec='k', lw=LWT, zorder=5))
    ax.text(*(K + (-0.05, 0.12)), '$K$', fontsize=FSS, ha='center', va='bottom')
    arrow(ax, (xT + a + 0.4, 0.21), (xT + a + 1.45, 0.21), lw=1.3, ms=12)
    ax.text(xT + a + 1.55, 0.21, '$F$', fontsize=FS, ha='left', va='center')
    # rest position (dashed)
    zr = -l
    for pt in (E, D):
        line(ax, [pt, (pt[0], zr)], lw=LWD, ls=(0, (5, 3)), color=GREY)
    ax.add_patch(Circle((xT, zr - 0.18), 0.065, fc='white', ec=GREY, lw=LWT, zorder=4))
    ax.text(xT - 0.35, zr - 0.45, '$C$', fontsize=FSS, ha='center', va='center', color=GREY)
    # displaced position: ropes parallel, inclined by phi; beam translated by x_CoM = l sin(phi)
    s, c = np.sin(phi), np.cos(phi)
    A1, B1 = E + l * np.array([s, -c]), D + l * np.array([s, -c])
    line(ax, [E, A1], lw=LW)
    line(ax, [D, B1], lw=LW)
    zb = A1[1]
    ax.add_patch(Polygon([(A1[0] - 0.35, zb), (B1[0] + 0.35, zb), (B1[0] + 0.35, zb - 0.36),
                          (A1[0] - 0.35, zb - 0.36)], closed=True, fc='0.93', ec='k', lw=LW))
    C1 = np.array([xT + l * s, zb - 0.18])
    ax.add_patch(Circle(C1, 0.065, fc='k', ec='k', zorder=5))
    ax.text(C1[0] + 0.42, C1[1] + 0.38, '$C_1$', fontsize=FS, ha='center')
    ax.text(A1[0] - 0.05, zb + 0.30, '$A$', fontsize=FS, ha='right', va='bottom')
    ax.text(B1[0] + 0.10, zb + 0.30, '$B$', fontsize=FS, ha='left', va='bottom')
    # line K - C1 (same inclination phi in planar motion)
    line(ax, [K, (C1[0], C1[1] + 0.18)], lw=LWT, ls=(0, (8, 3, 1.5, 3)))
    line(ax, [K, (K[0], zr - 0.10)], lw=LWT, ls=(0, (2, 2)), color=GREY)
    for ctr, rr in ((E, 1.9), (K, 2.7)):
        ax.add_patch(Arc(ctr, 2 * rr, 2 * rr, angle=-90, theta1=0, theta2=np.degrees(phi), lw=1.0))
    ax.text(E[0] + 0.30, -2.25, r'$\varphi$', fontsize=FS, ha='center')
    ax.text(K[0] + 0.42, -3.05, r'$\varphi$', fontsize=FS, ha='center')
    ax.text(*(0.5 * (D + B1) + (0.42, 0.0)), '$l$', fontsize=FS, ha='center')
    # external force on the beam
    arrow(ax, (B1[0] + 0.40, zb - 0.18), (B1[0] + 1.55, zb - 0.18), lw=1.3, ms=12, color='k')
    ax.text(B1[0] + 1.0, zb - 0.38, r'$F_\mathrm{d}$', fontsize=FS, ha='center', va='top')
    # x_CoM dimension below the beams
    zd = zr - 0.95
    line(ax, [(xT, zr - 0.40), (xT, zd - 0.12)], lw=LWT, color=GREY)
    line(ax, [(C1[0], zb - 0.40), (C1[0], zd - 0.12)], lw=LWT)
    dim(ax, (xT, zd), (C1[0], zd), r'$x_\mathrm{CoM}=l\,\sin\varphi$', off=(0.0, -0.42), fs=FSS)
    ax.text(xT + 3.2, -l - 1.32, r'$\alpha=x_\mathrm{CoM}/l\approx\varphi$', fontsize=FSS, ha='left', va='center')
    # axes
    o = np.array([xT - a - 1.05, -l + 0.75])
    arrow(ax, o, o + (0.95, 0), lw=LWT, ms=9)
    arrow(ax, o, o + (0, 0.95), lw=LWT, ms=9)
    ax.text(*(o + (1.05, -0.05)), '$X$', fontsize=FSS, va='center')
    ax.text(*(o + (-0.05, 1.08)), '$Z$', fontsize=FSS, ha='center')
    ax.set_xlim(xT - a - 1.3, xT + a + 4.6)
    ax.set_ylim(zr - 1.75, 1.6)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.text(0.0, 1.0, '(b)', transform=ax.transAxes, fontsize=FS, va='top')


# ---------------------------------------------------------------------------------------------
# (c) horizontal plane X-Y (plan view, from above)
# ---------------------------------------------------------------------------------------------
def panel_c(ax):
    a, xT = 2.2, 0.0
    xc, yc, th = 1.0, 1.25, np.radians(16.0)
    w = 0.26
    # beam at rest (dashed, below the traverse) and traverse DE
    ax.add_patch(Polygon([(xT - a - 0.35, -w), (xT + a + 0.35, -w), (xT + a + 0.35, w), (xT - a - 0.35, w)],
                         closed=True, fill=False, ec=GREY, lw=LWD, ls=(0, (5, 3))))
    ax.add_patch(Polygon([(xT - a - 0.35, -0.12), (xT + a + 0.35, -0.12), (xT + a + 0.35, 0.12),
                          (xT - a - 0.35, 0.12)], closed=True, fc='0.80', ec='k', lw=LW))
    E, D = np.array([xT - a, 0.0]), np.array([xT + a, 0.0])
    for pt in (E, D):
        ax.add_patch(Circle(pt, 0.075, fc='white', ec='k', lw=LWT, zorder=5))
    ax.text(E[0] - 0.05, -0.62, '$E$', fontsize=FS, ha='center')
    ax.text(D[0] + 0.05, -0.62, '$D$', fontsize=FS, ha='center')
    ax.text(xT - 0.42, -0.60, r'$K,\,C$', fontsize=FSS, ha='center')
    ax.add_patch(Circle((xT, 0), 0.06, fc='k', ec='k', zorder=6))
    arrow(ax, (xT + a + 0.45, 0.0), (xT + a + 1.5, 0.0), lw=1.3, ms=12)
    ax.text(xT + a + 0.98, 0.14, '$F$', fontsize=FS, ha='center', va='bottom')
    # moving axes x, y through C
    arrow(ax, (xT, 0), (xT + a + 0.25, 0) if False else (xT, 2.75), lw=LWT, ms=9)
    ax.text(xT - 0.22, 2.62, '$y$', fontsize=FS, ha='center')
    line(ax, [(xT, 0), (xT + 0.0, 0)], lw=LWT)
    # displaced beam
    e, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    c1 = np.array([xT + xc, yc])
    corners = [c1 - (a + 0.35) * e - w * n, c1 + (a + 0.35) * e - w * n, c1 + (a + 0.35) * e + w * n,
               c1 - (a + 0.35) * e + w * n]
    ax.add_patch(Polygon(corners, closed=True, fc='0.93', ec='k', lw=LW, zorder=3))
    A1, B1 = c1 - a * e, c1 + a * e
    for pt in (A1, B1):
        ax.add_patch(Circle(pt, 0.07, fc='white', ec='k', lw=LWT, zorder=6))
    line(ax, [E, A1], lw=LWD, ls=(0, (5, 3)), zorder=4)
    line(ax, [D, B1], lw=LWD, ls=(0, (5, 3)), zorder=4)
    ax.add_patch(Circle(c1, 0.065, fc='k', ec='k', zorder=7))
    ax.text(c1[0] - 0.12, c1[1] + 0.42, '$C_1$', fontsize=FS, ha='center', zorder=8)
    ax.text(*(A1 + (-0.42, 0.25)), '$A$', fontsize=FS, ha='center')
    ax.text(*(B1 + (0.05, 0.45)), '$B$', fontsize=FS, ha='center')
    # theta
    line(ax, [c1, c1 + (a + 0.9, 0)], lw=LWT, ls=(0, (2, 2)), zorder=4)
    ax.add_patch(Arc(c1, 2 * 1.35, 2 * 1.35, angle=0, theta1=0, theta2=np.degrees(th), lw=1.0, zorder=8))
    ax.text(c1[0] + 1.48, c1[1] + 0.06, r'$\theta$', fontsize=FS, zorder=8, va='bottom',
            bbox=dict(fc='0.93', ec='none', pad=0.2))
    # x axis drawn after the dashed beam outline
    arrow(ax, (xT, 0), (xT + a + 3.35, 0) if False else (xT + 5.0, -1.25) if False else (xT + 5.1, 0),
          lw=LWT, ms=9)
    ax.text(xT + 5.1, -0.40, '$x$', fontsize=FS, ha='center')
    # x_CoM (parallel to x) and y_CoM (parallel to y)
    yd = -1.25
    line(ax, [(xT, -0.15), (xT, yd - 0.12)], lw=LWT)
    line(ax, [(c1[0], c1[1] - 0.05), (c1[0], yd - 0.12)], lw=LWT, ls=':')
    dim(ax, (xT, yd), (c1[0], yd), r'$x_\mathrm{CoM}$', off=(0.0, -0.36))
    xd = xT - a - 0.95
    line(ax, [(c1[0], c1[1]), (xd - 0.12, c1[1])], lw=LWT, ls=':')
    line(ax, [(xT - a - 0.45, 0.0), (xd - 0.12, 0.0)], lw=LWT)
    dim(ax, (xd, 0), (xd, c1[1]), r'$y_\mathrm{CoM}$', off=(-0.30, 0.0), rot=90)
    # fixed axes
    o = np.array([xT + a + 2.2, 1.65])
    arrow(ax, o, o + (0.95, 0), lw=LWT, ms=9)
    arrow(ax, o, o + (0, 0.95), lw=LWT, ms=9)
    ax.text(*(o + (1.05, -0.03)), '$X$', fontsize=FSS, va='center')
    ax.text(*(o + (0.0, 1.10)), '$Y$', fontsize=FSS, ha='center')
    ax.set_xlim(xT - a - 1.55, xT + a + 3.35)
    ax.set_ylim(-1.95, 3.15)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.text(0.0, 1.0, '(c)', transform=ax.transAxes, fontsize=FS, va='top')


if __name__ == '__main__':
    fig = plt.figure(figsize=(6.3, 5.6))
    axa = fig.add_axes([0.0, 0.37, 0.50, 0.63])
    axb = fig.add_axes([0.53, 0.37, 0.47, 0.63])
    axc = fig.add_axes([0.17, 0.0, 0.66, 0.35])
    axb.set_anchor('N')
    panel_a(axa)
    panel_b(axb)
    panel_c(axc)
    out = os.path.join(FIG, 'Fig1_scheme.png')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.03)
    print('saved', out)
