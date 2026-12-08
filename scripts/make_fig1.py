"""Fig. 1: computational scheme of the trolley - two-rope - beam system (vector line drawing, three views).

  (a) oblique view: fixed frame OXYZ, frame Cxyz moving with the trolley, displacement of the beam centre of
      mass from C to C1 decomposed into x_CoM (along x) and y_CoM (along y);
  (b) vertical longitudinal plane X-Z (planar motion): swing angle phi, alpha = x_CoM / l, forces F and F_d;
  (c) horizontal plane X-Y (plan view): x_CoM, y_CoM and theta.
x_CoM is measured along x (parallel to X, the rail) and y_CoM along y (parallel to Y), as in Sect. 2.1.1 and in
sim/plant.py (x_CoM = X - x_T, y_CoM = Y). Displacements and angles are exaggerated.

Drawing rules: no two lines run along the same path (axes are hidden behind filled bodies where they would
coincide with an outline), and no label touches a line, a body, or another label. The rules are checked
automatically after drawing (check_collisions); the script fails if a collision is found.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Arc, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox

FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 11,
                     'savefig.dpi': 400, 'lines.solid_capstyle': 'butt'})
LW, LWT, LWD = 1.4, 0.75, 1.0          # outlines, thin lines (axes, dimensions), dashed lines
FS, FSS = 11.5, 10.5
GREY = '0.45'
FILL = '0.90'
DASH = (0, (5, 3))
DOT = (0, (1, 2))
CENTER = (0, (8, 3, 1.5, 3))


# ------------------------------------------------------------------------------------------------
# primitives
# ------------------------------------------------------------------------------------------------
def arrow(ax, p, q, lw=LWT, color='k', ms=9, style='-|>', z=3, **kw):
    a = FancyArrowPatch(tuple(p), tuple(q), arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                        shrinkA=0, shrinkB=0, zorder=z, **kw)
    ax.add_patch(a)
    return a


def line(ax, pts, lw=LWT, color='k', ls='-', z=2):
    pts = np.asarray(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], lw=lw, color=color, ls=ls, zorder=z)


def text(ax, xy, s, fs=FS, ha='center', va='center', color='k', gid=None, rot=0):
    t = ax.text(xy[0], xy[1], s, fontsize=fs, ha=ha, va=va, color=color, rotation=rot, zorder=10)
    if gid:
        t.set_gid(gid)
    return t


def body(ax, pts, fc=FILL, ec='k', lw=LW, z=4, ls='-'):
    ax.add_patch(Polygon(pts, closed=True, fc=fc if fc is not None else 'none', ec=ec, lw=lw, zorder=z, ls=ls,
                         fill=fc is not None))


def joint(ax, xy, r=0.075, fc='white', z=6):
    ax.add_patch(Circle(xy, r, fc=fc, ec='k', lw=LWT, zorder=z))


def dimension(ax, p, q, label, side, fs=FSS):
    """Dimension line p-q with arrowheads; the label is placed beside the line (never on it).
    side: offset of the label centre from the midpoint of the line (data units)."""
    arrow(ax, p, q, style='<|-|>', ms=8)
    m = 0.5 * (np.asarray(p, float) + np.asarray(q, float))
    return text(ax, m + np.asarray(side), label, fs=fs)


def panel_label(ax, s):
    t = ax.text(0.0, 1.0, s, transform=ax.transAxes, fontsize=FS, va='top', ha='left')
    t.set_gid('panel')


# ------------------------------------------------------------------------------------------------
# (a) oblique view (cabinet projection)
# ------------------------------------------------------------------------------------------------
K_OBL, BETA = 0.6, np.radians(35.0)


def P(X, Y, Z):
    return np.array([X + K_OBL * Y * np.cos(BETA), Z + K_OBL * Y * np.sin(BETA)])


def panel_a(ax):
    a, xT, h = 2.2, 4.4, 0.17                 # half rope spacing, trolley position, half height of the bars
    zb = -6.3                                 # beam centre line (rope length about 6 to the beam top)
    xc, yc = 1.3, 3.6                         # displacement of the centre of mass (exaggerated)
    th = np.radians(15.0)
    # fixed frame OXYZ (the X axis runs behind the traverse, which is drawn on top of it)
    O = P(0, 0, 0)
    arrow(ax, O, P(9.6, 0, 0), ls=DASH, z=1)
    arrow(ax, O, P(0, 0, 2.1), ls=DASH, z=1)
    arrow(ax, O, P(0, 2.2, 0), ls=DASH, z=1)
    text(ax, O + (-0.12, -0.42), 'O')
    text(ax, P(9.6, 0, 0) + (0.05, -0.38), '$X$')
    text(ax, P(0, 0, 2.1) + (-0.32, 0.0), '$Z$')
    text(ax, P(0, 2.2, 0) + (0.22, 0.12), '$Y$')
    # traverse DE (centred on the X axis), attachment points E, D below it, centre K
    body(ax, [P(xT - a - 0.35, 0, -h), P(xT + a + 0.35, 0, -h), P(xT + a + 0.35, 0, h), P(xT - a - 0.35, 0, h)])
    E, D = P(xT - a, 0, -h - 0.09), P(xT + a, 0, -h - 0.09)
    joint(ax, E)
    joint(ax, D)
    K = P(xT, 0, 0)
    joint(ax, K, r=0.085)
    text(ax, P(xT - a, 0, h) + (-0.05, 0.36), '$E$')
    text(ax, P(xT + a, 0, h) + (0.05, 0.36), '$D$')
    text(ax, P(xT, 0, h) + (0.45, 0.42), '$K$')
    # drive force
    arrow(ax, P(xT + a + 0.45, 0, 0.0) + (0, 0.42), P(xT + a + 1.6, 0, 0.0) + (0, 0.42), lw=1.3, ms=12)
    text(ax, P(xT + a + 1.02, 0, 0) + (0, 0.78), '$F$')
    # x_T: from the Z axis (used as extension line) to the extension line through K
    zd = 1.35
    line(ax, [P(xT, 0, h + 0.12), P(xT, 0, zd + 0.15)])
    dimension(ax, P(0, 0, zd), P(xT, 0, zd), r'$x_\mathrm{T}$', side=(0.0, 0.3))
    # beam AB at rest; ropes; centre C on the beam centre line
    zt = zb + h
    body(ax, [P(xT - a - 0.35, 0, zb - h), P(xT + a + 0.35, 0, zb - h), P(xT + a + 0.35, 0, zb + h),
              P(xT - a - 0.35, 0, zb + h)])
    A, B = P(xT - a, 0, zt), P(xT + a, 0, zt)
    line(ax, [E + (0, -0.075), A], lw=LW, z=3)
    line(ax, [D + (0, -0.075), B], lw=LW, z=3)
    joint(ax, A)
    joint(ax, B)
    C = P(xT, 0, zb)
    text(ax, P(xT - a, 0, zb - h) + (-0.4, -0.38), '$A$')
    text(ax, P(xT + a, 0, zb - h) + (0.4, -0.38), '$B$')
    text(ax, P(xT, 0, zb - h) + (-0.38, -0.4), '$C$')
    text(ax, P(xT - a, 0, -3.2) + (-0.33, 0), '$l$')
    text(ax, P(xT + a, 0, -3.2) + (0.33, 0), '$l$')
    # frame Cxyz: x hidden inside the beam (drawn below it), y and z from C; KC axis above the z arrow
    arrow(ax, C, P(xT + a + 2.3, 0, zb), z=1)
    arrow(ax, C, P(xT, 5.4, zb), z=7)
    arrow(ax, C, P(xT, 0, zb + 1.25), z=7)
    line(ax, [K + (0, -h - 0.02), P(xT, 0, zb + 1.6)], color=GREY, ls=CENTER, z=1)
    text(ax, P(xT + a + 2.3, 0, zb) + (0.05, -0.36), '$x$')
    text(ax, P(xT, 5.4, zb) + (-0.12, 0.3), '$y$')
    text(ax, P(xT, 0, zb + 1.25) + (-0.32, -0.12), '$z$')
    # displaced beam: axis A1B1 (dashed) through C1, rotated by theta; ropes to it (dashed)
    e = np.array([np.cos(th), np.sin(th)])
    c1 = np.array([xT + xc, yc])
    A1, B1 = c1 - a * e, c1 + a * e
    pA1, pB1, C1 = P(A1[0], A1[1], zt), P(B1[0], B1[1], zt), P(c1[0], c1[1], zb)
    line(ax, [P(A1[0], A1[1], zb), P(B1[0], B1[1], zb)], lw=LW, ls=(0, (4.5, 2.6)), z=3)
    line(ax, [E + (0, -0.075), pA1], lw=LWD, ls=DASH, z=3)
    line(ax, [D + (0, -0.075), pB1], lw=LWD, ls=DASH, z=3)
    joint(ax, pA1, r=0.06)
    joint(ax, pB1, r=0.06)
    line(ax, [P(A1[0], A1[1], zb), pA1], lw=LWT, ls=DASH)
    line(ax, [P(B1[0], B1[1], zb), pB1], lw=LWT, ls=DASH)
    ax.add_patch(Circle(C1, 0.075, fc='k', ec='k', zorder=8))
    ax.add_patch(Circle(C, 0.075, fc='k', ec='k', zorder=8))
    text(ax, C1 + (0.12, 0.5), '$C_1$')
    # displacement C -> C1 in the horizontal plane: x_CoM along x (inside the beam), y_CoM along y
    Px = P(xT + xc, 0, zb)
    arrow(ax, C, Px, lw=1.7, ms=10, z=8)
    arrow(ax, Px, C1, lw=1.7, ms=10, z=8)
    text(ax, P(xT + 0.5 * xc, 0, zb - h) + (0.42, -0.4), r'$x_\mathrm{CoM}$', fs=FSS)
    text(ax, 0.5 * (Px + C1) + (1.0, -0.1), r'$y_\mathrm{CoM}$', fs=FSS)
    # 2a
    z2 = zb - 1.55
    line(ax, [P(xT - a, 0, zb - h - 0.75), P(xT - a, 0, z2 - 0.12)])
    line(ax, [P(xT + a, 0, zb - h - 0.75), P(xT + a, 0, z2 - 0.12)])
    dimension(ax, P(xT - a, 0, z2), P(xT + a, 0, z2), '$2a$', side=(0, -0.32))
    ax.set_xlim(-0.75, 11.0)
    ax.set_ylim(zb - 2.15, 3.0)
    ax.set_aspect('equal')
    ax.set_anchor('N')
    ax.axis('off')
    panel_label(ax, '(a)')


# ------------------------------------------------------------------------------------------------
# (b) vertical longitudinal plane X-Z
# ------------------------------------------------------------------------------------------------
def panel_b(ax):
    a, l, h = 2.2, 6.0, 0.17
    phi = np.radians(20.0)
    s, c = np.sin(phi), np.cos(phi)
    # rail (hatched below) with the wheels rolling on it; the trolley frame hangs below the rail
    yr, rw = 0.62, 0.22
    for xw in (-a + 0.25, a - 0.25):
        line(ax, [(xw, yr + rw), (xw, 2 * h)], lw=LWT, z=2)          # wheel hanger behind the rail
    ax.add_patch(Rectangle((-a - 1.0, yr - 0.07), 2 * a + 2.3, 0.07, fc='0.25', ec='k', lw=LWT, zorder=4))
    body(ax, [(-a - 0.35, 0.0), (a + 0.35, 0.0), (a + 0.35, 2 * h), (-a - 0.35, 2 * h)])
    for xw in (-a + 0.25, a - 0.25):
        ax.add_patch(Circle((xw, yr + rw), rw, fc='white', ec='k', lw=LWT, zorder=5))
        ax.add_patch(Circle((xw, yr + rw), 0.04, fc='k', ec='k', zorder=6))
    E, D, K = np.array([-a, 0.0]), np.array([a, 0.0]), np.array([0.0, 0.0])
    text(ax, (-a - 0.62, h), '$E$')
    text(ax, (a - 0.42, -0.36), '$D$')
    joint(ax, K, r=0.07)
    text(ax, (-0.38, -0.38), '$K$')
    arrow(ax, (a + 0.4, h), (a + 1.45, h), lw=1.3, ms=12)
    text(ax, (a + 1.68, h), '$F$')
    # rest position: vertical ropes (dashed, grey) and centre C
    zr = -l
    for pt in (E, D):
        line(ax, [pt, (pt[0], zr + 1.15)], color=GREY, ls=DASH, lw=LWD)
    line(ax, [K, (0.0, zr - 0.12)], color=GREY, ls=DOT)
    ax.add_patch(Circle((0.0, zr - h), 0.065, fc='white', ec=GREY, lw=LWT, zorder=6))
    text(ax, (-0.32, zr - h - 0.42), '$C$', fs=FSS, color=GREY)
    # displaced position: parallel ropes inclined by phi; beam translated by x_CoM = l sin(phi)
    A1, B1 = E + l * np.array([s, -c]), D + l * np.array([s, -c])
    line(ax, [E, A1], lw=LW, z=3)
    line(ax, [D, B1], lw=LW, z=3)
    zt = A1[1]
    body(ax, [(A1[0] - 0.35, zt), (B1[0] + 0.35, zt), (B1[0] + 0.35, zt - 2 * h), (A1[0] - 0.35, zt - 2 * h)])
    C1 = np.array([l * s, zt - h])
    ax.add_patch(Circle(C1, 0.065, fc='k', ec='k', zorder=8))
    text(ax, (A1[0] - 0.75, zt - h), '$A$')
    text(ax, (B1[0] + 0.42, zt + 0.45), '$B$')
    text(ax, (C1[0] - 0.78, C1[1] + 0.55), '$C_1$')
    # line K-C1 (same inclination phi in planar motion) and the angles
    line(ax, [K, (C1[0], zt)], ls=CENTER)
    for ctr, rr, lab in ((E, 1.9, (E[0] + 0.33, -2.25)), (K, 2.9, (0.47, -3.25))):
        ax.add_patch(Arc(ctr, 2 * rr, 2 * rr, angle=-90, theta1=0, theta2=np.degrees(phi), lw=1.0, zorder=3))
        text(ax, lab, r'$\varphi$')
    text(ax, 0.62 * D + 0.38 * B1 + (0.36, 0.0), '$l$')
    # external force on the beam
    arrow(ax, (C1[0] + 0.1, zt - h), (B1[0] + 1.55, zt - h), lw=1.3, ms=12, z=9)
    text(ax, (B1[0] + 1.0, zt - h - 0.4), r'$F_\mathrm{d}$')
    # x_CoM below the beam
    zd = zr - 0.95
    line(ax, [(0.0, zr - h - 0.2), (0.0, zd - 0.12)], color=GREY)
    line(ax, [(C1[0], zt - 2 * h - 0.08), (C1[0], zd - 0.12)])
    dimension(ax, (0.0, zd), (C1[0], zd), r'$x_\mathrm{CoM}=l\,\sin\varphi$', side=(0.1, -0.55))
    text(ax, (a + 2.15, -1.25), r'$\alpha=x_\mathrm{CoM}/l\approx\varphi$', fs=FSS)
    # axes
    o = np.array([-a - 1.15, zr - 0.25])
    arrow(ax, o, o + (0.75, 0), ms=8)
    arrow(ax, o, o + (0, 0.75), ms=8)
    text(ax, o + (0.95, 0.0), '$X$', fs=FSS)
    text(ax, o + (0.0, 0.95), '$Z$', fs=FSS)
    ax.set_xlim(-a - 1.45, a + 3.85)
    ax.set_ylim(zr - 2.0, 1.45)
    ax.set_aspect('equal')
    ax.set_anchor('N')
    ax.axis('off')
    panel_label(ax, '(b)')


# ------------------------------------------------------------------------------------------------
# (c) horizontal plane X-Y (plan view)
# ------------------------------------------------------------------------------------------------
def panel_c(ax):
    a = 2.2
    xc, yc, th = 1.0, 1.35, np.radians(16.0)
    w = 0.26
    # axes x, y through C = K (x hidden under the traverse)
    arrow(ax, (0.0, 0.0), (a + 2.95, 0.0), z=1)
    arrow(ax, (0.0, 0.0), (0.0, 2.85), z=1)
    text(ax, (a + 2.95, -0.33), '$x$')
    text(ax, (-0.25, 2.75), '$y$')
    # beam at rest (dashed outline, under the traverse) and traverse DE
    body(ax, [(-a - 0.35, -w), (a + 0.35, -w), (a + 0.35, w), (-a - 0.35, w)], fc=None, ec=GREY, lw=LWD, ls=DASH,
         z=2)
    body(ax, [(-a - 0.2, -0.12), (a + 0.2, -0.12), (a + 0.2, 0.12), (-a - 0.2, 0.12)], fc='0.78', z=4)
    E, D = np.array([-a, 0.0]), np.array([a, 0.0])
    joint(ax, E)
    joint(ax, D)
    ax.add_patch(Circle((0, 0), 0.06, fc='k', ec='k', zorder=8))
    text(ax, (-a, -0.55), '$E$')
    text(ax, (a, -0.55), '$D$')
    text(ax, (-0.5, -0.55), r'$K,\,C$', fs=FSS)
    # displaced beam
    e, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    c1 = np.array([xc, yc])
    body(ax, [c1 - (a + 0.35) * e - w * n, c1 + (a + 0.35) * e - w * n, c1 + (a + 0.35) * e + w * n,
              c1 - (a + 0.35) * e + w * n], z=5)
    A1, B1 = c1 - a * e, c1 + a * e
    joint(ax, A1, z=7)
    joint(ax, B1, z=7)
    line(ax, [E, A1], lw=LWD, ls=DASH, z=5.5)    # seen from above, the ropes pass over the beam
    line(ax, [D, B1], lw=LWD, ls=DASH, z=5.5)
    ax.add_patch(Circle(c1, 0.065, fc='k', ec='k', zorder=8))
    text(ax, c1 + (-0.2, 0.62), '$C_1$')
    text(ax, A1 + (-0.25, 0.58), '$A$')
    text(ax, B1 + (0.15, 0.58), '$B$')
    # theta: between the line through C1 parallel to x and the beam axis, beyond the beam end
    R = 3.05
    line(ax, [c1 + (a + 0.35) * e, c1 + (R + 0.35) * e], ls=CENTER)
    line(ax, [c1, c1 + (R + 0.6, 0.0)], ls=DOT)
    ax.add_patch(Arc(c1, 2 * R, 2 * R, angle=0, theta1=0, theta2=np.degrees(th), lw=1.0, zorder=3))
    text(ax, c1 + (R + 0.32, 0.43), r'$\theta$')
    # x_CoM (parallel to x) below, y_CoM (parallel to y) on the right
    yd = -1.2
    line(ax, [(0.0, -0.32), (0.0, yd - 0.12)])
    line(ax, [c1 - (0, w / np.cos(th) + 0.06), (c1[0], yd - 0.12)], ls=DOT)
    dimension(ax, (0.0, yd), (c1[0], yd), r'$x_\mathrm{CoM}$', side=(0.0, -0.34))
    xd = c1[0] + R + 0.95
    line(ax, [(c1[0] + R + 0.62, yc), (xd + 0.12, yc)], ls=DOT)
    dimension(ax, (xd, 0.0), (xd, yc), r'$y_\mathrm{CoM}$', side=(0.5, 0.0))
    # fixed axes
    o = np.array([-a - 0.9, 1.45])
    arrow(ax, o, o + (0.75, 0), ms=8)
    arrow(ax, o, o + (0, 0.75), ms=8)
    text(ax, o + (0.95, 0.0), '$X$', fs=FSS)
    text(ax, o + (0.0, 0.95), '$Y$', fs=FSS)
    ax.set_xlim(-a - 1.2, xd + 1.05)
    ax.set_ylim(-1.9, 3.2)
    ax.set_aspect('equal')
    ax.set_anchor('N')
    ax.axis('off')
    panel_label(ax, '(c)')


# ------------------------------------------------------------------------------------------------
# collision check
# ------------------------------------------------------------------------------------------------
def _paths(ax):
    out = []
    for ln in ax.lines:
        out.append((ln.get_transform().transform_path(ln.get_path()), False, ln))
    for p in ax.patches:
        if isinstance(p, FancyArrowPatch):
            path = p.get_path()                      # already in display coordinates
        else:
            path = p.get_transform().transform_path(p.get_path())
        filled = bool(p.get_fill()) and p.get_facecolor()[3] > 0
        out.append((path, filled, p))
    return out


def check_collisions(fig, pad=1.5):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    problems = []
    for k, ax in enumerate(fig.axes):
        tag = '(' + 'abc'[k] + ') '
        texts = [t for t in ax.texts if t.get_text() and t.get_gid() != 'panel']
        boxes = []
        axb = ax.get_window_extent(r)
        for t in texts:
            bb = t.get_window_extent(r)
            bb = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
            boxes.append(bb)
            if bb.x0 < axb.x0 - 1 or bb.x1 > axb.x1 + 1 or bb.y0 < axb.y0 - 1 or bb.y1 > axb.y1 + 1:
                problems.append(tag + f'{t.get_text()!r} outside the axes')
            for path, filled, art in _paths(ax):
                inside_ok = t.get_gid() == 'inside'
                if path.intersects_bbox(bb, filled=filled and not inside_ok):
                    problems.append(tag + f'{t.get_text()!r} touches {type(art).__name__}')
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i].overlaps(boxes[j]):
                    problems.append(tag + f'{texts[i].get_text()!r} overlaps {texts[j].get_text()!r}')
    return problems


if __name__ == '__main__':
    fig = plt.figure(figsize=(6.3, 5.3))
    axa = fig.add_axes([0.0, 0.395, 0.52, 0.605])
    axb = fig.add_axes([0.535, 0.395, 0.465, 0.605])
    axc = fig.add_axes([0.12, 0.0, 0.76, 0.37])
    panel_a(axa)
    panel_b(axb)
    panel_c(axc)
    probs = check_collisions(fig)
    for p in probs:
        print('COLLISION:', p)
    out = os.path.join(FIG, 'Fig1_scheme.png')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.03)
    print('saved', out, '-', len(probs), 'collisions')
    sys.exit(1 if probs else 0)
