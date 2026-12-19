#!/usr/bin/env python
"""Draw Figures 1 to 3 of the paper.

  figures/fig1_concept_rev.pdf    a raised training range, the task in the prompt and the agent's estimate (left);
                                  achieved speed against target speed (right)
  figures/fig2_readouts_rev.pdf   HalfCheetah-Vel readouts against the target speed (left); pooled gain per family as
                                  grouped bars (right)
  figures/fig3_walls_rev.pdf      return per band as grouped bars (left); far-band readouts after widening the training
                                  range as grouped bars (middle); pooled gain against the number of parameters (right)

The figures are drawn in the palette named by DEFAULT and written to $HULLSNAP_OUT/figures/ (default: ./figures), as
pdf and as png.  With --variants every figure is also drawn in the other palettes (figures/variants/<palette>/, with
comparison sheets figures/variants/*_compare.png).

Data: same loaders and the same checks as ../make_figures_rev.py (imported; its main() is guarded).  Each drawn value
is read from the primary files and checked against them and against the number ledger (paper/ledger_subset.json in
the data).  The one schematic value is the SAC expert speed in the far band (3.75 m/s, make_figures.C_EXPERT), which
no primary file carries; its far-band return is checked instead.

Look: raised and extruded slabs, soft shadows, shaded spheres and a soft glow in the concept panel, and plain line
plots and grouped bars with thick lines, white-edged markers, no top or right spines and direct labels in the data
panels.  The text is set in Liberation Serif when that font is installed.
Roles of the two main colors: HI is the quantity a panel is about (the estimate, Prompt-DT, the oracle code, the
widened variant); REF is what it is compared with (the task in the prompt, the training range, mini-DPT, the prompt
statistic, the boundary code, the control).

Usage:  python paper/tools/make_figures.py [--default navy-amber] [--variants] [--out DIR]
        (--out redirects every output)        or        python reproduce.py figures
Values drawn and checks: $HULLSNAP_OUT/results/figlogs/fig_numbers.log
"""
import argparse
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, '..'))       # paper/: make_figures.py (the library), make_figures_rev.py
OUT_BASE = os.environ.get('HULLSNAP_OUT', os.getcwd())
sys.path.insert(0, PAPER)

import numpy as np  # noqa: E402
import make_figures as MF  # noqa: E402  (sets the old rc; overridden below)
import make_figures_rev as R  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

FIGDIR = os.path.join(OUT_BASE, 'figures')
LOGDIR = os.path.join(OUT_BASE, 'results', 'figlogs')
DEFAULT = 'navy-amber'
NAMES = ('fig1_concept_rev', 'fig2_readouts_rev', 'fig3_walls_rev')


# ---------------------------------------------------------------------------------------------------- colors
def mix(c, t):
    """Color c blended toward white; t = 1 keeps c."""
    return tuple(1 - t * (1 - v) for v in to_rgb(c))


def dark(c, f):
    return tuple(v * f for v in to_rgb(c))


def blend(c0, c1, t):
    a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    return tuple(a + (b - a) * t)


# hi / ref are the two main colors, neut the neutral marks (expert, reference lines); *_text are darker tints for
# words on white (WCAG contrast of at least 4.5); plate_* the floor of the concept panel, slab_* the top of the range.
PALETTES = {
    'plato': dict(hi='#C0392B', ref='#2980B9', neut='#34495E', hi_text='#A93226', ref_text='#1F6391',
                  ink='#1a1a1a', ink2='#4a4a4a', muted='#8a8984', grid='#e6e6e3',
                  plate=('#FFFFFF', '#F1F3F5'), plate_edge='#B9C0C7', plate_front='#C9CFD5', plate_side='#AEB6BE',
                  slab=(0.10, 0.26), range_fill=0.11, range_edge=0.50),
    'navy-amber': dict(hi='#C98209', ref='#193E7C', neut='#4A5568', hi_text='#8F5A00', ref_text='#193E7C',
                       ink='#1b1d22', ink2='#474b54', muted='#8b8a86', grid='#e8e6e0',
                       plate=('#FFFDF8', '#F6EFDF'), plate_edge='#CBBFA6', plate_front='#D9CEB6', plate_side='#BFB39A',
                       slab=(0.08, 0.24), range_fill=0.09, range_edge=0.42),
    'teal-coral': dict(hi='#E0633A', ref='#0A6C74', neut='#3D4B52', hi_text='#A84426', ref_text='#0A6C74',
                       ink='#1F2A30', ink2='#46535A', muted='#869096', grid='#e3e8e8',
                       plate=('#FFFFFF', '#EEF3F3'), plate_edge='#B5C3C5', plate_front='#C5D2D3', plate_side='#A9B9BB',
                       slab=(0.09, 0.26), range_fill=0.10, range_edge=0.45),
}
P = SimpleNamespace()


def set_palette(name):
    d = PALETTES[name]
    P.name = name
    P.HI, P.REF, P.NEUT = d['hi'], d['ref'], d['neut']
    P.HI_TEXT, P.REF_TEXT = d['hi_text'], d['ref_text']
    P.INK, P.INK2, P.MUTED, P.GRID = d['ink'], d['ink2'], d['muted'], d['grid']
    P.HI_DEEP = dark(P.HI, 0.70)                       # the thin companion curves of the main curve
    P.HI_SOFT, P.REF_SOFT = mix(P.HI, 0.50), mix(P.REF, 0.50)
    P.PLATE, P.PLATE_EDGE, P.PLATE_FRONT, P.PLATE_SIDE = d['plate'], d['plate_edge'], d['plate_front'], d['plate_side']
    P.SLAB = (mix(P.REF, d['slab'][0]), mix(P.REF, d['slab'][1]))
    P.RANGE_FILL, P.RANGE_EDGE = mix(P.REF, d['range_fill']), mix(P.REF, d['range_edge'])
    plt.rcParams.update({'text.color': P.INK, 'hatch.color': P.INK})


def _lum(c):
    v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c)]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]


def contrast(c, bg='#ffffff'):
    a, b = sorted((_lum(c), _lum(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def lstar(c):
    y = _lum(c)
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


# Typefaces for the text inside the figures.  A serif face has a smaller x-height than DejaVu Sans, so its sizes are
# scaled up to read as large as the sans labels.  The face is read here, before the size constants below are bound
# as default arguments.
# Liberation Serif is the metric twin of Times New Roman and embeds as a subset TrueType font.  Nimbus Roman looks
# the same but is a CFF face, which matplotlib embeds under the wrong font type, so it is not offered.
FONTS = {'sans': dict(family='DejaVu Sans', math='dejavusans', scale=1.0),
         'serif': dict(family='Liberation Serif', math='stix', scale=1.14)}
DEFAULT_FONT = 'serif'       # it matches the Times body text of the paper
_fp = argparse.ArgumentParser(add_help=False)
_fp.add_argument('--font', default=DEFAULT_FONT, choices=sorted(FONTS))
FONT_NAME = _fp.parse_known_args()[0].font
FONT = FONTS[FONT_NAME]
FS = FONT['scale']

plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({'font.family': FONT['family'], 'font.size': 6.9 * FS, 'figure.facecolor': 'white',
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': FONT['math'],
                     'axes.unicode_minus': True, 'hatch.linewidth': 0.55})
TICK, LAB, KEY = 6.4 * FS, 6.9 * FS, 6.6 * FS
W = MF.TEXTWIDTH        # 5.5 in, the ICLR text width

LOGF = None
QUIET = False


def log(*a):
    if QUIET:
        return
    s = ' '.join(str(x) for x in a)
    print(s)
    if LOGF:
        LOGF.write(s + '\n')


# ---------------------------------------------------------------------------------------------------- canvas
class Canvas:
    """A figure whose data units are inches; data axes are placed in inches too."""

    def __init__(self, w, h, outdir):
        self.W, self.H, self.outdir = w, h, outdir
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis('off')
        self.ax.set_zorder(-1)

    # ---- vector pieces
    def poly(self, pts, color, z, **kw):
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=kw.pop('edge', 'none'), zorder=z,
                                  joinstyle='round', **kw))

    def line(self, xs, ys, color, lw, z, **kw):
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle=kw.pop('cap', 'round'), **kw)

    def text(self, x, y, s, size=LAB, color=None, ha='left', va='baseline', **kw):
        return self.ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color or P.INK, zorder=kw.pop('z', 30), **kw)

    def text_w(self, s, size):
        t = self.ax.text(0, 0, s, fontsize=size)
        w = t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi
        t.remove()
        return w

    # ---- raster pieces (soft shadows, gradients, shaded spheres); each keeps the canvas limits
    def image(self, img, extent, z, clip=None):
        im = self.ax.imshow(img, extent=extent, origin='lower', zorder=z, interpolation='bilinear', aspect='auto')
        if clip is not None:
            im.set_clip_path(Polygon(clip, closed=True, transform=self.ax.transData))
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(0, self.H)
        return im

    def soft_shadow(self, pts, z, off=(0.030, -0.034), blur=0.034, alpha=0.22, clip=None, res=420):
        q = np.array(pts, float) + np.array(off)
        pad = 3.2 * blur
        (x0, y0), (x1, y1) = q.min(0) - pad, q.max(0) + pad
        nx, ny = max(8, int((x1 - x0) * res)), max(8, int((y1 - y0) * res))
        gx = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
        gy = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        GX, GY = np.meshgrid(gx, gy)
        m = MplPath(q).contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(ny, nx).astype(float)
        m = gaussian_filter(m, blur * res)
        img = np.zeros((ny, nx, 4))
        img[..., 3] = m * alpha
        self.image(img, (x0, x1, y0, y1), z, clip)

    def gradient(self, pts, c0, c1, z, vec=(1.0, -0.6)):
        """Fill a polygon with a linear gradient from c0 to c1 along vec (canvas inches)."""
        q = np.array(pts, float)
        (x0, y0), (x1, y1) = q.min(0), q.max(0)
        v = np.array(vec, float) / np.linalg.norm(vec)
        proj = q @ v
        n = 96
        GX, GY = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        t = np.clip(((GX * v[0] + GY * v[1]) - proj.min()) / (proj.max() - proj.min()), 0, 1)[..., None]
        a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1))
        img = np.dstack([a + (b - a) * t, np.ones((n, n, 1))])
        self.image(img, (x0, x1, y0, y1), z, clip=pts)

    def blob(self, x, y, sx, sy, color, strength, z, clip=None, n=140, ext=3.2):
        """A Gaussian spot of color (a glow, or a soft shadow under a sphere)."""
        u = np.linspace(-ext, ext, n)
        X, Y = np.meshgrid(u, u)
        img = np.empty((n, n, 4))
        img[..., :3] = to_rgb(color)
        img[..., 3] = strength * np.exp(-(X ** 2 + Y ** 2) / 2)
        self.image(img, (x - ext * sx, x + ext * sx, y - ext * sy, y + ext * sy), z, clip)

    def sphere(self, x, y, r, color, z, n=260, light=(-0.52, 0.60, 0.61)):
        """A shaded sphere: diffuse light from the upper left, a soft bloom and a small highlight."""
        u = np.linspace(-1, 1, n)
        X, Y = np.meshgrid(u, u)
        r2 = X ** 2 + Y ** 2
        Z = np.sqrt(np.clip(1 - r2, 0, 1))
        l = np.array(light) / np.linalg.norm(light)
        d = np.clip(X * l[0] + Y * l[1] + Z * l[2], 0, 1)[..., None]
        h = l + np.array([0, 0, 1.0])
        h /= np.linalg.norm(h)
        sp = (np.clip(X * h[0] + Y * h[1] + Z * h[2], 0, 1) ** 70)[..., None]
        base = np.array(to_rgb(color))[None, None, :]
        rgb = np.clip(base * (0.50 + 0.60 * d), 0, 1)
        rgb = rgb + (1 - rgb) * (0.20 * d ** 2)
        rgb = rgb + (1 - rgb) * (0.85 * sp)
        alpha = np.clip((1 - np.sqrt(r2)) * n / 2 / 1.3, 0, 1)
        self.image(np.dstack([np.clip(rgb, 0, 1), alpha]), (x - r, x + r, y - r, y + r), z)

    # ---- data axes
    def axes(self, x, y, w, h, grid='y'):
        a = self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H])
        a.set_facecolor('none')
        if grid:
            a.grid(axis=grid, color=P.GRID, lw=0.5)
        a.set_axisbelow(True)
        a.tick_params(length=2.2, width=0.6, labelsize=TICK, pad=1.8, colors=P.INK2)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            a.spines[s].set_color(P.MUTED)
            a.spines[s].set_linewidth(0.7)
        for lab in (a.xaxis.label, a.yaxis.label):
            lab.set_size(LAB)
            lab.set_color(P.INK)
        return a

    def key(self, x, y, kind, color, label, size=KEY, text_color=None, w=0.15, **kw):
        """One entry of a frameless key (a swatch or a short line sample, then the name); returns the x after it."""
        hgt = 0.072
        if kind == 'box':
            self.ax.add_patch(Rectangle((x, y - hgt / 2), hgt * 1.25, hgt, facecolor=color, zorder=30,
                                        edgecolor=kw.get('edge', 'none'), lw=0.6))
            x1 = x + hgt * 1.25
        elif kind == 'line':
            self.ax.plot([x, x + w], [y, y], color=color, lw=kw.get('lw', 1.6), ls=kw.get('ls', '-'), zorder=30,
                         solid_capstyle='butt')
            if kw.get('marker'):
                self.ax.plot([x + w / 2], [y], marker=kw['marker'], ms=kw.get('ms', 3.6), ls='none', zorder=31,
                             mfc=kw.get('mfc', color), mec=kw.get('mec', 'white'), mew=kw.get('mew', 0.7))
            x1 = x + w
        else:   # a lone marker
            self.ax.plot([x + 0.045], [y], marker=kind, ms=kw.get('ms', 4.2), ls='none', zorder=31,
                         mfc=kw.get('mfc', 'white'), mec=color, mew=kw.get('mew', 1.1))
            x1 = x + 0.09
        self.text(x1 + 0.045, y, label, size=size, color=text_color or P.INK, va='center')
        return x1 + 0.045 + self.text_w(label, size)

    def save(self, name):
        os.makedirs(self.outdir, exist_ok=True)
        for ext, dpi in (('pdf', 600), ('png', 300)):
            tmp = os.path.join(self.outdir, '.tmp_%s.%s' % (name, ext))
            self.fig.savefig(tmp, dpi=dpi)
            os.replace(tmp, os.path.join(self.outdir, '%s.%s' % (name, ext)))   # atomic, a build never reads half a file
        plt.close(self.fig)
        log('wrote %s.pdf  %.2f x %.2f in  (%s)' % (os.path.relpath(os.path.join(self.outdir, name), OUT_BASE),
                                                     self.W, self.H, P.name))


def range_band(a, lo=MF.HULL_LO, hi=MF.HULL_HI):
    """The training range as a light vertical slab with thin edges."""
    a.axvspan(lo, hi, color=P.RANGE_FILL, lw=0, zorder=0)
    for x in (lo, hi):
        a.axvline(x, color=P.RANGE_EDGE, lw=0.7, zorder=0.6)


def rot_labels(a, labels, deg=35):
    a.set_xticklabels(labels, rotation=deg, ha='right', rotation_mode='anchor')
    a.tick_params(axis='x', length=0, labelsize=TICK + 0.2, colors=P.INK, pad=2.5)


# ---------------------------------------------------------------------------------------------------- Figure 1
def fig1(pts, outdir):
    H = 2.0
    c = Canvas(W, H, outdir)
    lo, hi = MF.C_HULL

    # ---- left: an oblique view of the speed axis.  PJ maps (speed, depth in [0, 1], height) to canvas inches.
    S0, S1 = 0.20, 4.36
    X0, K, CX, CY, YF = 0.16, 0.672, 0.28, 0.95, 0.455

    def PJ(s, d, z=0.0):
        return (X0 + K * (s - S0) + CX * d, YF + CY * d + z)

    def face(s0, s1, d0, d1, z):
        return [PJ(s0, d0, z), PJ(s1, d0, z), PJ(s1, d1, z), PJ(s0, d1, z)]

    # the floor: a thin plate with a soft shadow, light lines at the whole speeds, and the speed axis on its front edge
    TP = 0.034
    floor = face(S0, S1, 0, 1, 0)
    c.soft_shadow([PJ(S0, 0, -TP), PJ(S1, 0, -TP), PJ(S1, 1, -TP), PJ(S1, 1, 0), PJ(S0, 1, 0)], z=1, alpha=0.20)
    c.poly([PJ(S0, 0, -TP), PJ(S1, 0, -TP), PJ(S1, 0, 0), PJ(S0, 0, 0)], P.PLATE_FRONT, 2)
    c.poly([PJ(S1, 0, -TP), PJ(S1, 1, -TP), PJ(S1, 1, 0), PJ(S1, 0, 0)], P.PLATE_SIDE, 2)
    c.gradient(floor, P.PLATE[0], P.PLATE[1], 3, vec=(0.5, -1.0))
    c.poly(floor, 'none', 4, edge=P.PLATE_EDGE, lw=0.5)
    for v in (1, 2, 3, 4):
        c.line(*zip(PJ(v, 0), PJ(v, 1)), color=P.PLATE_EDGE, lw=0.45, z=4, alpha=0.75)
        x, y = PJ(v, 0, -TP)
        c.line([x, x], [y, y - 0.034], color=P.MUTED, lw=0.6, z=4, cap='butt')
        c.text(x, y - 0.058, str(v), ha='center', va='top', size=TICK, color=P.INK2)
    c.text(0.5 * (PJ(S0, 0)[0] + PJ(S1, 0)[0]), 0.150, 'target speed (m/s)', ha='center')

    # the training range: a raised slab on the floor, its top a light gradient, with one bead per training task
    M, D0, D1, HS, DB = 0.06, 0.17, 0.75, 0.150, 0.50      # margin (m/s), depth extent, height (in), depth of the beads
    a0, a1 = lo - M, hi + M
    foot, top = face(a0, a1, D0, D1, 0), face(a0, a1, D0, D1, HS)
    c.soft_shadow(foot, z=5, off=(0.050, -0.030), blur=0.036, alpha=0.30, clip=floor)
    c.gradient([PJ(a0, D0, 0), PJ(a1, D0, 0), PJ(a1, D0, HS), PJ(a0, D0, HS)], dark(P.REF, 0.98), dark(P.REF, 0.80), 6,
               vec=(1.0, -0.25))
    c.poly([PJ(a1, D0, 0), PJ(a1, D1, 0), PJ(a1, D1, HS), PJ(a1, D0, HS)], dark(P.REF, 0.62), 6)
    c.gradient(top, P.SLAB[0], P.SLAB[1], 7, vec=(1.0, -0.9))
    c.poly(top, 'none', 8, edge=P.REF, lw=0.8)
    c.line(*zip(PJ(a0, D0, HS), PJ(a1, D0, HS)), color=mix(P.REF, 0.55), lw=0.5, z=8.2)     # a lit front rim
    for t in np.linspace(lo, hi, MF.C_NTRAIN):
        x, y = PJ(t, DB, HS)
        c.ax.plot([x], [y], 'o', ms=3.1, color=P.REF, mec='white', mew=0.45, zorder=10)
    xm = 0.5 * (PJ(a0, 0.30, HS)[0] + PJ(a1, 0.30, HS)[0])
    c.text(xm, PJ(lo, 0.305, HS)[1], 'training range', ha='center', va='center', color=P.REF_TEXT)

    # the task in the prompt (on the floor, beyond the slab) and the agent's estimate (on the slab, at its edge)
    RS = 0.132
    xp, yp = PJ(MF.C_ASK, DB, 0)
    xe, ye = PJ(MF.C_BELIEF, DB, HS)
    c.blob(xp + 0.062, yp - 0.012, 0.090, 0.032, 'black', 0.36, 9, clip=floor)
    c.sphere(xp, yp + RS, RS, P.REF, 20)
    c.blob(xe - 0.02, ye + 0.01, 0.18, 0.13, mix(P.HI, 0.85), 0.60, 8.6, clip=top)   # light on the slab, under the beads
    c.blob(xe, ye + RS + 0.01, 0.15, 0.15, mix(P.HI, 0.85), 0.20, 8.7)         # a faint halo around the sphere
    c.blob(xe + 0.058, ye - 0.010, 0.085, 0.030, 'black', 0.30, 12, clip=top)
    c.sphere(xe, ye + RS, RS, P.HI, 21)
    # the arrow leaves the task in the prompt upward and comes down on the estimate
    p0, p3 = (xp - 0.015, yp + 2 * RS + 0.030), (xe + 0.030, ye + 2 * RS + 0.035)
    arc = MplPath([p0, (p0[0] - 0.05, p0[1] + 0.40), (p3[0] + 0.16, p3[1] + 0.36), p3],
                  [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    c.ax.add_patch(FancyArrowPatch(path=arc, arrowstyle='-|>,head_length=0.55,head_width=0.27', mutation_scale=10,
                                   color=P.HI, lw=1.6, zorder=25, capstyle='round', joinstyle='round'))
    c.text(xp + 0.10, yp + 2 * RS + 0.115, 'task in', ha='left', color=P.REF_TEXT)
    c.text(xp + 0.10, yp + 2 * RS - 0.010, 'the prompt', ha='left', color=P.REF_TEXT)
    c.text(xe - 0.10, ye + 2 * RS + 0.19, "agent's estimate", ha='right', color=P.HI_TEXT)
    if not QUIET:
        log('fig1 left: training range %.1f to %.1f m/s, %d training tasks, task in the prompt %.2f, estimate %.3f'
            % (lo, hi, MF.C_NTRAIN, MF.C_ASK, MF.C_BELIEF))

    # ---- right: achieved against target speed, six-seed band means of the acting rollouts
    a = c.axes(3.90, YF - TP, 1.50, 1.46)
    a.set_xlim(0.0, 4.3)
    a.set_ylim(0.0, 4.3)
    range_band(a, lo, hi)
    a.plot([0.1, 4.2], [0.1, 4.2], ls=(0, (3.0, 2.2)), lw=0.9, color=P.MUTED, zorder=2)
    xs = np.array([b[3] for b in MF.BANDS])
    ys = np.array([pts['speed'][b[0]].mean() for b in MF.BANDS])
    log('fig1 right: band means of achieved speed', dict(zip([b[0] for b in MF.BANDS], np.round(ys, 4))))
    xf = np.linspace(hi, xs[-1], 80)            # the shortfall beyond the edge, between the agent and y = x
    a.fill_between(xf, np.interp(xf, xs, ys), xf, color=P.HI, alpha=0.14, lw=0, zorder=1.5)
    a.plot(xs, ys, color=P.HI, lw=2.0, zorder=3, solid_capstyle='round', solid_joinstyle='round')
    a.plot(xs, ys, 'o', ms=4.6, color=P.HI, mec='white', mew=0.8, zorder=5)
    a.plot([MF.C_ASK], [MF.C_EXPERT], 'o', ms=5.0, mfc='white', mec=P.NEUT, mew=1.3, zorder=6)
    a.text(MF.C_ASK - 0.24, MF.C_EXPERT + 0.02, 'expert', ha='right', va='center', fontsize=LAB, color=P.INK2)
    a.text(4.25, ys[-1] - 0.56, 'Prompt-DT', ha='right', va='top', fontsize=LAB, color=P.HI_TEXT)
    a.set_xticks([1, 2, 3, 4])
    a.set_yticks([1, 2, 3, 4])
    a.set_xlabel('target speed (m/s)', labelpad=2)
    a.set_ylabel('achieved speed (m/s)', labelpad=2)
    a.grid(axis='x', color=P.GRID, lw=0.5)
    c.save(NAMES[0])


# ---------------------------------------------------------------------------------------------------- Figure 2
def spread(ys, gap):
    """Move label positions apart until neighbors are at least gap apart (order kept)."""
    order = np.argsort(ys)[::-1]
    p = np.array(ys, float)[order]
    for _ in range(400):
        moved = False
        for i in range(len(p) - 1):
            if p[i] - p[i + 1] < gap - 1e-9:
                d = (gap - (p[i] - p[i + 1])) / 2
                p[i] += d
                p[i + 1] -= d
                moved = True
        if not moved:
            break
    out = np.empty(len(p))
    out[order] = p
    return out


def fig2(th, cur, audit, gains, outdir):
    H = 2.58
    c = Canvas(W, H, outdir)
    bottom, top = 0.60, H - 0.25
    # ---- left: the readouts of one agent and the model-free prompt statistic, each curve named at its right end
    ax_x, ax_w = 0.40, 1.72
    a = c.axes(ax_x, bottom, ax_w, top - bottom)
    XM, YM = 4.08, 4.3
    a.set_xlim(0.0, XM)
    a.set_ylim(0.0, YM)
    range_band(a)
    a_th, a_val, _ = audit
    l0 = cur['tf_l0'].mean(axis=0)
    dash, dashdot, dots = (0, (3.6, 1.5)), (0, (4.2, 1.3, 1.0, 1.3)), (0, (0.9, 1.5))
    series = [  # key, label, y, color, text color, style, width, zorder, sd-band alpha
        ('prompt', 'mean prompt speed', a_val, P.REF, P.REF_TEXT, '-', 2.0, 2.6, 0.0),
        ('tf', 'teacher-forced probe', cur['tf'].mean(axis=0), P.HI, P.HI_TEXT, '-', 2.1, 4.0, 0.20),
        ('t0', 'first-step probe', cur['t0'].mean(axis=0), P.HI_DEEP, P.HI_TEXT, dash, 1.0, 4.4, 0.0),
        ('inv', 'action inversion', cur['inv'].mean(axis=0), P.HI_DEEP, P.HI_TEXT, dashdot, 1.0, 4.5, 0.0),
        ('speed', 'achieved speed', cur['speed'].mean(axis=0), P.HI_DEEP, P.HI_TEXT, '-', 0.9, 4.6, 0.0),
        ('tf_l0', 'input control', l0, P.REF, P.REF_TEXT, dots, 1.3, 2.2, 0.0),
    ]
    for key, lab, y, col, tcol, ls, lw, zo, al in series:
        x = a_th if key == 'prompt' else th
        if al:
            s = cur[key].std(axis=0, ddof=0)
            a.fill_between(x, y - s, y + s, color=col, alpha=al, lw=0, zorder=zo - 1.0)
        a.plot(x, y, color=col, lw=lw, ls=ls, zorder=zo, solid_capstyle='round', dash_capstyle='butt')
    # names in the margin, joined to the ends of their curves; the short sample repeats the line style
    ends = np.array([s[2][-1] for s in series])
    ylab = spread(ends, 0.285)
    per_in = XM / ax_w                         # data units per inch along x
    x_el, x_s0, x_s1, x_t = XM + 0.04 * per_in, XM + 0.12 * per_in, XM + 0.28 * per_in, XM + 0.33 * per_in
    for (key, lab, y, col, tcol, ls, lw, zo, al), ye, yl in zip(series, ends, ylab):
        a.plot([x[-1] if key != 'prompt' else a_th[-1], x_el, x_s0], [ye, ye, yl], color=P.MUTED, lw=0.45, zorder=1,
               clip_on=False, solid_joinstyle='round')
        a.plot([x_s0, x_s1], [yl, yl], color=col, lw=lw, ls=ls, zorder=6, clip_on=False, solid_capstyle='butt',
               dash_capstyle='butt')
        a.text(x_t, yl, lab, ha='left', va='center', fontsize=KEY, color=tcol, clip_on=False)
        log('fig2 left', lab, 'value at the last task %.3f' % ye)
    a.set_xticks([0, 1, 2, 3, 4])
    a.set_yticks([0, 1, 2, 3, 4])
    a.set_xlabel('target speed (m/s)', labelpad=2)
    a.set_ylabel('readout (m/s)', labelpad=2)
    a.grid(axis='x', color=P.GRID, lw=0.5)
    c.text(ax_x + ax_w * 0.5 * (MF.HULL_LO + MF.HULL_HI) / XM, top + 0.075, 'training range', ha='center', va='center',
           size=LAB, color=P.REF_TEXT)

    # ---- right: how far the estimate gets beyond the range, every family whose fixed-state probe passes its gate
    rx, rw = 3.90, 1.54
    a = c.axes(rx, bottom, rw, top - bottom, grid='y')
    n, bw = len(gains), 0.36
    a.axhline(0.0, color=P.MUTED, lw=0.7, zorder=2)
    for y in (R.CUT_LO, R.CUT_HI):
        a.axhline(y, color=P.NEUT, lw=0.8, ls=(0, (3.2, 2.2)), zorder=2)
    for i, (fam, label, cells) in enumerate(gains):
        for arch, off, col in (('pdt', -bw / 2, P.HI), ('dpt', +bw / 2, P.REF)):
            cl = cells[arch]
            if not cl['passes']:
                continue
            if cl['canonical_only']:
                a.bar(i + off, cl['mean'], width=bw * 0.90, facecolor=mix(col, 0.20), edgecolor=col, lw=0.7,
                      hatch='/////', zorder=3)
            else:
                a.bar(i + off, cl['mean'], width=bw * 0.90, facecolor=col, edgecolor=col, lw=0.7, zorder=3)
            a.errorbar(i + off, cl['mean'], yerr=cl['sd'], fmt='none', ecolor=P.INK2, elinewidth=0.75, capsize=1.7,
                       capthick=0.75, zorder=5)
            log('fig2 right', label, arch, 'gain %.4f sd %.4f cv %.3f canonical_only %s'
                % (cl['mean'], cl['sd'], cl['cv'], cl['canonical_only']))
    a.set_xlim(-0.62, n - 1 + 0.62)
    a.set_ylim(-1.08, 1.0)
    a.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    a.set_yticklabels(['\u22121', '\u22120.5', '0', '0.5', '1'])
    a.set_xticks(range(n))
    rot_labels(a, [lab for _, lab, _ in gains])
    a.set_ylabel('pooled gain', labelpad=1)
    a.text(n - 1 + 0.58, R.CUT_HI + 0.035, 'extrapolation', ha='right', va='bottom', fontsize=KEY, color=P.INK2)
    a.text(n - 1 + 0.58, R.CUT_LO - 0.04, 'saturation', ha='right', va='top', fontsize=KEY, color=P.INK2)
    x = c.key(rx + 0.02, top + 0.075, 'box', P.HI, 'Prompt-DT')
    c.key(x + 0.16, top + 0.075, 'box', P.REF, 'mini-DPT')
    c.save(NAMES[1])


# ---------------------------------------------------------------------------------------------------- Figure 3
def fig3(ob, od, wb, scale, outdir):
    H = 2.45
    c = Canvas(W, H, outdir)
    bottom, top = 0.66, H - 0.41
    k1, k2 = top + 0.265, top + 0.130          # the two rows of the frameless key above each panel
    # ---- left: the code given to the frozen policy, return per band
    lx, lw_ = 0.47, 1.36
    a = c.axes(lx, bottom, lw_, top - bottom, grid='y')
    conds = [('nearest_hull', 'boundary code', P.REF), ('inferred', 'measured code', P.HI_SOFT), ('oracle', 'oracle code', P.HI)]
    gx = np.array([0.0, 1.0, 2.55, 3.55])
    bw = 0.215
    for j, (cond, lab, col) in enumerate(conds):
        sub = [ob[(ob['band'] == b) & (ob['condition'] == cond)].iloc[0] for b, _ in R.ORACLE_BANDS]
        vals = [r['return_mean'] for r in sub]
        xs = gx + (j - 1.5) * bw
        a.bar(xs, vals, width=bw * 0.90, facecolor=col, edgecolor=P.HI if cond == 'inferred' else col, lw=0.6, zorder=3)
        a.errorbar(xs, vals, yerr=[r['return_sd'] for r in sub], fmt='none', ecolor=P.INK2, elinewidth=0.75, capsize=1.5,
                   capthick=0.75, zorder=5)
        log('fig3 left', cond, ['%s %.2f' % (b, v) for (b, _), v in zip(R.ORACLE_BANDS, vals)])
    for x, (band, _) in zip(gx, R.ORACLE_BANDS):
        e = od[od['band'] == band].iloc[0]['expert_return']
        a.plot([x + 1.5 * bw], [e], marker='D', ms=3.6, mfc='white', mec=P.NEUT, mew=1.1, ls='none', zorder=6,
               clip_on=False)
        log('fig3 left expert', band, '%.2f' % e)
    xm = 0.5 * (gx[1] + gx[2]) + 0.25 * bw
    a.axvspan(xm - 0.34, xm + 0.34, color=P.RANGE_FILL, lw=0, zorder=0)
    for x in (xm - 0.34, xm + 0.34):
        a.axvline(x, color=P.RANGE_EDGE, lw=0.7, zorder=0.6)
    a.text(xm, -400, 'training range', rotation=90, ha='center', va='center', fontsize=KEY, color=P.REF_TEXT)
    a.axhline(0.0, color=P.MUTED, lw=0.7, zorder=2)
    a.set_xlim(gx[0] - 0.62, gx[-1] + 0.72)
    a.set_ylim(-800, 0)
    a.set_yticks([-600, -400, -200, 0])
    a.set_yticklabels(['\u2212600', '\u2212400', '\u2212200', '0'])
    a.set_xticks(gx + 0.25 * bw)
    rot_labels(a, [lab for _, lab in R.ORACLE_BANDS])
    a.set_xlabel('target speed (m/s)', labelpad=2)
    a.set_ylabel('return', labelpad=1)
    x = c.key(0.10, k1, 'box', P.REF, 'boundary code')
    c.key(x + 0.12, k1, 'box', P.HI_SOFT, 'measured code', edge=P.HI)
    c.key(0.10, k2, 'box', P.HI, 'oracle code')
    c.key(x + 0.12, k2, 'D', P.NEUT, 'expert', ms=3.6)

    # ---- middle: widen the training range and read the band it never touched
    mx, mw = 2.36, 1.10
    a = c.axes(mx, bottom, mw, top - bottom, grid='y')
    base, bw = 2.6, 0.36
    a.axhline(MF.HULL_HI, color=P.REF, lw=0.9, ls=(0, (3.2, 2.2)), zorder=2)
    a.axhline(3.5, color=P.HI, lw=0.9, ls=(0, (3.2, 2.2)), zorder=2)
    a.axhline(3.8, color=P.NEUT, lw=0.9, ls=(0, (0.9, 1.6)), zorder=2)
    for i, (metric, lab) in enumerate(R.WIDE_ROWS):
        r = wb[(wb['metric'] == metric) & (wb['band'] == 'far')].iloc[0]
        for off, col, mean, sd in ((-bw / 2, P.REF, r['control_mean'], r['control_sd']),
                                   (+bw / 2, P.HI, r['widened_mean'], r['widened_sd'])):
            a.bar(i + off, mean - base, bottom=base, width=bw * 0.90, facecolor=col, edgecolor=col, lw=0.6, zorder=3)
            a.errorbar(i + off, mean, yerr=sd, fmt='none', ecolor=P.INK2, elinewidth=0.75, capsize=1.6, capthick=0.75,
                       zorder=5)
        log('fig3 middle', lab, 'control %.4f widened %.4f' % (r['control_mean'], r['widened_mean']))
    n = len(R.WIDE_ROWS)
    a.set_xlim(-0.62, n - 1 + 0.62)
    a.set_ylim(base, 3.97)
    a.set_yticks([3.0, 3.5, 3.8])
    a.set_xticks(range(n))
    rot_labels(a, [lab for _, lab in R.WIDE_ROWS])
    a.set_ylabel('far-band mean (m/s)', labelpad=1)
    a.text(n - 1 + 0.58, 3.8 + 0.022, 'target', ha='right', va='bottom', fontsize=KEY, color=P.INK2)
    a.plot([0, 0], [0.034, 0.066], transform=a.transAxes, color='white', lw=1.6, clip_on=False, zorder=9)
    for yy in (0.034, 0.066):                   # the speed axis does not start at zero
        a.plot([-0.030, 0.030], [yy - 0.014, yy + 0.014], transform=a.transAxes, color=P.MUTED, lw=0.7,
               clip_on=False, zorder=10, solid_capstyle='butt')
    c.key(mx - 0.02, k1, 'box', P.REF, 'trained to 3.0')
    c.key(mx - 0.02, k2, 'box', P.HI, 'trained to 3.5')

    # ---- right: model size moves the estimate, not the behavior
    sx, sw = 4.00, 1.42
    a = c.axes(sx, bottom, sw, top - bottom, grid='y')
    a.set_xscale('log')
    a.axhline(0.0, color=P.MUTED, lw=0.7, zorder=2)
    for y in (R.CUT_LO, R.CUT_HI):
        a.axhline(y, color=P.NEUT, lw=0.8, ls=(0, (3.2, 2.2)), zorder=2)
    dash = (0, (3.2, 1.6))
    for name, col in (('Prompt-DT', P.HI), ('mini-DPT', P.REF)):
        rows = [r for r in scale if r['label'].startswith(name)]
        xs = np.array([r['params'] for r in rows], float)
        for what, ls, lw, filled in (('beh', dash, 1.5, False), ('probe', '-', 1.9, True)):
            ym = np.array([r[what][0] for r in rows])
            ysd = np.array([r[what][1] for r in rows])
            a.errorbar(xs, ym, yerr=ysd, fmt='none', ecolor=col, elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=4)
            a.plot(xs, ym, color=col, lw=lw, ls=ls, zorder=5, solid_capstyle='round', dash_capstyle='butt')
            a.plot(xs, ym, 'o' if filled else 's', ms=4.6 if filled else 4.0, ls='none', zorder=6,
                   mfc=col if filled else 'white', mec='white' if filled else col, mew=0.8 if filled else 1.2)
        for r in rows:
            log('fig3 right', r['label'], 'probe %.4f sd %.4f  speed %.4f sd %.4f  params %d'
                % (r['probe'][0], r['probe'][1], r['beh'][0], r['beh'][1], r['params']))
    a.set_xlim(3.6e5, 7.0e7)
    a.set_ylim(-0.28, 0.93)
    a.set_xticks([1e6, 1e7])
    a.set_xticklabels(['$10^6$', '$10^7$'])
    a.xaxis.set_minor_locator(NullLocator())
    a.set_yticks([0.0, R.CUT_LO, R.CUT_HI])
    a.set_yticklabels(['0', '%.1f' % R.CUT_LO, '%.1f' % R.CUT_HI])
    a.set_xlabel('number of parameters', labelpad=2)
    a.set_ylabel('pooled gain', labelpad=1)
    pdt = [r for r in scale if r['label'].startswith('Prompt-DT')]
    dpt = [r for r in scale if r['label'].startswith('mini-DPT')]
    a.text(pdt[-1]['params'] * 1.05, 0.135, 'Prompt-DT', ha='right', va='center', fontsize=KEY, color=P.HI_TEXT)
    a.text(dpt[-1]['params'] * 1.30, dpt[-1]['probe'][0], 'mini-DPT', ha='left', va='center', fontsize=KEY,
           color=P.REF_TEXT)
    c.key(sx - 0.02, k1, 'line', P.INK2, 'fixed-state probe', lw=1.7, marker='o', mfc=P.INK2, mec='white', w=0.24)
    c.key(sx - 0.02, k2, 'line', P.INK2, 'achieved speed', lw=1.4, ls=dash, marker='s', mfc='white', mec=P.INK2,
          mew=1.1, ms=3.4, w=0.24)
    c.save(NAMES[2])


# ---------------------------------------------------------------------------------------------------- sheets
def compare_sheets(vdir, order, tag=''):
    """One PNG per figure with the variant folders stacked and named."""
    for name in NAMES:
        imgs = [plt.imread(os.path.join(vdir, p, name + '.png')) for p in order]
        hs = [im.shape[0] / im.shape[1] * W for im in imgs]
        lab = 0.24
        fig = plt.figure(figsize=(W + 0.3, sum(hs) + lab * len(imgs) + 0.1), facecolor='white')
        y = fig.get_figheight() - 0.05
        for p, im, h in zip(order, imgs, hs):
            y -= lab
            fig.text(0.15 / fig.get_figwidth(), (y + 0.07) / fig.get_figheight(),
                     p + ('   (default)' if p == DEFAULT else ''), fontsize=9, color='#1a1a1a', weight='bold')
            y -= h
            ax = fig.add_axes([0.15 / fig.get_figwidth(), y / fig.get_figheight(), W / fig.get_figwidth(),
                               h / fig.get_figheight()])
            ax.imshow(im, interpolation='lanczos')
            ax.axis('off')
        out = os.path.join(vdir, name + tag + '_compare.png')
        fig.savefig(out, dpi=220)
        plt.close(fig)
        log('wrote ' + os.path.relpath(out, OUT_BASE))


# ---------------------------------------------------------------------------------------------------- main
def main():
    global LOGF, QUIET, DEFAULT
    ap = argparse.ArgumentParser()
    ap.add_argument('--default', default=DEFAULT, choices=sorted(PALETTES))
    ap.add_argument('--out', default=None, help='write everything under this directory instead (trial renders)')
    ap.add_argument('--only', default=None, help='draw this palette alone, no sheets')
    ap.add_argument('--variants', action='store_true',
                    help='also draw every palette into figures/variants/ and the comparison sheets')
    ap.add_argument('--font', default=DEFAULT_FONT, choices=sorted(FONTS), help='typeface inside the figures')
    ap.add_argument('--sheet', default=None, help='comma-separated variant folders: stack them into sheets and stop')
    ap.add_argument('--sheet-tag', default='_font', help='name part of the sheets that --sheet writes')
    args = ap.parse_args()
    DEFAULT = args.default
    figdir = args.out or FIGDIR
    logdir = args.out or LOGDIR
    os.makedirs(logdir, exist_ok=True)
    suffix = '' if FONT_NAME == DEFAULT_FONT else '-' + FONT_NAME
    partial = bool(args.only or args.sheet)       # a partial run keeps the full log of the last complete run
    LOGF = open(os.path.join(logdir, 'fig_numbers_partial.log' if partial else 'fig_numbers.log'), 'w')
    if args.sheet:
        compare_sheets(os.path.join(figdir, 'variants'), args.sheet.split(','), tag=args.sheet_tag)
        return
    th, cur = R.load_curves()
    audit = R.load_audit()
    gains = R.load_gains()
    scale = R.load_scale()
    m = R.load_manip_rev()                    # not drawn; the checks below still cover the intervention data
    ob, od = MF.load_oracle()
    wb, _ = MF.load_widened()
    pts = MF.load_cheetah_per_seed()

    def draw(outdir):
        fig1(pts, outdir)
        fig2(th, cur, audit, gains, outdir)
        fig3(ob, od, wb, scale, outdir)

    order = [args.only] if args.only else (list(PALETTES) if args.variants else [])
    for name in order:
        set_palette(name)
        log('palette %-10s HI %s REF %s  contrast on white: HI %.2f REF %.2f HI text %.2f REF text %.2f  '
            'lightness L* HI %.0f REF %.0f' % (name, P.HI, P.REF, contrast(P.HI), contrast(P.REF), contrast(P.HI_TEXT),
                                               contrast(P.REF_TEXT), lstar(P.HI), lstar(P.REF)))
        QUIET = True
        draw(os.path.join(figdir, 'variants', name + suffix))
        QUIET = False
    if not args.only:
        if args.variants:
            compare_sheets(os.path.join(figdir, 'variants'), [n + suffix for n in order], tag=suffix)
        set_palette(DEFAULT)
        log('default palette: ' + DEFAULT)
        draw(figdir)

    # the checks of make_figures_rev.py, unchanged: primary files, aggregates and ledger ids
    R.LED = R.load_ledger()
    R.verify(th, cur, audit, gains, scale, pts, ob, od, wb, m)
    bad = [x for x in MF.CHECKS if not x[3]]
    n_ledger = sum(1 for x in MF.CHECKS if x[0].startswith('ledger'))
    log('verification: %d checks (%d against ledger.json ids), %d failed' % (len(MF.CHECKS), n_ledger, len(bad)))
    if R.LEDGER_SKIPPED:
        log('  ledger cross-checks skipped (ledger.json unavailable): %d' % len(R.LEDGER_SKIPPED))
    for label, got, want, ok in MF.CHECKS:
        if not ok:
            log('  FAIL %-70s got %.6f want %.6f' % (label, got, want))
    LOGF.close()
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
