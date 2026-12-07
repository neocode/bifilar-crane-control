"""Figures 3-8 of the revised manuscript from results/runs and results/metrics_*.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sim import params as P, setup
from sim.linear import z_to_s

RES = os.path.join(os.path.dirname(__file__), '..', 'results')
FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 10, 'axes.labelsize': 10.5, 'axes.titlesize': 11, 'legend.fontsize': 8.3,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.grid': True, 'grid.alpha': 0.35,
    'grid.linewidth': 0.5, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})

STY = {
    'PD': ('#1f77b4', '-', 1.3), 'PID (soft)': ('#2ca02c', '--', 1.3),
    'PID (optimal)': ('#d62728', '-', 1.6), 'PID (medium)': ('#ff7f0e', '-.', 1.3),
    'PID (hard)': ('#9467bd', ':', 1.7), 'LQR': ('#000000', '-', 1.8),
    'MPC': ('#0072b2', '-', 1.8), 'MPC-SC': ('#8c564b', '--', 1.8),
}
LABEL = {'LQR': 'LQR', 'MPC': 'MPC', 'MPC-SC': 'MPC-SC'}


def load(group, sc, name):
    f = os.path.join(RES, 'runs', group, sc, name.replace(' ', '_').replace('(', '').replace(')', '') + '.npz')
    return dict(np.load(f))


def metrics(group):
    return json.load(open(os.path.join(RES, f'metrics_{group}.json')))



def force_zoom(ax, curves, t0, t1, title, lim=True):
    """Zoom of the control force over [t0, t1] drawn as zero-order-hold steps (one step per 20 ms)."""
    for d, c, ls, lw in curves:
        k = (d['t'] >= t0 - 1e-9) & (d['t'] <= t1 + 1e-9)
        ax.step(d['t'][k], d['u'][k], where='post', color=c, ls=ls, lw=lw)
    if lim:
        for s in (10, -10):
            ax.axhline(s, color='red', lw=0.7, ls='--', alpha=0.5)
        ax.set_ylim(-11, 11)
    ax.set_xlim(t0, t1)
    ax.set_title(title)
    ax.set_xlabel('Time (s)')


def fig3():
    m = metrics('nominal')['S1']
    fig = plt.figure(figsize=(7.0, 8.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1.0], height_ratios=[1, 1, 1])
    ax = [fig.add_subplot(gs[0, :]), None, None]
    ax[1] = fig.add_subplot(gs[1, :], sharex=ax[0])
    ax[2] = fig.add_subplot(gs[2, 0], sharex=ax[0])
    axz = fig.add_subplot(gs[2, 1])
    curves = []
    for nm in setup.CLASSICAL:
        d = load('nominal', 'S1', nm)
        c, ls, lw = STY[nm]
        ax[0].plot(d['t'], d['xT'], color=c, ls=ls, lw=lw, label=nm)
        ax[1].plot(d['t'], np.degrees(d['phi']), color=c, ls=ls, lw=lw, label=nm)
        ax[2].plot(d['t'], d['u'], color=c, ls=ls, lw=lw, label=nm)
        curves.append((d, c, ls, lw))
    band = m['PD']['band']
    for s in (band, -band):
        ax[0].axhline(s, color='gray', lw=0.7, ls=':')
    ax[0].set_ylabel(r'Trolley position $x_\mathrm{T}$ (m)')
    ax[0].set_title('(a) Trolley position')
    ax[0].legend(ncol=3, loc='upper right', framealpha=0.92)
    ax[1].set_ylabel(r'Swing angle $\varphi$ (deg)')
    ax[1].set_title('(b) Swing angle')
    ax[2].set_ylabel(r'Control force $F$ (kN)')
    ax[2].set_title('(c) Control force')
    ax[2].set_ylim(-11, 11)
    for s in (10, -10):
        ax[2].axhline(s, color='red', lw=0.7, ls='--', alpha=0.5)
    ax[2].set_xlabel('Time (s)')
    ax[2].set_xlim(0, 30)
    force_zoom(axz, curves, 0.0, 1.5, '(d) Control force, 0-1.5 s')
    ax[1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'Fig3_classical_S1.png'))
    plt.close(fig)


def fig4():
    m = metrics('nominal')['S1']
    fig = plt.figure(figsize=(7.0, 8.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1.0])
    ax = [fig.add_subplot(gs[0, :]), None, None]
    ax[1] = fig.add_subplot(gs[1, :], sharex=ax[0])
    ax[2] = fig.add_subplot(gs[2, 0], sharex=ax[0])
    axz = fig.add_subplot(gs[2, 1])
    curves = []
    for nm in ('PID (optimal)', 'LQR', 'MPC'):
        d = load('nominal', 'S1', nm)
        c, ls, lw = STY[nm]
        if nm == 'LQR':
            ls, c = '--', '#555555'
        ts = m[nm]['Ts']
        ax[0].plot(d['t'], d['xT'], color=c, ls=ls, lw=lw, label=f'{nm}, $t_s$ = {ts:.2f} s')
        ax[1].plot(d['t'], np.degrees(d['phi']), color=c, ls=ls, lw=lw, label=nm)
        ax[2].plot(d['t'], d['u'], color=c, ls=ls, lw=lw, label=nm)
        curves.append((d, c, ls, lw))
        if np.isfinite(ts):
            ax[0].axvline(ts, color=c, ls=':', lw=0.9)
    band = m['MPC']['band']
    for s in (band, -band):
        ax[0].axhline(s, color='gray', lw=0.7, ls=':')
    ax[0].set_ylabel(r'Trolley position $x_\mathrm{T}$ (m)')
    ax[0].set_title('(a) Trolley position')
    ax[0].legend(loc='upper right', framealpha=0.92)
    ax[1].set_ylabel(r'Swing angle $\varphi$ (deg)')
    ax[1].set_title('(b) Swing angle')
    ax[2].set_ylabel(r'Control force $F$ (kN)')
    ax[2].set_title('(c) Control force')
    ax[2].set_ylim(-11, 11)
    for s in (10, -10):
        ax[2].axhline(s, color='red', lw=0.7, ls='--', alpha=0.5)
    ax[2].set_xlabel('Time (s)')
    ax[2].set_xlim(0, 30)
    force_zoom(axz, curves, 0.0, 1.5, '(d) Control force, 0-1.5 s')
    ax[1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'Fig4_MPC_PID_S1.png'))
    plt.close(fig)


def fig5():
    A, B, Ad, Bd = setup.design_model()
    Wc = np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(4)])
    sv = np.linalg.svd(Wc, compute_uv=False)
    ol = np.linalg.eigvals(A)
    K, Pm, evz = setup.lqr_gain()
    evs = z_to_s(evz, P.TS)
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.5))
    ax[0].bar(range(1, 5), sv, color='#4a78a8', edgecolor='k', hatch='//')
    ax[0].set_yscale('log')
    ax[0].set_xticks(range(1, 5))
    ax[0].set_xlabel('Singular-value index')
    ax[0].set_ylabel('Magnitude (log scale)')
    ax[0].set_title('(a) Singular values of $\\mathcal{C}$')
    for i, v in enumerate(sv):
        ax[0].text(i + 1, v * 1.25, f'{v:.4g}', ha='center', fontsize=7.5)
    ax[0].set_ylim(sv.min() / 3, sv.max() * 4)
    ax[1].plot(ol.real, ol.imag, 'x', color='#c0392b', ms=11, mew=2.2)
    ax[1].set_xlim(-1, 1)
    ax[1].set_ylim(-4.7, 4.7)
    ax[1].set_xlabel('Real (s$^{-1}$)')
    ax[1].set_ylabel('Imaginary (s$^{-1}$)')
    ax[1].set_title('(b) Open-loop poles')
    ax[1].axhline(0, color='gray', lw=0.6)
    ax[1].axvline(0, color='gray', lw=0.6)
    ax[1].text(0.08, 3.84, r'$\pm j\omega_c$', fontsize=8.5, va='center')
    ax[1].text(0.08, 0.35, 'double pole', fontsize=8)
    ax[2].plot(evs.real, evs.imag, 'x', color='#2e7d32', ms=11, mew=2.2)
    ax[2].set_xlabel('Real (s$^{-1}$)')
    ax[2].set_ylabel('Imaginary (s$^{-1}$)')
    ax[2].set_title('(c) LQR closed-loop poles')
    ax[2].axhline(0, color='gray', lw=0.6)
    ax[2].axvline(0, color='gray', lw=0.6)
    ax[2].set_ylim(-1.2, 1.2)
    ins = ax[2].inset_axes([0.12, 0.57, 0.55, 0.38])
    ins.plot(evs.real, evs.imag, 'x', color='#2e7d32', ms=7, mew=1.6)
    ins.set_xlim(-8, 0.5)
    ins.set_ylim(-0.6, 0.6)
    ins.axhline(0, color='gray', lw=0.5)
    ins.axvline(0, color='gray', lw=0.5)
    ins.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'Fig5_controllability_poles.png'))
    plt.close(fig)
    return sv, ol, evs, K


def fig6():
    names = ('PID (optimal)', 'LQR', 'MPC', 'MPC-SC')
    fig = plt.figure(figsize=(7.0, 10.2))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.55, 1.0])
    ax = [fig.add_subplot(gs[0, :])]
    for r in (1, 2):
        ax.append(fig.add_subplot(gs[r, :], sharex=ax[0]))
    ax.append(fig.add_subplot(gs[3, 0], sharex=ax[0]))
    axz = fig.add_subplot(gs[3, 1])
    curves = []
    for nm in names:
        d = load('nominal', 'S2', nm)
        c, ls, lw = STY[nm]
        if nm == 'LQR':
            ls, c = '-.', '#555555'
        ax[0].plot(d['t'], d['xT'], color=c, ls=ls, lw=lw, label=nm)
        ax[1].plot(d['t'], d['vT'], color=c, ls=ls, lw=lw, label=nm)
        ax[2].plot(d['t'], np.degrees(d['phi']), color=c, ls=ls, lw=lw, label=nm)
        ax[3].plot(d['t'], d['u'], color=c, ls=ls, lw=lw, label=nm)
        curves.append((d, c, ls, lw))
    for s in (setup.V_MAX, -setup.V_MAX):
        ax[1].axhline(s, color='#8c564b', lw=0.8, ls=':')
    for s in (2.0, -2.0):
        ax[2].axhline(s, color='#8c564b', lw=0.8, ls=':')
    ax[0].set_ylabel(r'$x_\mathrm{T}$ (m)')
    ax[0].set_title('(a) Trolley position')
    ax[0].legend(loc='upper right', framealpha=0.92)
    ax[1].set_ylabel(r'$\dot{x}_\mathrm{T}$ (m/s)')
    ax[1].set_title('(b) Trolley velocity (dotted: MPC-SC limit)')
    ax[2].set_ylabel(r'$\varphi$ (deg)')
    ax[2].set_title('(c) Swing angle (dotted: MPC-SC limit)')
    ax[3].set_ylabel(r'$F$ (kN)')
    ax[3].set_title('(d) Control force')
    ax[3].set_ylim(-11, 11)
    ax[3].set_xlabel('Time (s)')
    ax[3].set_xlim(0, 30)
    force_zoom(axz, curves, 0.0, 1.5, '(e) Control force, 0-1.5 s', lim=False)
    axz.set_ylim(-10.8, 10.8)
    ax[2].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'Fig6_large_move_S2.png'))
    plt.close(fig)


def STY8(nm):
    # in Fig. 8 PD and MPC appear together; MPC is drawn in teal to distinguish it from PD
    return ('#00a6a6', '-', 2.0) if nm == 'MPC' else STY[nm]


def fig8():
    """Disturbances acting on the beam: D1 time responses, force zoom, and the pulse-duration sweep."""
    dm = json.load(open(os.path.join(RES, 'metrics_disturbance.json')))
    sw = json.load(open(os.path.join(RES, 'disturbance_sweep.json')))
    names = setup.CLASSICAL + ['MPC']
    fig = plt.figure(figsize=(7.0, 8.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1.0])
    axl = [fig.add_subplot(gs[0, 0])]
    axl += [fig.add_subplot(gs[r, 0], sharex=axl[0]) for r in (1, 2)]
    axr = [fig.add_subplot(gs[r, 1]) for r in range(3)]
    curves = []
    for nm in names:
        d = load('disturbance', 'D1', nm)
        c, ls, lw = STY8(nm)
        lab = 'MPC (= MPC-SC)' if nm == 'MPC' else nm
        axl[0].plot(d['t'], 1e3 * d['xT'], color=c, ls=ls, lw=lw, label=lab)
        axl[1].plot(d['t'], np.degrees(d['phi']), color=c, ls=ls, lw=lw, label=lab)
        axl[2].plot(d['t'], d['u'], color=c, ls=ls, lw=lw, label=lab)
        curves.append((d, c, ls, lw))
    for a in axl:
        a.axvspan(2.0, 3.0, color='0.85', alpha=0.6, lw=0)
    for s in (25, -25):
        axl[0].axhline(s, color='gray', lw=0.7, ls=':')
    axl[0].set_ylabel(r'$x_\mathrm{T}$ (mm)')
    axl[0].set_title('(a) Trolley position (D1)')
    axl[1].set_ylabel(r'$\varphi$ (deg)')
    axl[1].set_title('(b) Swing angle (D1)')
    axl[2].set_ylabel(r'$F$ (kN)')
    axl[2].set_title('(c) Control force (D1)')
    axl[2].set_xlabel('Time (s)')
    axl[2].set_xlim(0, 30)
    for i in (0, 1):
        plt.setp(axl[i].get_xticklabels(), visible=False)
    axr[0].axvspan(2.0, 3.0, color='0.85', alpha=0.6, lw=0)
    force_zoom(axr[0], curves, 1.9, 3.5, '(d) Control force, 1.9-3.5 s', lim=False)
    durs = sorted(sw, key=float)
    x = np.array([float(k) for k in durs])
    for nm in names:
        c, ls, lw = STY8(nm)
        axr[1].plot(x, [sw[k][nm]['phi_peak'] for k in durs], color=c, ls=ls, lw=lw, marker='o', ms=2.5)
        axr[2].plot(x, [sw[k][nm]['dx_peak_mm'] for k in durs], color=c, ls=ls, lw=lw, marker='o', ms=2.5)
    axr[1].set_title('(e) Peak swing, 1 kN pulse')
    axr[1].set_ylabel(r'$|\varphi|_{\max}$ (deg)')
    axr[2].set_title('(f) Peak trolley excursion, 1 kN pulse')
    axr[2].set_ylabel(r'$|x_\mathrm{T}|_{\max}$ (mm)')
    axr[2].set_yscale('log')
    for a in axr[1:]:
        a.set_xlabel('Pulse duration (s)')
        a.set_xlim(0, 6.2)
    h, l = axl[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, framealpha=0.95, bbox_to_anchor=(0.5, 1.035))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'Fig8_disturbance.png'))
    plt.close(fig)


def fig7():
    mc = metrics('montecarlo')
    keys = [k for k in mc]
    names = setup.ALL
    short = {'PD': 'PD', 'PID (soft)': 'PID\nsoft', 'PID (medium)': 'PID\nmed.', 'PID (optimal)': 'PID\nopt.',
             'PID (hard)': 'PID\nhard', 'LQR': 'LQR', 'MPC': 'MPC', 'MPC-SC': 'MPC\nSC'}
    lab = [short[nm] for nm in names]          # labels follow the order of the data
    panels = [('Ts', 'Settling time $t_s$ (s)', None), ('phi_peak', r'Peak swing $|\varphi|_{\max}$ (deg)', None),
              ('work', 'Absolute mechanical work (kJ)', None), ('e_final_mm', r'$|x_\mathrm{T}(30\ \mathrm{s})|$ (mm)', 'log')]
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.6))
    for (key, yl, sc), ax, tl in zip(panels, axs.ravel(), ['(a)', '(b)', '(c)', '(d)']):
        ax.set_title(tl, loc='left', fontsize=10.5)
        data = []
        for nm in names:
            v = np.array([mc[k][nm][key] for k in keys])
            if key == 'Ts':
                v = np.where(np.isfinite(v), v, 31.0)
            if key == 'e_final_mm':
                v = np.maximum(v, 1e-3)
            data.append(v)
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker='.', ms=3, alpha=0.5))
        for patch, nm in zip(bp['boxes'], names):
            patch.set_facecolor(STY[nm][0])
            patch.set_alpha(0.45)
        for med in bp['medians']:
            med.set_color('k')
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(lab, fontsize=8)
        ax.set_ylabel(yl)
        if sc:
            ax.set_yscale(sc)
        if key == 'Ts':
            ax.axhline(30, color='gray', lw=0.7, ls='--')
            ax.set_ylim(0, 34)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'Fig7_monte_carlo.png'))
    plt.close(fig)


if __name__ == '__main__':
    which = sys.argv[1:] or ['3', '4', '5', '6', '7', '8']
    for w in which:
        globals()['fig' + w]()
        print('Fig', w, 'done')
