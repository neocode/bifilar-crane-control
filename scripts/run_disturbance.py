"""Disturbances acting on the beam (Reviewer 1, round 2) -> results/metrics_disturbance.json,
results/disturbance_sweep.json, time series in results/runs/disturbance/.

All runs start at rest with the trolley at the target (x_T(0) = 0), use the nominal plant and the
nominal controllers, and last 30 s; the external force acts on the beam centre of mass from t0 = 2 s:
  D1  longitudinal rectangular pulse 1 kN, 1 s (gust or push),
  D2  longitudinal short pulse 5 kN, 0.1 s (impulse 0.5 kN s, e.g. a bump),
  D3  longitudinal step 1 kN (twice the load force of S5),
  D4  lateral rectangular pulse 1 kN, 1 s (perpendicular to the rail),
  D5  longitudinal rectangular pulse 2 kN, 1 s (swing limit of MPC-SC becomes active),
  D6  longitudinal step 2 kN (static deflection 2.92 deg exceeds the 2 deg limit of MPC-SC).
Sweep: longitudinal 1 kN pulses of duration 0.1-6 s (peak swing, peak trolley excursion, recovery).
The force is sampled at the controller instants and held over the 20 ms interval, so durations that are not
multiples of 20 ms act for the next multiple (0.75 s -> 0.76 s, 1.25 s -> 1.26 s).

Recovery time t_rec: time from the onset t0 until x_T stays within the 25 mm band and |phi| within 0.1 deg
until 30 s (not defined for the step D3, whose static deflection exceeds the swing band).
"""
import os as _os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '1')
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from sim import setup, simulate as S, metrics as Mx

RES = os.path.join(os.path.dirname(__file__), '..', 'results')
T0 = 2.0
BAND = 0.025
PHI_BAND = 0.1
DURATIONS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]


def cases():
    return {
        'D1': S.Scenario('D1: 1 kN longitudinal pulse on the beam, 2-3 s', xT0=0.0, wind_x=1000.0,
                         wind_t=(T0, T0 + 1.0)),
        'D2': S.Scenario('D2: 5 kN longitudinal pulse on the beam, 2-2.1 s', xT0=0.0, wind_x=5000.0,
                         wind_t=(T0, T0 + 0.1)),
        'D3': S.Scenario('D3: 1 kN longitudinal step on the beam from 2 s', xT0=0.0, wind_x=1000.0,
                         wind_t=(T0, 1e9)),
        'D4': S.Scenario('D4: 1 kN lateral pulse on the beam, 2-3 s', xT0=0.0, wind_y=1000.0,
                         wind_t=(T0, T0 + 1.0)),
        'D5': S.Scenario('D5: 2 kN longitudinal pulse on the beam, 2-3 s', xT0=0.0, wind_x=2000.0,
                         wind_t=(T0, T0 + 1.0)),
        'D6': S.Scenario('D6: 2 kN longitudinal step on the beam from 2 s', xT0=0.0, wind_x=2000.0,
                         wind_t=(T0, 1e9)),
    }


def recovery(t, xT, phi_deg):
    bad = np.where((np.abs(xT) > BAND) | (np.abs(phi_deg) > PHI_BAND))[0]
    if len(bad) == 0:
        return 0.0
    if bad[-1] == len(t) - 1:
        return np.inf
    return float(t[bad[-1] + 1] - T0)


def evaluate(log, ctrl, step):
    t, xT, phi, u = log['t'], log['xT'], np.degrees(log['phi']), log['u']
    on = t >= T0
    m = dict(dx_peak_mm=float(1e3 * np.max(np.abs(xT[on]))), phi_peak=float(np.max(np.abs(phi[on]))),
             F_peak=float(np.max(np.abs(u[on]))), work=float(log['work'] / 1e3),
             xT_end_mm=float(1e3 * xT[-1]), phi_end=float(phi[-1]),
             phi_res=float(np.max(np.abs(phi[t >= t[-1] - 5.0]))),
             t_rec=float('nan') if step else recovery(t, xT, phi),
             yc_peak_mm=float(1e3 * np.max(np.abs(log['yc']))),
             theta_peak_deg=float(np.degrees(np.max(np.abs(log['theta'])))),
             vT_peak=float(np.max(np.abs(log['vT']))), vT_end=float(log['vT'][-1]),
             u_rms_res=float(np.sqrt(np.mean(u[t >= t[-1] - 10.0] ** 2))),
             Trope=float(np.nanmax(log['Trope']) / 1e3))
    if hasattr(ctrl, 'term_ok') and len(ctrl.term_ok):
        m['term_ok_frac'] = float(np.mean(ctrl.term_ok))
    if hasattr(ctrl, 'slack') and len(ctrl.slack):
        sl = np.array(ctrl.slack)
        m['slack_swing_max'], m['slack_speed_max'] = float(np.nanmax(sl[:, 0])), float(np.nanmax(sl[:, 1]))
        m['fallbacks'] = int(ctrl.fallbacks)
    if hasattr(ctrl, 'xia'):
        m['xiT_end'], m['xia_end'] = float(ctrl.xiT), float(ctrl.xia)
    return m


def job(args):
    kind, key, name, sc, save = args
    ctrl = setup.build(name)
    log = S.run_nonlinear(ctrl, sc)
    m = evaluate(log, ctrl, step=(sc.wind_t[1] > 1e8))
    if save:
        d = os.path.join(RES, 'runs', 'disturbance', key)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, name.replace(' ', '_').replace('(', '').replace(')', '') + '.npz'),
                            **{k: v for k, v in log.items() if isinstance(v, np.ndarray)})
    return kind, key, name, m


if __name__ == '__main__':
    t_start = time.time()
    J = [('case', k, c, sc, True) for k, sc in cases().items() for c in setup.ALL]
    for d in DURATIONS:
        sc = S.Scenario(f'1 kN pulse, {d} s', xT0=0.0, wind_x=1000.0, wind_t=(T0, T0 + d))
        J += [('sweep', f'{d:g}', c, sc, False) for c in setup.ALL]
    J.sort(key=lambda j: 0 if j[2] == 'MPC-SC' else (1 if j[2] == 'MPC' else 2))
    out, sweep = {}, {}
    with ProcessPoolExecutor(20) as ex:
        for kind, key, name, m in ex.map(job, J, chunksize=1):
            (out if kind == 'case' else sweep).setdefault(key, {})[name] = m
    json.dump(out, open(os.path.join(RES, 'metrics_disturbance.json'), 'w'), indent=1)
    json.dump(sweep, open(os.path.join(RES, 'disturbance_sweep.json'), 'w'), indent=1)
    for k in out:
        print(k)
        for c in setup.ALL:
            m = out[k][c]
            print(f'  {c:14s} dx {m["dx_peak_mm"]:7.1f} mm  phi {m["phi_peak"]:5.2f} deg  F {m["F_peak"]:5.2f} kN  '
                  f't_rec {m["t_rec"]:6.2f} s  x(30) {m["xT_end_mm"]:7.1f} mm  phi_res {m["phi_res"]:5.3f}  '
                  f'W {m["work"]:5.2f} kJ  y {m["yc_peak_mm"]:6.1f} mm  term {m.get("term_ok_frac", "-")}')
    print(f'{len(J)} runs in {time.time() - t_start:.0f} s')
