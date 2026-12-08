"""Supplementary values of Sect. 3.4.5 that are not stored by run_disturbance.py -> results/disturbance_extra.json.

  1. Time from the onset of the 1 kN, 1 s pulse D1 until the swing-channel integrator of each PID set reaches its
     anti-windup bound |Kia xi_a| = F_max.
  2. Peak swing in D1 with the swing-channel integral gain switched off (Kia = 0, all other gains unchanged).
  3. Peak trolley excursion of PID (soft) for the 0.1 s pulse of the duration sweep and the time at which it occurs.
  4. First motion of the trolley in D1: minimum of x_T (against the force) and maximum (in its direction), with times.
Same scenarios, plant and controllers as run_disturbance.py.
"""
import os as _os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '1')
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from sim import setup, simulate as S

RES = os.path.join(os.path.dirname(__file__), '..', 'results')
T0 = 2.0
PIDS = ['PID (soft)', 'PID (medium)', 'PID (optimal)', 'PID (hard)']


def d1(duration=1.0):
    return S.Scenario(f'1 kN pulse, {duration} s', xT0=0.0, wind_x=1000.0, wind_t=(T0, T0 + duration))


def logged(ctrl):
    """Records the swing-channel integrator after every controller call."""
    base = type(ctrl)

    class Logged(base):
        def __call__(self, z, x_ref=0.0):
            out = base.__call__(self, z, x_ref)
            self.xia_log.append(self.xia)
            return out
    ctrl.__class__ = Logged
    ctrl.xia_log = []
    return ctrl


if __name__ == '__main__':
    out = {'integrator_bound_time_s': {}, 'phi_peak_Kia0_deg': {}, 'phi_peak_nominal_deg': {}, 'first_motion_D1': {}}
    for name in PIDS:
        c = logged(setup.build(name))
        log = S.run_nonlinear(c, d1())
        bound = c.Fmax / abs(c.Kia)
        xi = np.array(c.xia_log)
        tc = np.arange(len(xi)) * c.Ts                     # controller instants
        hit = np.where(np.abs(xi) >= bound * (1 - 1e-12))[0]
        out['integrator_bound_time_s'][name] = float(tc[hit[0]] - T0) if len(hit) else None
        on = log['t'] >= T0
        out['phi_peak_nominal_deg'][name] = float(np.degrees(np.max(np.abs(log['phi'][on]))))
        c0 = setup.build(name)
        c0.Kia = 0.0
        log0 = S.run_nonlinear(c0, d1())
        out['phi_peak_Kia0_deg'][name] = float(np.degrees(np.max(np.abs(log0['phi'][log0['t'] >= T0]))))
    for name in setup.ALL:
        log = S.run_nonlinear(setup.build(name), d1())
        t, x = log['t'], 1e3 * log['xT']
        on = t >= T0
        i0, i1 = np.argmin(x[on]), np.argmax(x[on])
        out['first_motion_D1'][name] = dict(xT_min_mm=float(x[on][i0]), t_min_s=float(t[on][i0]),
                                            xT_max_mm=float(x[on][i1]), t_max_s=float(t[on][i1]))
    log = S.run_nonlinear(setup.build('PID (soft)'), d1(0.1))
    t, x = log['t'], 1e3 * log['xT']
    on = t >= T0
    i = np.argmax(np.abs(x[on]))
    out['PID_soft_pulse_0.1s'] = dict(dx_peak_mm=float(abs(x[on][i])), t_peak_s=float(t[on][i]))
    json.dump(out, open(os.path.join(RES, 'disturbance_extra.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
