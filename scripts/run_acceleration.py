"""Peak trolley and beam accelerations (Reviewer 2, round 2, comment 3.5) -> results/acceleration.json.

S1, S2 and R7 (0.1 s drive lag) are repeated for all controllers with plant.step_zoh_acc, which advances
the state with the same arithmetic as plant.step_zoh and evaluates the accelerations from the equations of
motion at every 0.5 ms sub-step and at the end of each sampling interval. The trajectories are compared with
the stored runs (results/runs/nominal, results/runs/robust) to confirm that the logged runs are the reported
ones. Reported per run:
  aT_peak      max |d2x_T/dt2| over 30 s (m/s^2)
  aT_peak_t    time of the peak (s, start of the sampling interval)
  aT_peak_after max |d2x_T/dt2| after the first 0.1 s (m/s^2)
  aB_peak      max |d2X_C/dt2| of the beam centre of mass (m/s^2)
  aT_p99       99th percentile of the per-interval peaks (m/s^2)
"""
import os as _os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '1')
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from sim import setup, scenarios as SC, simulate as S

RES = os.path.join(os.path.dirname(__file__), '..', 'results')


def fname(name):
    return name.replace(' ', '_').replace('(', '').replace(')', '') + '.npz'


def job(args):
    group, key, name, sc = args
    log = S.run_nonlinear(setup.build(name), sc, track_acc=True)
    ref = np.load(os.path.join(RES, 'runs', group, key, fname(name)))
    t, aT, aB = log['t'], log['aT'][:-1], log['aB'][:-1]
    k = int(np.argmax(aT))
    after = t[:-1] >= 0.1 - 1e-12
    r = dict(aT_peak=float(aT.max()), aT_peak_t=float(t[k]), aT_peak_after=float(aT[after].max()),
             aB_peak=float(aB.max()), aT_p99=float(np.percentile(aT, 99)),
             dxT_vs_stored=float(np.max(np.abs(log['xT'] - ref['xT']))),
             du_vs_stored=float(np.max(np.abs(log['u'] - ref['u']))))
    return group, key, name, r


if __name__ == '__main__':
    nom, rob = SC.nominal_set(), SC.robustness_set()
    J = [('nominal', k, c, nom[k]) for k in ('S1', 'S2') for c in setup.ALL]
    J += [('robust', 'R7', c, rob['R7']) for c in setup.ALL]
    out = {}
    with ProcessPoolExecutor(12) as ex:
        for group, key, name, r in ex.map(job, J):
            out.setdefault(key, {})[name] = r
            print(f'{key:3s} {name:14s} aT_peak {r["aT_peak"]:6.2f} at {r["aT_peak_t"]:.2f} s, after 0.1 s '
                  f'{r["aT_peak_after"]:6.2f}, beam {r["aB_peak"]:5.2f} m/s2; |dxT| vs stored {r["dxT_vs_stored"]:.1e}',
                  flush=True)
    json.dump(out, open(os.path.join(RES, 'acceleration.json'), 'w'), indent=1)
