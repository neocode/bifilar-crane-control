"""Terminal-set check of the MPC variants in the Monte Carlo samples with limit cycles, continued to 300 s
(Reviewer 2, round 2, comment 3.6) -> results/terminal_limit_cycles.json.

For R1-R7 and the 200 Monte Carlo samples over 30 s the fraction of sampling instants at which the predicted
terminal state lies in X_f is stored in results/metrics_robust.json and results/metrics_montecarlo.json
(field term_ok_frac); this script summarizes those values and repeats the limit-cycle samples of
results/limit_cycles.json over 300 s with the terminal-set check enabled.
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


def job(args):
    key, name, sc = args
    sc.T = 300.0
    ctrl = setup.build(name)
    log = S.run_nonlinear(ctrl, sc)
    t, u = log['t'], log['u']
    ok = np.array(ctrl.term_ok, bool)
    last = t[:-1] >= 290.0
    return key, name, dict(term_ok_frac=float(ok.mean()), term_ok_frac_290_300=float(ok[last].mean()),
                           n_steps=int(ok.size),
                           rms_290_300=float(np.sqrt(np.mean(u[t >= 290.0] ** 2))),
                           sat_frac_290_300=float(np.mean(np.abs(u[t >= 290.0]) >= 0.999 * 10.0)))


if __name__ == '__main__':
    lc = json.load(open(os.path.join(RES, 'limit_cycles.json')))
    mc = SC.monte_carlo_set()
    J = []
    for k, v in lc.items():
        if k.startswith('_'):
            continue
        group, key, name = k.split('/')
        if group == 'montecarlo' and name.startswith('MPC') and v['class'] == 'limit_cycle':
            J.append((key, name, mc[key]))
    out = {'limit_cycles_300s': {}}
    with ProcessPoolExecutor(len(J)) as ex:
        for key, name, r in ex.map(job, J):
            out['limit_cycles_300s'][f'{key}/{name}'] = r
            print(key, name, r, flush=True)
    rob = json.load(open(os.path.join(RES, 'metrics_robust.json')))
    mcm = json.load(open(os.path.join(RES, 'metrics_montecarlo.json')))
    for name in ('MPC', 'MPC-SC'):
        fr = {k: rob[k][name]['term_ok_frac'] for k in rob}
        fm = np.array([mcm[k][name]['term_ok_frac'] for k in mcm if not k.startswith('_')])
        out[name] = dict(robust=fr, mc_n=int(fm.size), mc_n_all_instants=int(np.sum(fm == 1.0)),
                         mc_min_frac=float(fm.min()), mc_median_frac_violating=float(np.median(fm[fm < 1])) if np.any(fm < 1) else None)
        print(name, out[name])
    json.dump(out, open(os.path.join(RES, 'terminal_limit_cycles.json'), 'w'), indent=1)
