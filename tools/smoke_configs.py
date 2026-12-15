#!/usr/bin/env python3
"""Smoke-test every simulation config and every method in it at a small scale.

Each conf_files/*.yaml is shrunk (small N, few epochs, first value of every
grid) and each of its exp_types is run on its own through
lmmnn.simulation.simulation(), so one failing method does not hide others.

    python tools/smoke_configs.py                    # all configs
    python tools/smoke_configs.py conf_files/conf_glmm.yaml --exp lmmnn
    python tools/smoke_configs.py --skip dkl svdkl   # e.g. without gpytorch

Exits non-zero if anything fails.
"""
import argparse
import copy
import glob
import os
import sys
import tempfile
import time
import traceback
import warnings

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from lmmnn.simulation import simulation  # noqa: E402


def shrink(params, n=2000, epochs=3, max_q=100):
    p = copy.deepcopy(params)
    first = lambda v: [v[0]] if v else v
    p.update(N_list=[n], n_iter=1, epochs=epochs, verbose=False, log_params=False)
    for key in ['sig2e_list', 'p_censor_list', 'q_spatial_list']:
        if p.get(key):
            p[key] = first(p[key])
    for key in ['q_list', 'sig2b_list', 'rho_list', 'sig2b_spatial_list']:
        if p.get(key):
            p[key] = [first(v) for v in p[key]]
    if p.get('q_list'):
        p['q_list'] = [[min(v[0], max_q)] for v in p['q_list']]
    if p.get('q_spatial_list'):
        p['q_spatial_list'] = [min(p['q_spatial_list'][0], max_q)]
    return p


def cases(conf_files):
    for conf in conf_files:
        params = shrink(yaml.safe_load(open(conf)))
        name = os.path.basename(conf)
        yield name, params
        if params['mode'] == 'intercepts' and name == 'conf_random_intercepts.yaml':
            nl = copy.deepcopy(params)
            nl.update(Z_non_linear=True, Z_embed_dim_pct=10)
            yield name + '[Z_non_linear]', nl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('confs', nargs='*')
    ap.add_argument('--exp', nargs='*', help='only these exp_types')
    ap.add_argument('--skip', nargs='*', default=[], help='skip these exp_types')
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    confs = args.confs or sorted(glob.glob(os.path.join(root, 'conf_files', '*.yaml')))
    failures, out_dir = [], tempfile.mkdtemp()
    for name, params in cases(confs):
        for exp in params['exp_types']:
            if (args.exp and exp not in args.exp) or exp in args.skip:
                continue
            if params['Z_non_linear'] and exp != 'lmmnn':
                continue
            p = dict(params, exp_types=[exp])
            t0 = time.time()
            try:
                simulation(os.path.join(out_dir, 'res.csv'), p)
                print('OK    %-50s %-10s %5.1fs' % (name, exp, time.time() - t0), flush=True)
            except Exception as e:  # noqa: BLE001
                failures.append((name, exp))
                print('FAIL  %-50s %-10s %s' % (name, exp, repr(e)[:200]), flush=True)
                traceback.print_exc(limit=-4)
    print('\n%d failure(s)' % len(failures))
    for f in failures:
        print('  ', *f)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
