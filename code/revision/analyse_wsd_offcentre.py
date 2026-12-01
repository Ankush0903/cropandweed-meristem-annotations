"""
WSD results stratified by how far the GT stem lies from its GT box centre ("offset") -- the weeds on which
a stem localiser can beat the box centre (C_geo). Offset is a property of the annotation, not of any
prediction (it equals oracle_cgeo_err), so the strata are the same for every run. In the oracle setting
C_geo error equals the offset by construction, which is what makes these strata the hard cases for C_geo.

Reads eval_wsd.py per_weed.csv files; per stratum: n, mean [95% bootstrap CI] / median px error for C_geo and
the hybrid, paired Wilcoxon p (hybrid vs C_geo), share of weeds where the hybrid is closer.

  python analyse_wsd_offcentre.py --runs wsd-hybrid-yolowsd-test10 wsd-hybrid-florencewsd-test10
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from run_cnw_meristem import ROOT

STRATA = [('all', lambda d: d.off >= 0), ('off<=2', lambda d: d.off <= 2), ('2<off<=5', lambda d: (d.off > 2) & (d.off <= 5)),
          ('off>5', lambda d: d.off > 5), ('off>2', lambda d: d.off > 2), ('off>3', lambda d: d.off > 3),
          ('off>10', lambda d: d.off > 10), ('rel>0.05', lambda d: d.rel > 0.05), ('rel>0.10', lambda d: d.rel > 0.10)]


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return [round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


def compare(cg, hy):
    ok = np.isfinite(cg) & np.isfinite(hy)
    cg, hy = cg[ok], hy[ok]
    if len(cg) < 2:
        return {'n': int(len(cg))}
    p = float(wilcoxon(hy, cg).pvalue) if np.any(hy != cg) else 1.0
    return {'n': int(len(cg)),
            'cgeo': {'mean': round(float(cg.mean()), 2), 'ci': boot_ci(cg), 'median': round(float(np.median(cg)), 2)},
            'hybrid': {'mean': round(float(hy.mean()), 2), 'ci': boot_ci(hy), 'median': round(float(np.median(hy)), 2)},
            'hybrid_closer': round(float((hy < cg).mean()), 3), 'wilcoxon_p': p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='results/wsd/<run> directories')
    ap.add_argument('--out', default=f'{ROOT}/results/wsd/offcentre_summary.json')
    args = ap.parse_args()

    out, lines = {}, []
    for run in args.runs:
        d = pd.read_csv(f'{ROOT}/results/wsd/{run}/per_weed.csv')
        d = d[d.test10]
        d['off'] = d.oracle_cgeo_err  # |GT stem - GT box centre|
        d['rel'] = d.off / np.hypot(d.box_w, d.box_h)
        out[run] = {}
        for name, f in STRATA:
            s = d[f(d)]
            out[run][name] = {'share': round(len(s) / len(d), 4),
                              'oracle': compare(s.oracle_cgeo_err.values, s.oracle_hybrid_err.values),
                              'e2e': compare(s.e2e_cgeo_err.values, s.e2e_hybrid_err.values)}
            for setting in ['oracle', 'e2e']:
                r = out[run][name][setting]
                if 'cgeo' in r:
                    lines.append(f"{run:34s} {name:9s} {setting:6s} n={r['n']:5d} "
                                 f"C_geo {r['cgeo']['mean']:5.2f} {r['cgeo']['ci']} med {r['cgeo']['median']:5.2f} | "
                                 f"hybrid {r['hybrid']['mean']:5.2f} {r['hybrid']['ci']} med {r['hybrid']['median']:5.2f} | "
                                 f"closer {r['hybrid_closer']:.2f} p={r['wilcoxon_p']:.2g}")
                else:
                    lines.append(f"{run:34s} {name:9s} {setting:6s} n={r['n']:5d} (too few)")
    json.dump(out, open(args.out, 'w'), indent=2)
    print('\n'.join(lines))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
