"""
Head-to-head on the WSD test10 split (146 images): Liu et al. YOLOv7 + stem regression (eval_wsd_liu.py)
vs our hybrid YOLOv8n + WSD-fine-tuned Florence-2 (eval_wsd.py), both end to end from their own detections.

Weeds are identified by (image, gt_id) -- both evaluators read the same GT (eval_wsd.load_gt, valid stems).
Reported per pair of runs:
  own detections : recall, stem error and box-centre error on the weeds each detector found
  paired         : weeds both detected -> stem error, bootstrap 95% CI, Wilcoxon p, share where ours is closer
  strata         : paired weeds by stem offset from the GT box centre (analyse_wsd_offcentre.STRATA)
  paper Dist     : their test.py metric (rms px at 2048), each run at its own confidence threshold

  python compare_wsd_liu_vs_hybrid.py --pairs wsd-liu-yolov7-stem-test10:wsd-hybrid-florencewsd-test10
"""
import argparse
import json

import numpy as np
import pandas as pd

from analyse_wsd_offcentre import STRATA, boot_ci, compare
from eval_wsd import summarise
from run_cnw_meristem import ROOT


def load(run):
    d = pd.read_csv(f'{ROOT}/results/wsd/{run}/per_weed.csv')
    d = d[d.test10].set_index(['image', 'gt_id'])
    s = json.load(open(f'{ROOT}/results/wsd/{run}/summary.json'))
    return d, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', required=True, help='liu_run:hybrid_run')
    ap.add_argument('--out', default=f'{ROOT}/results/wsd/liu_vs_hybrid.json')
    args = ap.parse_args()

    out = {}
    for pair in args.pairs:
        liu_run, hyb_run = pair.split(':')
        L, sL = load(liu_run)
        H, sH = load(hyb_run)
        assert L.index.equals(H.index) or set(L.index) == set(H.index), 'different GT weeds'
        H = H.loc[L.index]
        assert np.allclose(L.sx, H.sx) and np.allclose(L.sy, H.sy), 'GT stems differ'
        r = {'liu_run': liu_run, 'hybrid_run': hyb_run, 'gt_weeds': len(L),
             'conf': {'liu': sL['args']['conf'], 'hybrid': sH['args']['conf']}}
        for name, d in [('liu', L), ('hybrid', H)]:
            r[name] = {'recall': round(float(d.detected.mean()), 4),
                       'stem_err': summarise(d.e2e_hybrid_err), 'box_centre_err': summarise(d.e2e_cgeo_err),
                       'paper_dist_rms_px': (sL if name == 'liu' else sH)['test10']['paper_e2e_hybrid']['rms_px_2048']}
        both = L.detected.astype(bool) & H.detected.astype(bool)
        P = pd.DataFrame({'liu': L.e2e_hybrid_err[both], 'hyb': H.e2e_hybrid_err[both], 'off': L.oracle_cgeo_err[both],
                          'rel': L.oracle_cgeo_err[both] / np.hypot(L.box_w[both], L.box_h[both])})
        c = compare(P.liu.values, P.hyb.values)  # 'cgeo' slot = Liu, 'hybrid' slot = ours
        r['paired'] = {'n': c['n'], 'liu': c['cgeo'], 'hybrid': c['hybrid'], 'hybrid_closer': c['hybrid_closer'],
                       'wilcoxon_p': c['wilcoxon_p'],
                       'mean_diff_hybrid_minus_liu': round(float((P.hyb - P.liu).mean()), 3),
                       'mean_diff_ci': boot_ci((P.hyb - P.liu).values)}
        r['paired_strata'] = {}
        for name, f in STRATA:
            s = P[f(P)]
            cs = compare(s.liu.values, s.hyb.values)
            r['paired_strata'][name] = ({'n': cs['n'], 'liu_mean': cs['cgeo']['mean'], 'hybrid_mean': cs['hybrid']['mean'],
                                         'liu_median': cs['cgeo']['median'], 'hybrid_median': cs['hybrid']['median'],
                                         'hybrid_closer': cs['hybrid_closer'], 'wilcoxon_p': cs['wilcoxon_p']}
                                        if 'cgeo' in cs else {'n': cs['n']})
        out[pair] = r

        print(f"\n=== {liu_run} (conf {r['conf']['liu']})  vs  {hyb_run} (conf {r['conf']['hybrid']})  | {len(L)} GT weeds")
        for name in ['liu', 'hybrid']:
            m = r[name]
            print(f"{name:7s} recall {m['recall']:.3f} | stem {m['stem_err']['mean_px']:5.2f} / med {m['stem_err']['median_px']:5.2f}"
                  f" | own box centre {m['box_centre_err']['mean_px']:5.2f} / med {m['box_centre_err']['median_px']:5.2f}"
                  f" | paper Dist {m['paper_dist_rms_px']:6.2f} rms px")
        p = r['paired']
        print(f"paired n={p['n']}: Liu {p['liu']['mean']} {p['liu']['ci']} med {p['liu']['median']} | "
              f"hybrid {p['hybrid']['mean']} {p['hybrid']['ci']} med {p['hybrid']['median']} | "
              f"hybrid-Liu {p['mean_diff_hybrid_minus_liu']} {p['mean_diff_ci']} | hybrid closer {p['hybrid_closer']} "
              f"p={p['wilcoxon_p']:.2g}")
        for name, s in r['paired_strata'].items():
            if 'liu_mean' in s:
                print(f"  {name:9s} n={s['n']:4d} Liu {s['liu_mean']:5.2f} hybrid {s['hybrid_mean']:5.2f} "
                      f"closer {s['hybrid_closer']:.2f} p={s['wilcoxon_p']:.2g}")
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
