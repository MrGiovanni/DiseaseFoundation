"""Score one baseline on the Merlin test set and check it against our results.

    python baselines/check.py MODEL                    # our scores (baselines/scores/MODEL.csv.gz): AUC + check
    python baselines/check.py MODEL --scores FILE      # your scores: per-CT check, and AUC + check on the full set

MODEL: spectre, jolia, merlin, nv_reason_ct, flexict, radfinder, radar.
1. Per-CT check (with --scores): every score in FILE is compared with ours for the same CT and finding.
2. AUC (when FILE has all 4,990 test CTs): score.py's protocol, with the organ volumes of baselines/organ_volumes.csv.gz;
   the per-disease AUCs are compared with baselines/expected_auc.csv.
Needs numpy, pandas, scipy and PyYAML.
"""
import argparse
import os
import sys

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import score as S                                                    # noqa: E402  (the repository's scorer)

MODELS = {'spectre': 'SPECTRE', 'jolia': 'Jolia', 'merlin': 'Merlin', 'nv_reason_ct': 'NV-Reason-CT', 'flexict': 'FlexiCT',
          'radfinder': 'RadFinder', 'radar': 'RADAR'}
KEY = ['case', 'organ', 'code']


def disease_name(name):
    """The disease name as score.py gets it (disease_foundation.prompts.tag, without torch)."""
    p = str(name)
    family, _, value = p.partition(':') if p.split(':', 1)[0] in ('name', 'snomed', 'radlex') else ('name', ':', p)
    return ' '.join(value.strip().lower().split()) if family == 'name' else value


def read(path):
    exact = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}   # pandas 3 reads floats exactly
    return pd.read_csv(path, dtype={'case': str, 'organ': str, 'code': str}, keep_default_na=False, **exact)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', choices=MODELS)
    ap.add_argument('--scores', help='your score file (default: ours, baselines/scores/MODEL.csv.gz)')
    a = ap.parse_args()
    ours_f = f'{HERE}/scores/{a.model}.csv.gz'
    name = MODELS[a.model]
    ok = True
    cases = open(f'{REPO}/data/official_test_cases.txt').read().split()

    if a.scores:
        mine, ours = read(a.scores), read(ours_f)
        ours = ours[ours.case.isin(set(mine.case))]
        j = ours.merge(mine, on=KEY, how='left', suffixes=('_ours', ''))
        lacking = int(j.score.isna().sum())
        d = (j.score - j.score_ours).abs()
        same = lacking == 0 and bool((d == 0).all())
        print(f'Per-CT check: {mine.case.nunique()} CTs, {len(j)} scores; missing {lacking}; '
              f'max abs diff {d.max():.3g}; identical {int((d == 0).sum())} / {len(j)} -> {"MATCH" if same else "MISMATCH"}')
        ok &= same
        scores_f = a.scores
        if set(cases) - set(mine.case):
            print(f'AUC: skipped ({mine.case.nunique()} of the {len(cases)} test CTs; the AUC needs them all)')
            sys.exit(0 if ok else 1)
    else:
        scores_f = ours_f

    labels = pd.read_csv(f'{REPO}/data/merlin_official_test_labels_prop.csv.gz', dtype={'case': str, 'code': str})
    names = {}                                       # (organ, code) -> disease name, as score.py reads it from the YAML
    for organ, ds in yaml.safe_load(open(f'{REPO}/prompts/merlin_test.yaml')).items():
        for d in ds:
            for c in str(d.get('code', d['name'])).split('+'):
                names[organ.replace('_', ' ').replace('gall bladder', 'gallbladder'), c] = disease_name(d['name'])
    scores, volume = S.load_score_file(scores_f, ['score'], f'{HERE}/organ_volumes.csv.gz')
    _, per_disease, per_organ, overall = S.evaluate(labels, scores, volume, names, ['score'])
    row = (100 * per_organ.score).round(1)
    print(f'{name}: mean AUC {100 * overall["score"]:.4f} % over {len(per_organ)} organs, {len(per_disease)} diseases')
    print('Per organ (%): ' + ', '.join(f'{o} {v}' for o, v in row.items()))
    exp = pd.read_csv(f'{HERE}/expected_auc.csv', keep_default_na=False)
    exp = exp[exp[name] != ''].assign(expected=lambda x: x[name].astype(float))
    j = exp.merge(per_disease, on=['organ', 'code'], how='outer', indicator=True)
    d = (j.score - j.expected).abs().max()
    same = bool((j._merge == 'both').all()) and d < 1e-9
    print(f'Per-disease AUC vs baselines/expected_auc.csv: {int((j._merge == "both").sum())} / {len(exp)} diseases, '
          f'max abs diff {d:.2g} -> {"MATCH" if same else "MISMATCH"}')
    ok &= same
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
