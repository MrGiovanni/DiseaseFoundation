"""Shared by the baseline wrappers: the scored findings and the score file.

findings.csv lists the 113 findings scored on the Merlin test set: organ, code (the disease code of
prompts/merlin_test.yaml; '+' joins merged codes) and label (the finding's text, as given to the English-prompt
baselines). A score file has one row per CT and finding: case (Merlin id), organ, code, score.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FINDINGS = os.path.join(HERE, 'findings.csv')


def read_cases(path):
    return open(path).read().split()


def write_scores(scores, path, findings=FINDINGS):
    """scores: DataFrame case, label, score (labels outside findings.csv are dropped) -> the score file at path."""
    f = pd.read_csv(findings, keep_default_na=False)
    s = scores[['case', 'label', 'score']].merge(f, on='label', how='inner')
    per_case = s.groupby('case').label.nunique()
    short = per_case[per_case < len(f)]
    if len(short):
        raise SystemExit(f'{len(short)} CT(s) lack some findings, e.g. {list(short.index[:3])}')
    s = s[['case', 'organ', 'code', 'score']].sort_values(['case', 'organ', 'code'])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    s.to_csv(path, index=False)
    print(f'{path}: {s.case.nunique()} CTs x {len(f)} findings')
