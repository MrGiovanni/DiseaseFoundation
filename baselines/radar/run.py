"""RADAR on the Merlin test CTs: the authors' test script (with merlin_test.patch) and our Chinese text prompts.

    python baselines/radar/run.py --radar damo-radar --cts CTS --out scores/radar.csv.gz [--cases baselines/subset20.txt]

--radar: the damo-radar clone, with merlin_test.patch applied and the weights in damo-radar/ckpt (see baselines/README.md).
--cts: the CTs made by baselines/prepare_cts.py (CTS/<merlin_id>.nii.gz).
The CTs run in chunks of 100 (RADAR scores each CT on its own); finished chunks are kept in --work, so a rerun resumes.
Score file: case, organ, code, score = RADAR's probability of the positive prompt for that organ and disease
(items.json: '{organ}：{disease}' vs '{organ}：未见明显异常'); an organ RADAR never found scores 0, as in RADAR's own metrics.
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CHUNK = 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--radar', required=True, help='damo-radar clone (patched, weights in ckpt/)')
    ap.add_argument('--cts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default=f'{REPO}/data/official_test_cases.txt')
    ap.add_argument('--work', help='chunk lists and RADAR outputs (default: OUT without .csv.gz, plus _work)')
    ap.add_argument('--workers', type=int, default=4, help='data-loading processes')
    a = ap.parse_args()
    script = os.path.join(os.path.abspath(a.radar), 'RADAR_inference', 'inference_merlin_testset.py')
    if 'TEXT_ITEMS' not in open(script).read():
        raise SystemExit(f'{script} is not patched: run  git apply {HERE}/merlin_test.patch  in the damo-radar folder')
    for f in ('checkpoint_radar_pretrain.pth', 'bert-base-chinese/pytorch_model.bin'):
        if not os.path.exists(os.path.join(a.radar, 'ckpt', f)):
            raise SystemExit(f'missing {a.radar}/ckpt/{f} (see baselines/README.md)')
    cases = open(a.cases).read().split()
    work = os.path.abspath(a.work or a.out.replace('.csv.gz', '') + '_work')
    os.makedirs(work, exist_ok=True)
    chunks = []
    for i in range(0, len(cases), CHUNK):
        name = f'chunk{i // CHUNK:03d}'
        with open(f'{work}/{name}.txt', 'w') as f:
            f.write('\n'.join(cases[i:i + CHUNK]) + '\n')
        chunks.append(name)

    env = dict(os.environ, TEXT_ITEMS=f'{HERE}/items.json', NUM_WORKERS=str(a.workers), PYTHONUNBUFFERED='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    for k, name in enumerate(chunks, 1):
        csv = f'{work}/RADAR_infer_results_{name}.csv'
        if os.path.exists(csv):
            continue
        print(f'chunk {k} / {len(chunks)}', flush=True)
        env['TEST_LIST'] = f'{work}/{name}.txt'
        rc = subprocess.call([sys.executable, 'inference_merlin_testset.py', '--img_dir', os.path.abspath(a.cts),
                              '--save_dir', work, '--save_tag', name], cwd=os.path.dirname(script), env=env)
        if rc != 0:
            raise SystemExit(f'RADAR failed on {name} (exit code {rc})')

    done = [f'{work}/RADAR_infer_results_{n}.csv' for n in chunks]
    x = pd.concat([pd.read_csv(f, encoding='utf-8-sig') for f in done], ignore_index=True)
    x['case'] = x.file_name.str.replace('.nii.gz', '', regex=False)
    assert sorted(x.case) == sorted(cases), 'RADAR skipped some CTs'
    column = {c.rsplit('_(', 1)[0]: c for c in x.columns if c.endswith(')')}
    rows = [pd.DataFrame({'case': x.case, 'organ': organ, 'code': code,
                          'score': pd.to_numeric(x[column[item]], errors='coerce').fillna(0.0)})
            for organ, code, item in pd.read_csv(f'{HERE}/class_to_item.csv')[['organ', 'code', 'item']].values]
    s = pd.concat(rows, ignore_index=True).sort_values(['case', 'organ', 'code'])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    s.to_csv(a.out, index=False, float_format='%.6f')
    print(f'{a.out}: {s.case.nunique()} CTs x {len(rows)} disease codes (the codes of 110 diseases in 9 organs)')


if __name__ == '__main__':
    main()
