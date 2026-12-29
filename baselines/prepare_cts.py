"""Prepare the Merlin test CTs for the baselines: the input every baseline read in our evaluation.

    python baselines/prepare_cts.py --ct_dir MERLIN/merlin_data --out CTS [--cases baselines/subset20.txt] [--workers 8]

Each CT (MERLIN/merlin_data/<merlin_id>.nii.gz, the Stanford AIMI download) is reoriented to L,A,I, clipped to
[-1000, 1000] HU and saved as 16-bit integers with a scale factor: CTS/<merlin_id>.nii.gz. Every baseline clips to
[-1000, 1000] HU itself; this step only makes the input voxels identical to ours, so the scores match exactly.
Finished CTs are skipped. Needs nibabel and numpy.
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prepare(src, dst):
    ct = nib.load(src)
    hu = np.asanyarray(ct.dataobj)
    turn = nib.orientations.ornt_transform(nib.io_orientation(ct.affine), nib.orientations.axcodes2ornt(('L', 'A', 'I')))
    hu = np.clip(nib.orientations.apply_orientation(hu, turn).astype(np.float64), -1000, 1000)
    affine = ct.affine @ nib.orientations.inv_ornt_aff(turn, ct.shape)
    out = nib.Nifti1Image(hu, affine)
    out.set_data_dtype(np.int16)                         # nibabel stores the clipped HU with a slope and intercept
    out.set_qform(affine, code=1)
    out.set_sform(affine, code=1)
    out.header['xyzt_units'] = 10
    out.header['regular'] = b'r'
    out.header['pixdim'][4:] = 0
    nib.save(out, dst + '.part.nii.gz')
    os.replace(dst + '.part.nii.gz', dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ct_dir', required=True, help='folder with <merlin_id>.nii.gz (the Stanford AIMI merlin_data folder)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default=f'{HERE}/data/official_test_cases.txt', help='Merlin ids, one per line')
    ap.add_argument('--workers', type=int, default=1, help='CTs prepared in parallel (each needs a few GB of RAM)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cases = open(a.cases).read().split()
    missing = [c for c in cases if not os.path.exists(os.path.join(a.ct_dir, c + '.nii.gz'))]
    if missing:
        raise SystemExit(f'{len(missing)} CT(s) missing in {a.ct_dir}, e.g. {missing[:3]}')
    todo = [(os.path.join(a.ct_dir, c + '.nii.gz'), os.path.join(a.out, c + '.nii.gz')) for c in cases]
    todo = [t for t in todo if not os.path.exists(t[1])]      # finished CTs are skipped
    with Pool(max(1, a.workers)) as pool:
        for i, _ in enumerate(pool.imap_unordered(_prepare, todo), 1):
            print(f'{i}/{len(todo)} prepared', flush=True)
    print(f'{len(cases)} CTs ready in {a.out}', flush=True)


def _prepare(paths):
    prepare(*paths)


if __name__ == '__main__':
    main()
