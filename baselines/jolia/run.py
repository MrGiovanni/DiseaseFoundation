"""Jolia zero-shot scores of the 113 findings, with the released Jolia code (preprocessing, image, organ and text heads).

    python baselines/jolia/run.py --jolia Jolia --text_model Qwen3-Embedding-8B --cts CTS --out my_scores/jolia.csv.gz \
        [--cases baselines/subset20.txt]

--jolia: the raidium/Jolia model folder (code + weights). --text_model: the Qwen/Qwen3-Embedding-8B folder (bf16).
Prompts: the 8 positive / negative templates of the Jolia paper (Table 15), filled with the finding text, for the 218
findings of prompt_findings.csv (our full finding list; only the 113 of ../findings.csv are scored). The text heads run on
all of them at once, as in our evaluation: a different number of rows changes the float32 results in the last bits.
Per CT and finding, with mean cosines over the 8 templates:
  score = (cls_pos + org_pos) - (cls_neg + org_neg)
cls = the global [CLS] image head, org = the head of the finding's organ (finding-anchored [z_CLS; c_organ]).
The CT array is read in L,A,S orientation (the storage orientation of the Merlin release) and given to JoliaPreprocessor()
with the header voxel sizes.
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import read_cases, write_scores                                # noqa: E402

TEMPLATES = [('{}', 'no {}'), ('there is evidence of {}', 'there is no evidence of {}'), ('{} present', '{} not present'),
             ('findings consistent with {}', 'no findings consistent with {}'), ('The CT scan shows {}', 'The CT scan does not show {}'),
             ('a CT showing {}', 'a CT without {}'), ('Impression:\n{}', 'Impression:\nno {}'),
             ('this is an image of a {}', 'this is an image with no {}')]
ORGAN_SLOT = {'adrenal gland': 'adrenal_glands', 'bladder': 'bladder', 'gallbladder': 'gallbladder', 'kidney': 'kidneys',
              'liver': 'liver', 'pancreas': 'pancreas', 'prostate': 'prostate', 'spleen': 'spleen', 'stomach': 'stomach',
              'esophagus': 'esophagus', 'colon': 'colon', 'duodenum': 'duodenum'}
SLOTS = sorted(set(ORGAN_SLOT.values()))                                     # organ queries computed for every CT

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--jolia', required=True, help='raidium/Jolia folder')
ap.add_argument('--text_model', required=True, help='Qwen/Qwen3-Embedding-8B folder')
ap.add_argument('--cts', required=True, help='folder of <merlin_id>.nii.gz from baselines/prepare_cts.py')
ap.add_argument('--cases', default=os.path.join(HERE, '..', '..', 'data', 'official_test_cases.txt'))
ap.add_argument('--out', required=True, help='score file (.csv.gz)')
ap.add_argument('--work', help='folder for intermediate files (default: next to --out)')
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
work = a.work or os.path.splitext(os.path.splitext(a.out)[0])[0] + '_work'
os.makedirs(f'{work}/per_ct', exist_ok=True)
sys.path.insert(0, os.path.abspath(a.jolia))
from transformers import AutoModel                                          # noqa: E402

F = pd.read_csv(os.path.join(HERE, 'prompt_findings.csv'), keep_default_na=False)
LAB = list(zip(F.label, F.organ))
PROMPTS = [t.format(label) for label, _ in LAB for pair in TEMPLATES for t in pair]   # per finding: 8 x (pos, neg)

# ---- text features: one batch of 16 prompts per finding, bf16, computed once
tf_file = f'{work}/text_features.npz'
if not os.path.exists(tf_file):
    from text_encoder_jolia import JoliaTextEncoder
    context = AutoModel.from_pretrained(a.jolia, trust_remote_code=True).config.text_context_length
    te = JoliaTextEncoder.from_pretrained(a.text_model, dtype=torch.bfloat16, context_length=context).eval().to('cuda')
    with torch.no_grad():
        feats = torch.cat([te(PROMPTS[i:i + 16]).cpu() for i in range(0, len(PROMPTS), 16)]).numpy().astype(np.float32)
    np.savez_compressed(tf_file, prompts=np.array(PROMPTS), feats=feats)
    del te
    torch.cuda.empty_cache()
z = np.load(tf_file)
assert list(z['prompts']) == PROMPTS, f'{tf_file} was made for other prompts; delete it'

# ---- image: one CT at a time
from preprocessing_jolia import JoliaPreprocessor                           # noqa: E402
model = AutoModel.from_pretrained(a.jolia, trust_remote_code=True).eval().to('cuda')
with torch.no_grad():
    tf = torch.from_numpy(z['feats']).cuda()
    T_glob = model.encode_text(tf).view(len(LAB), len(TEMPLATES), 2, -1)       # L2-normalised
    T_org = model.encode_organ_text(tf).view(len(LAB), len(TEMPLATES), 2, -1)
LAS = nib.orientations.axcodes2ornt(('L', 'A', 'S'))
cases = read_cases(a.cases)
todo = [c for c in cases if not os.path.exists(f'{work}/per_ct/{c}.csv')]


class CTs(torch.utils.data.Dataset):
    pre = JoliaPreprocessor()

    def __len__(self):
        return len(todo)

    def __getitem__(self, i):
        im = nib.load(os.path.join(a.cts, todo[i] + '.nii.gz'))
        im = im.as_reoriented(nib.orientations.ornt_transform(nib.orientations.io_orientation(im.affine), LAS))
        vol = np.asarray(im.dataobj, dtype=np.float32)
        return todo[i], self.pre(vol, resolution=tuple(float(s) for s in im.header.get_zooms()[:3]))


loader = torch.utils.data.DataLoader(CTs(), batch_size=None, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
slot = [ORGAN_SLOT[o] for _, o in LAB]
for n, (case, x) in enumerate(loader, 1):
    with torch.no_grad():
        xi = x.unsqueeze(0).cuda()
        img = model.encode_image(xi)[0]
        org = model.encode_organs(xi, organs=SLOTS, normalize=True)
        cg = torch.einsum('d,ltpd->ltp', img, T_glob).mean(1)                 # (findings, pos/neg)
        co = torch.einsum('ld,ltpd->ltp', torch.stack([org[o][0] for o in slot]), T_org).mean(1)
    cg, co = cg.double().cpu().numpy(), co.double().cpu().numpy()
    d = pd.DataFrame(dict(label=[l for l, _ in LAB], score=(cg[:, 0] + co[:, 0]) - (cg[:, 1] + co[:, 1])))
    d.to_csv(f'{work}/per_ct/{case}.csv.tmp', index=False, float_format='%.17g')
    os.replace(f'{work}/per_ct/{case}.csv.tmp', f'{work}/per_ct/{case}.csv')
    print(f'{n}/{len(todo)} {case}', flush=True)

scores = pd.concat([pd.read_csv(f'{work}/per_ct/{c}.csv', keep_default_na=False).assign(case=c) for c in cases])
write_scores(scores, a.out)
