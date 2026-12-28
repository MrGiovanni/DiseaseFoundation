"""Merlin zero-shot scores on the Merlin test CTs.

    python baselines/merlin/run.py --cts CTS --checkpoint WEIGHTS/merlin/i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt \
        --out my_scores/merlin.csv.gz [--cases baselines/subset20.txt]

CTS: the output of baselines/prepare_cts.py. --checkpoint: the CLIP checkpoint of stanfordmimi/Merlin.
Per finding: p = softmax(s * [cos(image, negative), cos(image, positive)])[1], with the prompts of prompts.csv
("{Organ}: {finding}" vs "{Organ}: unremarkable") and s = exp(logit_scale) of the checkpoint (14.49).
Image and text: the merlin-vlm package, unchanged (its ImageTransforms: RAS, 1.5 x 1.5 x 3 mm, [-1000, 1000] HU ->
[0, 1], pad / centre crop to 224 x 224 x 160; its Clinical-Longformer text encoder). fp32.
"""
import argparse
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import read_cases, write_scores                                    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cts', required=True, help='folder of <merlin_id>.nii.gz from baselines/prepare_cts.py')
    ap.add_argument('--checkpoint', required=True, help='i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt')
    ap.add_argument('--cases', default=os.path.join(os.path.dirname(HERE), '..', 'data', 'official_test_cases.txt'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    from merlin.data.monai_transforms import ImageTransforms
    from merlin.models.build import MerlinArchitecture
    torch.backends.cuda.matmul.allow_tf32 = False        # true fp32 on every GPU, as in our run
    torch.backends.cudnn.allow_tf32 = False
    cases = read_cases(a.cases)
    prompts = pd.read_csv(f'{HERE}/prompts.csv', keep_default_na=False)
    texts = sorted(set(prompts.positive) | set(prompts.negative))    # every prompt, in this order (batches matter)
    model = MerlinArchitecture(ImageEmbedding=False, PhenotypeCls=False, FiveYearPred=False)   # = merlin.Merlin()
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu'))
    model = model.eval().to(a.device)
    with torch.inference_mode():
        T = torch.cat([F.normalize(model.encode_text(texts[i:i + 32]).float(), dim=-1).cpu() for i in range(0, len(texts), 32)])
        scale = float(torch.tensor(float(model.logit_scale.detach().cpu())).exp())
        E = []
        for i, case in enumerate(cases, 1):
            image = ImageTransforms({'image': os.path.join(a.cts, case + '.nii.gz')})['image'].unsqueeze(0).to(a.device)
            contrastive, _ = model.encode_image(image)
            E.append(F.normalize(contrastive.reshape(1, -1).float(), dim=-1).cpu()[0].as_subclass(torch.Tensor))
            print(f'{i}/{len(cases)} {case}', flush=True)
    E = F.normalize(torch.stack(E).float(), dim=-1)                  # scores on the CPU, as in our run
    row = {t: i for i, t in enumerate(texts)}
    rows = []
    for p in prompts.itertuples():
        pos, neg = (F.normalize(F.normalize(T[[row[t]]].float(), dim=-1).mean(0), dim=-1) for t in (p.positive, p.negative))
        prob = torch.softmax(scale * torch.stack([E @ neg, E @ pos], 1), 1)[:, 1]
        rows += [(c, p.label, float(f'{s:.6g}')) for c, s in zip(cases, prob.tolist())]
    write_scores(pd.DataFrame(rows, columns=['case', 'label', 'score']), a.out)


if __name__ == '__main__':
    main()
