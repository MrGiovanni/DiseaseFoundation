"""RadFinder (lmb-freiburg/radfinder-2610-full), zero-shot, on the Merlin test CTs -> a score file.

    python baselines/radfinder/run.py --radfinder RADFINDER_REPO --weights RADFINDER_2610_FULL --tokenizer QWEN3_EMB_0.6B \
        --cts CTS --out scores_radfinder.csv.gz [--cases baselines/subset20.txt] [--workers 8]

RADFINDER_REPO: the GitHub repository (installed with pip install -e); RADFINDER_2610_FULL and QWEN3_EMB_0.6B: the
Hugging Face downloads (README); CTS: baselines/prepare_cts.py output.
The authors' binary zero-shot procedure (radfinder.cli.eval_binary_zs, prompt mode mean7): the image embedding of
forward_image_only, each finding's 7 template pairs ("{a}." / "No {a}.", ...) averaged, and
score = softmax(cos_pos, cos_neg)[pos]. The authors' loader and preprocessing are used unchanged (clip [-1000, 1000] HU,
RAS, 0.75 x 0.75 x 3 mm, sliding windows); bf16 autocast as in their scripts. All 218 findings of labels.txt are
encoded in one batch, as in our run (the batch changes the bf16 text embeddings slightly); findings.csv selects the
113 scored ones.
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from torch import nn
from transformers import Qwen2TokenizerFast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import read_cases, write_scores                                   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--radfinder', required=True, help='the RadFinder GitHub repository')
    ap.add_argument('--weights', required=True, help='lmb-freiburg/radfinder-2610-full download')
    ap.add_argument('--tokenizer', required=True, help='Qwen/Qwen3-Embedding-0.6B download')
    ap.add_argument('--cts', required=True, help='prepared CTs: CTS/<merlin_id>.nii.gz')
    ap.add_argument('--cases', default=os.path.join(os.path.dirname(HERE), '..', 'data', 'official_test_cases.txt'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cases = read_cases(a.cases)

    # RadFinder's Merlin layout: $MEDV_DATA_DIR/public/Merlin/merlin_data/<id>.nii.gz + its case list
    tmp = tempfile.mkdtemp(prefix='radfinder_')
    data = Path(tmp, 'public/Merlin/merlin_data')
    data.mkdir(parents=True)
    paths = []
    for c in cases:
        (data / f'{c}.nii.gz').symlink_to(os.path.abspath(os.path.join(a.cts, f'{c}.nii.gz')))
        paths.append((data / f'{c}.nii.gz').as_posix())
    Path(tmp, 'public/Merlin/image_paths_test.txt').write_text('\n'.join(paths))
    os.environ['MEDV_DATA_DIR'] = tmp
    os.environ.setdefault('MEDV_OUTPUT_DIR', tmp)

    import radfinder.tasks.binary_zs_ctrate_task as bz
    from radfinder.data.dataloader_args import CTRATE_FILTER_MODE_DEFAULT, LANGUAGE_DEFAULT
    from radfinder.data.dataloader_retrieval import get_retrieval_dataloader
    from radfinder.models.load_model import FeatMode, create_siglip, resolve_arch_settings
    from radfinder.transforms.new_compose import ReprCompose
    from radfinder.transforms.shared_utils import LoadTextMode
    from radfinder.utils.config import load_config_without_types, random_seed

    # the authors' model config, pointed at the local downloads
    cfg_file = Path(a.radfinder, 'configs/models/radfinder_2610_full.yaml')
    cfg = Path(tmp, cfg_file.name)
    cfg.write_text(f'huggingface_path: {os.path.abspath(a.weights)}\ntext_tokenizer: {os.path.abspath(a.tokenizer)}\n')
    mc = load_config_without_types(cfg)
    dsa, _ = resolve_arch_settings(mc, None)
    loader, dataset = get_retrieval_dataloader(
        model_config=mc, model_config_name=cfg_file.stem, dataset_name='merlin', split='test', batch_size=1,
        workers=a.workers, prefetch_factor=2, image_feat_mode=FeatMode.FULL, text_feat_mode=FeatMode.FULL, lazy=False,
        compose_class=ReprCompose, dataset_config={'language': LANGUAGE_DEFAULT, 'ctrate_filter_mode': CTRATE_FILTER_MODE_DEFAULT},
        do_snippet_alignment=dsa, add_slices=False, load_text=LoadTextMode.NONE)

    random_seed(42)
    acc = Accelerator(dataloader_config=DataLoaderConfiguration(non_blocking=True), mixed_precision='bf16')
    model = acc.prepare(nn.SyncBatchNorm.convert_sync_batchnorm(create_siglip(mc, FeatMode.FULL, FeatMode.FULL, train_config=None)))
    loader = acc.prepare(loader)
    labels = open(os.path.join(HERE, 'labels.txt')).read().splitlines()
    keys, emb = [], []
    with acc.autocast(), torch.inference_mode():
        model.eval()
        for batch in loader:
            keys += list(batch['scan_key'])
            batch = {k: x.to(acc.device) if isinstance(x, torch.Tensor) else x for k, x in batch.items()}
            emb.append(model.forward_image_only(batch).image_embeddings_secondary.cpu().float().numpy())
            print(f'{len(keys)}/{len(dataset)} {keys[-1]}', flush=True)
        un = acc.unwrap_model(model)
        bz.PATHOLOGIES = labels
        text = bz._encode_text_latents(un, Qwen2TokenizerFast.from_pretrained(mc['text_tokenizer']), acc.device,
                                       un.criterion.normalize, 'mean7')
    im = torch.from_numpy(np.concatenate(emb, 0).astype(np.float32))
    if un.criterion.normalize:
        im = nn.functional.normalize(im, p=2, dim=-1)
    logits = np.einsum('nd,pd->np', im.numpy(), text).reshape(len(im), len(labels), 2)
    p_pos = torch.softmax(torch.from_numpy(logits), dim=-1)[:, :, 0].numpy()
    scores = pd.DataFrame({'case': np.repeat(keys, len(labels)), 'label': np.tile(labels, len(keys)),
                           'score': [float('%.9g' % p) for p in p_pos.ravel()]})      # 9 digits, as in our run
    write_scores(scores, a.out)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
