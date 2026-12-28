"""SPECTRE zero-shot scores on the Merlin test CTs.

    python baselines/spectre/run.py --cts CTS --spectre WEIGHTS/spectre --qwen WEIGHTS/qwen3-embedding-0.6b \
        --out my_scores/spectre.csv.gz [--cases baselines/subset20.txt]

CTS: the output of baselines/prepare_cts.py. --spectre: the cclaess/SPECTRE files; --qwen: Qwen/Qwen3-Embedding-0.6B.
Per finding: p = softmax(10 * [cos(image, negative), cos(image, positive)])[1], with the prompts of prompts.csv
("{Organ}: {finding}" vs "{Organ}: unremarkable"). 10 is SPECTRE's initial SigLIP temperature (the trained one is not
released); it does not change the AUC.
Image: SPECTRE's SigLIP stage without its random parts: [-1000, 1000] HU -> [0, 1], RAS, 0.75 x 0.75 x 1.5 mm,
centre pad/crop to 384 x 384 x 256, 3 x 3 x 4 patches of 128 x 128 x 64 -> ViT-L backbone -> feature combiner ->
SigLIP image head. Text: Qwen3-Embedding-0.6B + SPECTRE's LoRA -> last-token pooling -> SigLIP text head. fp32.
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

PATCH = (128, 128, 64)
IMAGE_SIZE = (384, 384, 256)
SCALE = 10.0
QWEN_CONFIG = {   # SPECTRE experiments/pretraining/pretrain_siglip.py
    "_attn_implementation_autoset": True, "architectures": ["Qwen3ForCausalLM"], "attention_bias": False,
    "attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151643, "head_dim": 128, "hidden_act": "silu",
    "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072, "max_position_embeddings": 32768,
    "max_window_layers": 28, "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28,
    "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000,
    "sliding_window": None, "tie_word_embeddings": True, "torch_dtype": "float32", "use_cache": True,
    "use_sliding_window": False, "vocab_size": 151669}


def load(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    for k in ('model', 'state_dict', 'module'):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            return sd[k]
    return sd


def head(path, input_dim):
    from spectre.ssl.heads import SigLIPProjectionHead
    h = SigLIPProjectionHead(input_dim=input_dim, output_dim=512, freeze_last_layer=1)
    missing, unexpected = h.load_state_dict(load(path), strict=False)
    assert not missing and not unexpected, (path, missing, unexpected)
    return h.eval()


def image_tower(w):
    from spectre import MODEL_CONFIGS, SpectreImageFeatureExtractor
    cfg = dict(MODEL_CONFIGS['spectre-large-pretrained'],
               backbone_checkpoint_path_or_url=f'{w}/spectre_backbone_vit_large_patch16_128.pt',
               feature_combiner_checkpoint_path_or_url=f'{w}/spectre_combiner_feature_vit_large.pt')
    model = SpectreImageFeatureExtractor.from_config(cfg).eval()
    return model, head(f'{w}/SigLIP_projection_head_image.pt', model.feature_combiner.embed_dim * 2)


def image_transform():
    from monai import transforms as T
    return T.Compose([
        T.LoadImaged(keys=('image',)),
        T.EnsureChannelFirstd(keys=('image',), channel_dim='no_channel'),
        T.ScaleIntensityRanged(keys=('image',), a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True),
        T.Orientationd(keys=('image',), axcodes='RAS'),
        T.Spacingd(keys=('image',), pixdim=(0.75, 0.75, 1.5), mode=('bilinear',)),
        T.ResizeWithPadOrCropd(keys=('image',), spatial_size=IMAGE_SIZE)])


def encode_image(model, img_head, x):
    """x: (1, H, W, D) in [0, 1] -> 512-d."""
    x = x[None]
    B, C, H, W, D = x.shape
    pH, pW, pD = PATCH
    grid = (H // pH, W // pW, D // pD)
    x = x.view(B, C, H // pH, pH, W // pW, pW, D // pD, pD).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, -1, C, pH, pW, pD)
    feats = model(x, grid_size=grid)
    pooled = torch.cat([feats[:, 0, :], feats[:, 1:, :].mean(dim=1)], dim=1)
    return F.normalize(img_head(pooled).float(), dim=-1)


def encode_texts(texts, w, qwen, device, batch=16):
    from safetensors import safe_open
    from spectre.utils.lora import add_lora_adapters
    from spectre.utils.modeling import last_token_pool
    from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3Model
    tok = Qwen2TokenizerFast.from_pretrained(qwen)
    model = Qwen3Model(Qwen3Config.from_dict(QWEN_CONFIG))
    with safe_open(f'{qwen}/model.safetensors', framework='pt', device='cpu') as f:
        model.load_state_dict({k: f.get_tensor(k) for k in f.keys() if 'lm_head' not in k and 'model.embed_tokens' not in k})
    add_lora_adapters(model, r=16, lora_alpha=64, lora_dropout=0.05, target_keywords=('q_proj', 'k_proj', 'v_proj', 'o_proj'))
    lora = {k.removeprefix('backbone_text.'): v for k, v in load(f'{w}/spectre_qwen3_embedding_0.6B_lora.pt').items()}
    _, unexpected = model.load_state_dict(lora, strict=False)
    assert not unexpected and sum('lora_' in k for k in lora) == sum('lora_' in k for k in model.state_dict())
    model = model.eval().to(device)
    txt_head = head(f'{w}/SigLIP_projection_head_text.pt', model.config.hidden_size).to(device)
    out = []
    for i in range(0, len(texts), batch):
        enc = tok.batch_encode_plus(texts[i:i + batch], add_special_tokens=True, padding=True, truncation=True,
                                    max_length=1024, return_tensors='pt').to(device)
        h = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).last_hidden_state
        out.append(F.normalize(txt_head(last_token_pool(h, enc['attention_mask'])).float(), dim=-1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cts', required=True, help='folder of <merlin_id>.nii.gz from baselines/prepare_cts.py')
    ap.add_argument('--spectre', required=True, help='folder with the cclaess/SPECTRE files')
    ap.add_argument('--qwen', required=True, help='folder with Qwen/Qwen3-Embedding-0.6B')
    ap.add_argument('--cases', default=os.path.join(os.path.dirname(HERE), '..', 'data', 'official_test_cases.txt'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False        # true fp32 on every GPU, as in our run
    torch.backends.cudnn.allow_tf32 = False
    cases = read_cases(a.cases)
    prompts = pd.read_csv(f'{HERE}/prompts.csv', keep_default_na=False)
    texts = sorted(set(prompts.positive) | set(prompts.negative))    # every prompt, in this order (batches matter)
    with torch.inference_mode():
        T = encode_texts(texts, a.spectre, a.qwen, a.device)
        model, img_head = image_tower(a.spectre)
        model, img_head = model.to(a.device), img_head.to(a.device)
        tf = image_transform()
        E = []
        for i, case in enumerate(cases, 1):
            x = tf({'image': os.path.join(a.cts, case + '.nii.gz')})['image'].as_tensor().float().to(a.device)
            E.append(encode_image(model, img_head, x)[0].cpu())
            print(f'{i}/{len(cases)} {case}', flush=True)
    E = F.normalize(torch.stack(E).float(), dim=-1)                  # scores on the CPU, as in our run
    row = {t: i for i, t in enumerate(texts)}
    rows = []
    for p in prompts.itertuples():
        pos, neg = (F.normalize(F.normalize(T[[row[t]]].float(), dim=-1).mean(0), dim=-1) for t in (p.positive, p.negative))
        prob = torch.softmax(SCALE * torch.stack([E @ neg, E @ pos], 1), 1)[:, 1]
        rows += [(c, p.label, float(f'{s:.6g}')) for c, s in zip(cases, prob.tolist())]
    write_scores(pd.DataFrame(rows, columns=['case', 'label', 'score']), a.out)


if __name__ == '__main__':
    main()
