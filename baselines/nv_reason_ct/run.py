"""NV-Reason-CT on the Merlin test CTs: one Yes/No score per CT and finding.

    python baselines/nv_reason_ct/run.py --cts CTS --out my_scores/nv_reason_ct.csv.gz [--cases baselines/subset20.txt]

CTS: the folder written by baselines/prepare_cts.py. The model (nvidia/NV-Reason-CT at a fixed revision) is downloaded
from Hugging Face on first use. Our evaluation follows the paper (arXiv 2609.27511): thinking disabled, the uniform
binary prompt below, the abdomen crop (chest crop for hiatal hernia), and score = logit(Yes) - logit(No) at the first
generated position. bf16, as the authors' inference.py.

The CT tokens are encoded once per CT and crop; the questions of up to 24 findings then go through the model in one batch
that continues the cached CT state. bf16 results depend on how the findings are batched, so we keep the batches of our
evaluation: labels_pass1.txt then labels_pass2.txt for every CT, except the CTs of one_pass_cases.txt, scored in one
pass over labels_one_pass.txt. Each CT is saved in OUT_per_ct/ as it finishes; a rerun skips finished CTs.
Several GPUs: start one process per GPU with --shard 0/2, --shard 1/2, ...; then rerun once without --shard to merge.
"""
import argparse
import copy
import inspect
import os
import sys
import textwrap
import warnings

import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import read_cases, write_scores                                       # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning, message='AnatomySpatialCropd')
MODEL, REVISION = 'nvidia/NV-Reason-CT', '386b93e034983f6c1fc841a43833a1b6a0cd9c13'
PROMPT = '{finding}: present or absent in this CT? Answer Yes (for present) or No (for absent).'
YES, NO = 9175, 2665                                                             # token ids of "Yes" and "No"
CHEST = {'Stomach hiatal hernia'}                                                # the paper's chest-crop findings among ours
BATCH = 24


def lines(name):
    return open(os.path.join(HERE, name)).read().splitlines()


def patch_gated_delta_net():
    """Let transformers' Qwen3.5 GatedDeltaNet continue a cached state with several new tokens at once (stock code does
    this only one token per step). The cached branch is the exact per-token recurrence; this only makes it faster."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    assert not qm.is_fast_path_available, 'install without flash-linear-attention / causal-conv1d'
    src = textwrap.dedent(inspect.getsource(qm.Qwen3_5GatedDeltaNet.forward))
    old = 'cache_params is not None and cache_params.has_previous_state(self.layer_idx) and seq_len == 1'
    assert src.count(old) == 1
    ns = {}
    exec(compile(src.replace(old, old.replace(' and seq_len == 1', '')), qm.__file__, 'exec'), qm.__dict__, ns)
    qm.Qwen3_5GatedDeltaNet.forward = ns['forward']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cts', required=True, help='folder of <merlin_id>.nii.gz from baselines/prepare_cts.py')
    ap.add_argument('--out', required=True, help='score file to write (.csv.gz)')
    ap.add_argument('--cases', default=os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data/official_test_cases.txt'))
    ap.add_argument('--model', default=MODEL, help='Hugging Face id or local folder of NV-Reason-CT')
    ap.add_argument('--shard', default='0/1', help='I/N: this process scores every N-th CT, starting at the I-th')
    ap.add_argument('--workers', type=int, default=4, help='CPU processes that prepare the next CTs')
    a = ap.parse_args()
    cases = read_cases(a.cases)
    per_ct = a.out.replace('.csv.gz', '').replace('.csv', '') + '_per_ct'
    os.makedirs(per_ct, exist_ok=True)
    i, n = map(int, a.shard.split('/'))
    todo = [c for c in cases[i::n] if not os.path.exists(f'{per_ct}/{c}.csv')]
    one_pass = set(lines('one_pass_cases.txt'))
    print(f'{len(todo)} CTs to score', flush=True)

    if todo:
        patch_gated_delta_net()
        rev = REVISION if a.model == MODEL else None
        model = AutoModelForImageTextToText.from_pretrained(a.model, revision=rev, trust_remote_code=True, dtype=torch.bfloat16,
                                                            attn_implementation='sdpa').eval().to('cuda')
        processor = AutoProcessor.from_pretrained(a.model, revision=rev, trust_remote_code=True)
        tok = processor.tokenizer
        vision_end = tok.convert_tokens_to_ids('<|vision_end|>')

        def chat(label):
            msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT.format(finding=label)}]}]
            return processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        def question(label):   # the tokens after <|vision_end|>
            return tok.encode(chat(label).split('<|vision_end|>', 1)[1], add_special_tokens=False)

        class CTs(torch.utils.data.Dataset):   # the authors' processor call: one crop per region
            def __len__(self):
                return len(todo)

            def __getitem__(self, k):
                path = os.path.join(a.cts, todo[k] + '.nii.gz')
                return todo[k], {r: dict(processor(text=chat('x'), images3d=[path], anatomy_region=r, return_tensors='pt'))
                                 for r in ('abdomen', 'chest')}

        @torch.inference_mode()
        def score(inputs, labels):
            """logit(Yes) - logit(No) per label: the CT prefix once, then the questions in batches of 24."""
            k = inputs['input_ids'][0].tolist().index(vision_end)
            x = {key: v[:, :k + 1].to('cuda') if key in ('input_ids', 'attention_mask', 'mm_token_type_ids') else v.to('cuda')
                 for key, v in inputs.items()}
            cache = model(**x, use_cache=True, logits_to_keep=1).past_key_values
            out = {}
            for b in range(0, len(labels), BATCH):
                batch = labels[b:b + BATCH]
                q = [question(label) for label in batch]
                ids = torch.full((len(batch), max(map(len, q))), tok.pad_token_id, dtype=torch.long)
                for j, t in enumerate(q):
                    ids[j, :len(t)] = torch.tensor(t)                            # right padding
                c = copy.deepcopy(cache)
                c.reorder_cache(torch.zeros(len(batch), dtype=torch.long, device='cuda'))
                logits = model(input_ids=ids.cuda(), past_key_values=c, use_cache=True).logits.float()
                for j, label in enumerate(batch):
                    y, nn = logits[j, len(q[j]) - 1, YES].item(), logits[j, len(q[j]) - 1, NO].item()
                    out[label] = y - nn
            return out

        loader = torch.utils.data.DataLoader(CTs(), batch_size=None, num_workers=a.workers)
        for done, (case, crops) in enumerate(loader, 1):
            passes = [lines('labels_one_pass.txt')] if case in one_pass else [lines('labels_pass1.txt'), lines('labels_pass2.txt')]
            rows = []
            for labels in passes:
                for region in ('abdomen', 'chest'):
                    labs = [label for label in labels if (region == 'chest') == (label in CHEST)]
                    if labs:
                        rows += [(case, label, s) for label, s in score(crops[region], labs).items()]
            pd.DataFrame(rows, columns=['case', 'label', 'score']).to_csv(f'{per_ct}/{case}.csv.part', index=False)
            os.replace(f'{per_ct}/{case}.csv.part', f'{per_ct}/{case}.csv')
            print(f'{done}/{len(todo)} {case}', flush=True)

    left = [c for c in cases if not os.path.exists(f'{per_ct}/{c}.csv')]
    if left:
        print(f'{len(left)} CTs not scored yet (other shards?); rerun to merge when all are done')
        return
    scores = pd.concat([pd.read_csv(f'{per_ct}/{c}.csv', dtype={'case': str}, keep_default_na=False) for c in cases])
    write_scores(scores, a.out)


if __name__ == '__main__':
    main()
