"""FlexiCT-3D-VLM zero-shot scores of the 113 findings, with the authors' Merlin evaluation code.

    python baselines/flexict/run.py --code FlexiCT --weights FlexiCT-3D-VLM/model.safetensors \
        --text_model Qwen3-Embedding-0.6B --cts CTS --out my_scores/flexict.csv.gz [--cases baselines/subset20.txt]

--code: the FlexiCT repository (github.com/ricklisz/FlexiCT); its downstream/vlm/merlin_eval.py and dataset.py are used
unchanged: SimpleITK reading, resampling to 2.1 x 2.1 x 3 mm, [-1000, 1000] HU, z-score, 160^3 centre crop, fp16
autocast, and zero_shot_merlin() with the generic prompt templates of build_prompt(finding) (33 positive, 15 negative).
Our changes: one process instead of DDP; the CT is turned to L,A,S (the storage orientation of the Merlin release) after
reading; score = s_pos - s_neg (the authors' Score_Logit_Diff, 6 decimals).
"""
import argparse
import os
import sys
import types

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import FINDINGS, read_cases, write_scores                      # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--code', required=True, help='FlexiCT repository folder')
ap.add_argument('--weights', required=True, help='model.safetensors of ricklisz123/FlexiCT-3D-VLM')
ap.add_argument('--text_model', required=True, help='Qwen/Qwen3-Embedding-0.6B folder (tokenizer and config)')
ap.add_argument('--cts', required=True, help='folder of <merlin_id>.nii.gz from baselines/prepare_cts.py')
ap.add_argument('--cases', default=os.path.join(os.path.dirname(HERE), '..', 'data', 'official_test_cases.txt'))
ap.add_argument('--out', required=True, help='score file (.csv.gz)')
ap.add_argument('--work', help='folder for intermediate files (default: next to --out)')
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
work = a.work or os.path.splitext(os.path.splitext(a.out)[0])[0] + '_work'
os.makedirs(work, exist_ok=True)

sys.path.insert(0, os.path.abspath(a.code))
import monai                                                                # noqa: E402
import SimpleITK as sitk                                                    # noqa: E402
import torch                                                                # noqa: E402
from monai import transforms                                                # noqa: E402
from safetensors.torch import load_file                                     # noqa: E402
import downstream.vlm.dataset as DS                                         # noqa: E402
import downstream.vlm.merlin_eval as ME                                     # noqa: E402

# the dataset reads every CT with SimpleITK; turn it to L,A,S right after reading
las = types.ModuleType('sitk_las')
las.__getattr__ = lambda k: getattr(sitk, k)
las.ReadImage = lambda p, *x, **k: sitk.DICOMOrient(sitk.ReadImage(p, *x, **k), 'LAS')
DS.sitk = las

cases = read_cases(a.cases)
paths = [os.path.abspath(os.path.join(a.cts, c + '.nii.gz')) for c in cases]
missing = [p for p in paths if not os.path.exists(p)]
if missing:
    raise SystemExit(f'{len(missing)} CT(s) missing, e.g. {missing[:3]}')
manifest = f'{work}/manifest.csv'                                           # the report text is not used for scoring
pd.DataFrame({'file_path': paths, 'short_captions': '', 'final_report': '**4. Findings:** '}).to_csv(manifest, index=False)

# the model, as main_worker() of merlin_eval.py, with the released safetensors weights
torch.manual_seed(42)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
vision = ME.flexi_ct_backbone_base(**ME._BACKBONE_KWARGS)
text = ME.build_hf_text_model(model_name_or_path=a.text_model, embed_dim=1024, pooling_type='last_token',
                              use_flash_attention=False, torch_dtype='float32', freeze_backbone=False,
                              use_projection=True, max_length=768, padding_side='left')
text.init_weights(sharded=False)
tokenizer = text.get_tokenizer()
model = ME.Flexi_CT_VLM_Module(vision_model=vision, text_model=text, embed_dim=1024)
print(model.load_state_dict(load_file(a.weights), strict=True), flush=True)
model.to('cuda').eval()

# the data, as main() of merlin_eval.py
dataset = DS.CT3D_CLIP(csv_paths=[manifest], resolution=(160, 160, 160), spacing=(2.1, 2.1, 3.0), norm='ct',
                       transforms=transforms.Compose([monai.transforms.CenterSpatialCropd(keys=['image'], roi_size=(160, 160, 160))]))
args = argparse.Namespace(work_dir=work, batch_size=a.batch, num_workers=a.workers)
loader = ME.get_val2_dataloader(dataset, 1, 0, args)

labels = sorted(pd.read_csv(FINDINGS, keep_default_na=False).label)
prompts = {}
for label in labels:
    p = ME.build_prompt(label)
    prompts[label] = ME.DiseasePrompts(disease_name=label, region='', positive_prompts=p['positive'], negative_prompts=p['negative'])
ME.zero_shot_merlin(args, model, tokenizer, loader, disease_prompts_dict=prompts, labels_csv_path=None)

s = pd.read_csv(f'{work}/zeroshot_merlin_case_scores.csv', keep_default_na=False, float_precision='round_trip')
case_of = dict(zip(paths, cases))
write_scores(pd.DataFrame({'case': s.File_Path.map(case_of), 'label': s.Disease, 'score': s.Score_Logit_Diff}), a.out)
