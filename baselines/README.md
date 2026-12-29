# Reproduce the baselines

Scores, code and commands to reproduce the 7 baselines of the bar plot: mean AUC for detecting 113 diseases on the
Merlin test set (4,990 CTs). 

| Model | Code | Weights | Mean AUC (%) |
|---|---|---|:---:|
| [**Disease Foundation**](../README.md#reproduce-the-merlin-official-test-result) | [MrGiovanni/DiseaseFoundation](https://github.com/MrGiovanni/DiseaseFoundation) | [AbdomenAtlas/DiseaseFoundation](https://huggingface.co/AbdomenAtlas/DiseaseFoundation) | **89.9** |
| [RADAR](#radar) | [alibaba-damo-academy/damo-radar](https://github.com/alibaba-damo-academy/damo-radar) `0dbf0ec` | [radar-generalist/RADAR](https://huggingface.co/radar-generalist/RADAR) `3861f2d` | 83.8\* |
| [RadFinder](#radfinder) | [lmb-freiburg/radfinder](https://github.com/lmb-freiburg/radfinder) `9df31f2` | [lmb-freiburg/radfinder-2610-full](https://huggingface.co/lmb-freiburg/radfinder-2610-full) `b09f305` | 73.7 |
| [NV-Reason-CT](#nv-reason-ct) | [NVIDIA-Medtech/NV-Reason-CT](https://github.com/NVIDIA-Medtech/NV-Reason-CT) `d6daa20` | [nvidia/NV-Reason-CT](https://huggingface.co/nvidia/NV-Reason-CT) `386b93e` | 72.5 |
| [FlexiCT](#flexict) | [ricklisz/FlexiCT](https://github.com/ricklisz/FlexiCT) `fd74ac0` | [ricklisz123/FlexiCT-3D-VLM](https://huggingface.co/ricklisz123/FlexiCT-3D-VLM) `bd37ec6` | 72.5 |
| [Merlin](#merlin) | [StanfordMIMI/Merlin](https://github.com/StanfordMIMI/Merlin) (merlin-vlm 0.0.7) | [stanfordmimi/Merlin](https://huggingface.co/stanfordmimi/Merlin) `66dd075` | 67.5 |
| [Jolia](#jolia) | released with the weights | [raidium/Jolia](https://huggingface.co/raidium/Jolia) `44c1c72` | 66.9 |
| [SPECTRE](#spectre) | [cclaess/SPECTRE](https://github.com/cclaess/SPECTRE) `69bea57` | [cclaess/SPECTRE](https://huggingface.co/cclaess/SPECTRE) `b166c0b` | 61.8 |

\* RADAR does not cover prostate diseases: its mean is over the other 9 organs (110 diseases). Over these same 110 diseases, Disease Foundation reaches 90.1.

**We include**: our scores, i.e., the model outputs per CT; a reproduction from scratch for only 20 CT scans (fast, usable as a sanity check); and the reproduction for the entire Merlin test set (several hours or days, depending on your hardware).

## Our scores

`scores/<model>.csv.gz` holds every score behind the Merlin results (bar plot in the main readme): one row per test CT and finding, with columns `case`
(Merlin id), `organ`, `code` (the disease code in `prompts/merlin_test.yaml`) and `score`. Check the files with
`cd baselines/scores && sha256sum -c SHA256SUMS`.

Each section below starts with the check of our scores; it needs no GPU. It prints the mean AUC, the per-organ AUCs, and
MATCH when every per-disease AUC equals `expected_auc.csv`.

## Setup and Data

Put the environments, models and CTs anywhere (here: `~/df_baselines`).

```bash
git clone https://github.com/MrGiovanni/DiseaseFoundation && cd DiseaseFoundation
export WORK=~/df_baselines ENVS=~/df_baselines/envs MODELS=~/df_baselines/models CTS=~/df_baselines/merlin/prepared
export HF_HUB_CACHE=$MODELS/hf_cache CONDA_PKGS_DIRS=$WORK/conda_pkgs PIP_NO_CACHE_DIR=1   # downloads stay in $WORK
mkdir -p $ENVS $MODELS

# a small environment for the CTs, the checks and the downloads
conda create -y -p $ENVS/check python=3.10
$ENVS/check/bin/pip install -r requirements.txt nibabel==5.3.2 huggingface_hub==0.36.2
```

With conda 25 or newer, accept the channel terms once (`conda tos accept`), or add `-c conda-forge --override-channels`
to each `conda create`.

**Test data: Merlin test CTs**

The baselines run on the Merlin test CTs: either a **subset of 20 CTs** (quick exact-match check) or the **full test
set of 4,990 CTs** (to reproduce the AUCs).

1. **Get access.** Open the Merlin dataset page on Stanford AIMI,
   https://stanfordaimi.azurewebsites.net/datasets/60b9c7ff-877b-48ce-96c3-0194c8205c40, sign in and accept the data
   use agreement. The page then gives you a **download URL** (a long link starting with `https://`). Copy it.
2. **Download and prepare the CTs.** Run **one** of these commands. When it asks for the URL, paste the link you
   copied and press Enter (the input is hidden and not saved anywhere):

   ```bash
   # Subset: 20 CTs, 5 GB, a few minutes
   PYTHON=$ENVS/check/bin/python bash baselines/get_cts.sh baselines/subset20.txt $WORK/merlin

   # Full test set: 4,990 CTs, 1.2 TB, about 2-3 h of preparation on 8 CPU cores (WORKERS=8), plus the download
    WORKERS=8 PYTHON=$ENVS/check/bin/python bash baselines/get_cts.sh data/official_test_cases.txt $WORK/merlin
   ```

   The command downloads the original CTs to `$WORK/merlin/merlin_data/` (CTs already there are skipped), then
   prepares them in `$WORK/merlin/prepared/` (= `$CTS`): reoriented and clipped to [-1000, 1000] HU. The models read the prepared CTs.

**Subset or full set in the sections below.** Every model command below uses the subset (`--cases baselines/subset20.txt`).

- **Subset:** the check compares your scores with ours, CT by CT (MATCH / MISMATCH).
- **Full set:** prepare the full set above and remove `--cases baselines/subset20.txt` from the commands below. The check then also computes
  the AUCs and compares them with our results' table.

## SPECTRE

[GitHub](https://github.com/cclaess/SPECTRE) · [Hugging Face](https://huggingface.co/cclaess/SPECTRE). Text encoder:
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

```bash
$ENVS/check/bin/python baselines/check.py spectre                    # our scores

conda create -y -p $ENVS/spectre python=3.12
$ENVS/spectre/bin/pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126
$ENVS/spectre/bin/pip install --no-deps -r baselines/spectre/requirements.txt
$ENVS/check/bin/hf download cclaess/SPECTRE --revision b166c0bd4867cdc1d31eda445f2d538572d3dfff --local-dir $MODELS/spectre
$ENVS/check/bin/hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
  --local-dir $MODELS/Qwen3-Embedding-0.6B

$ENVS/spectre/bin/python baselines/spectre/run.py --spectre $MODELS/spectre --qwen $MODELS/Qwen3-Embedding-0.6B \
  --cts $CTS --cases baselines/subset20.txt --out my_scores/spectre.csv.gz
$ENVS/check/bin/python baselines/check.py spectre --scores my_scores/spectre.csv.gz
```

Needs 27 GB of RAM. Prompts: `spectre/prompts.csv`. Harmless warnings: deprecation and checkpoint-loading messages.

## Jolia

[Hugging Face](https://huggingface.co/raidium/Jolia) (gated: accept the licence on the page first). Text encoder:
[Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B).

```bash
$ENVS/check/bin/python baselines/check.py jolia                      # our scores

conda create -y -p $ENVS/jolia python=3.11
$ENVS/jolia/bin/pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
$ENVS/jolia/bin/pip install -r baselines/jolia/requirements.txt
$ENVS/check/bin/hf auth login                                        # skip if already logged in
$ENVS/check/bin/hf download raidium/Jolia --revision 44c1c72327bd16cd4933e0cb45e71a0cdf260b3b --local-dir $MODELS/Jolia
$ENVS/check/bin/hf download Qwen/Qwen3-Embedding-8B --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af \
  --local-dir $MODELS/Qwen3-Embedding-8B

$ENVS/jolia/bin/python baselines/jolia/run.py --jolia $MODELS/Jolia --text_model $MODELS/Qwen3-Embedding-8B \
  --cts $CTS --cases baselines/subset20.txt --out my_scores/jolia.csv.gz
$ENVS/check/bin/python baselines/check.py jolia --scores my_scores/jolia.csv.gz
```

Prompts: the 8 positive/negative template pairs of the Jolia paper (Table 15), e.g. "there is evidence of {finding}" /
"there is no evidence of {finding}", filled with each finding of `jolia/prompt_findings.csv`. A finding's score is
(positive − negative) similarity, averaged over the 8 pairs, summed over Jolia's global and organ heads. Loading the CTs is
CPU-bound: `--workers N` sets the CPU processes (default 8); use about the number of free cores.

## Merlin

[GitHub](https://github.com/StanfordMIMI/Merlin) · [Hugging Face](https://huggingface.co/stanfordmimi/Merlin).

```bash
$ENVS/check/bin/python baselines/check.py merlin                     # our scores

conda create -y -p $ENVS/merlin python=3.12
$ENVS/merlin/bin/pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126
$ENVS/merlin/bin/pip install --no-deps -r baselines/merlin/requirements.txt
$ENVS/check/bin/hf download stanfordmimi/Merlin i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt \
  --revision 66dd07585de79e4d8d70d67806da88f3ccaa5a0c --local-dir $MODELS/merlin

$ENVS/merlin/bin/python baselines/merlin/run.py \
  --checkpoint $MODELS/merlin/i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt \
  --cts $CTS --cases baselines/subset20.txt --out my_scores/merlin.csv.gz
$ENVS/check/bin/python baselines/check.py merlin --scores my_scores/merlin.csv.gz
```

The first run downloads the Clinical-Longformer tokenizer (1.2 GB). Prompts: `merlin/prompts.csv`. Harmless warnings:
deprecation and checkpoint-loading messages.

## NV-Reason-CT

[GitHub](https://github.com/NVIDIA-Medtech/NV-Reason-CT) · [Hugging Face](https://huggingface.co/nvidia/NV-Reason-CT).
Needs a GPU with bf16 and about 40 GB of memory.

```bash
$ENVS/check/bin/python baselines/check.py nv_reason_ct               # our scores

conda create -y -p $ENVS/nv_reason_ct python=3.11
$ENVS/nv_reason_ct/bin/pip install -r baselines/nv_reason_ct/requirements.txt

$ENVS/nv_reason_ct/bin/python baselines/nv_reason_ct/run.py --cts $CTS --cases baselines/subset20.txt \
  --out my_scores/nv_reason_ct.csv.gz
$ENVS/check/bin/python baselines/check.py nv_reason_ct --scores my_scores/nv_reason_ct.csv.gz
```

The first run downloads the model (10.6 GB) at revision `386b93e`. On several GPUs, start one process per GPU with
`--shard 0/2`, `--shard 1/2`..., then rerun once without `--shard`. Harmless warning: "The fast path is not available
because one of the required library is not installed".
Score: logit(Yes) − logit(No) for "{finding}: present or absent in this CT? Answer Yes (for present) or No (for
absent).". The bf16 scores depend on how findings are batched, so `run.py` keeps our batches (`nv_reason_ct/labels_*.txt`).

## FlexiCT

[GitHub](https://github.com/ricklisz/FlexiCT) · [Hugging Face](https://huggingface.co/ricklisz123/FlexiCT-3D-VLM).
Text tower: [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Needs a GPU with bf16 (not
Turing).

```bash
$ENVS/check/bin/python baselines/check.py flexict                    # our scores

git clone https://github.com/ricklisz/FlexiCT $MODELS/FlexiCT
git -C $MODELS/FlexiCT checkout fd74ac06a31813fe02805674e96f811e9b2a5c43
conda create -y -p $ENVS/flexict python=3.11
$ENVS/flexict/bin/pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
$ENVS/flexict/bin/pip install -r baselines/flexict/requirements.txt
$ENVS/check/bin/hf download ricklisz123/FlexiCT-3D-VLM model.safetensors --revision bd37ec6b584463e7c0c9b20243a1317e33e953f4 \
  --local-dir $MODELS/FlexiCT-3D-VLM
$ENVS/check/bin/hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
  --local-dir $MODELS/Qwen3-Embedding-0.6B

$ENVS/flexict/bin/python baselines/flexict/run.py --code $MODELS/FlexiCT --weights $MODELS/FlexiCT-3D-VLM/model.safetensors \
  --text_model $MODELS/Qwen3-Embedding-0.6B --cts $CTS --cases baselines/subset20.txt --out my_scores/flexict.csv.gz
$ENVS/check/bin/python baselines/check.py flexict --scores my_scores/flexict.csv.gz
```

Prompts: the authors' templates (`build_prompt` in their code). Harmless warnings: "Warning: No valid labels for ..."
(the authors' own metrics, which need more CTs) and autocast FutureWarnings.

## RadFinder

[GitHub](https://github.com/lmb-freiburg/radfinder) · [Hugging Face](https://huggingface.co/lmb-freiburg/radfinder-2610-full)
(the `2610-full` model). Tokenizer: [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

```bash
$ENVS/check/bin/python baselines/check.py radfinder                  # our scores

git clone https://github.com/lmb-freiburg/radfinder $MODELS/radfinder
git -C $MODELS/radfinder checkout 9df31f26bd92d346b2e8741ab1967ce5c5947d90
conda create -y -p $ENVS/radfinder python=3.12
$ENVS/radfinder/bin/pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
$ENVS/radfinder/bin/pip install -r $MODELS/radfinder/frozen_pip_requirements.txt
$ENVS/radfinder/bin/pip install --no-deps -e $MODELS/radfinder
$ENVS/check/bin/hf download lmb-freiburg/radfinder-2610-full --revision b09f3051dba8baa6a152935aaf6df48721c94e23 \
  --local-dir $MODELS/radfinder-2610-full
$ENVS/check/bin/hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
  --local-dir $MODELS/Qwen3-Embedding-0.6B

$ENVS/radfinder/bin/python baselines/radfinder/run.py --radfinder $MODELS/radfinder --weights $MODELS/radfinder-2610-full \
  --tokenizer $MODELS/Qwen3-Embedding-0.6B --cts $CTS --cases baselines/subset20.txt --out my_scores/radfinder.csv.gz
$ENVS/check/bin/python baselines/check.py radfinder --scores my_scores/radfinder.csv.gz
```

Prompts: the authors' 7 templates, for the findings of `radfinder/labels.txt`. Loading the CTs is CPU-bound:
`--workers N` sets the CPU processes (default 8); use about the number of free cores. Harmless: the second `pip install`
reinstalls numpy, setuptools and a few other packages at the authors' versions.

## RADAR

[GitHub](https://github.com/alibaba-damo-academy/damo-radar) · [Hugging Face](https://huggingface.co/radar-generalist/RADAR).
RADAR runs its own test script (with `radar/merlin_test.patch`) and Chinese text prompts: "{organ}：{disease}" vs
"{organ}：未见明显异常" (`radar/items.json`). Needs a GPU with about 48 GB of memory.

```bash
$ENVS/check/bin/python baselines/check.py radar                      # our scores

git clone https://github.com/alibaba-damo-academy/damo-radar $MODELS/damo-radar
git -C $MODELS/damo-radar checkout 0dbf0ece209b77d722588e5e7943014d3db48f7f
git -C $MODELS/damo-radar apply $PWD/baselines/radar/merlin_test.patch
conda create -y -p $ENVS/radar python=3.10
$ENVS/radar/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$ENVS/radar/bin/pip install transformers==4.25.1 tokenizers==0.13.3 monai==1.3.2 nibabel==5.4.2 numpy==1.26.4 \
  pandas==2.3.3 simpleitk==2.5.8 einops==0.8.2 tqdm huggingface_hub==0.36.2
$ENVS/check/bin/hf download radar-generalist/RADAR --include checkpoint_radar_pretrain.pth "bert-base-chinese/*" \
  --revision 3861f2d3e004451c77a6d3afc3e66a9c3e00bc60 --local-dir $MODELS/damo-radar/ckpt

$ENVS/radar/bin/python baselines/radar/run.py --radar $MODELS/damo-radar --cts $CTS --cases baselines/subset20.txt \
  --out my_scores/radar.csv.gz
$ENVS/check/bin/python baselines/check.py radar --scores my_scores/radar.csv.gz
```

The score file has one row per CT and disease code: 159 codes for the 110 diseases. Newer GPUs than Turing use TF32
convolutions by default, which changes the scores by about 1e-4.

## Files

| File | Content |
|---|---|
| `findings.csv` | the 113 scored findings: organ, disease code, text |
| `scores/` | our scores (see "Our scores") |
| `expected_auc.csv` | our per-disease AUCs (10 decimals) |
| `organ_volumes.csv.gz` | organ volumes of the test CTs (from the MerlinPlus masks); diseases of organs under 1 cm³ are not scored, as in `score.py` |
| `subset20.txt` | the 20-CT subset |
| `get_cts.sh`, `prepare_cts.py` | CT download and preparation |
| `check.py` | the check; it scores with `score.py` |
| `<model>/` | inference code, prompts and pinned requirements |

`score.py` also reads a score file directly:

```bash
python score.py --pred baselines/scores/radar.csv.gz --volumes baselines/organ_volumes.csv.gz \
  --labels data/merlin_official_test_labels_prop.csv.gz --prompts prompts/merlin_test.yaml --variants score
```

Each model has its own licence; see its page. Jolia, RADAR, RadFinder and FlexiCT weights are for non-commercial use.
