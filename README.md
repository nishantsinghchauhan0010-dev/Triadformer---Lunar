# TriadFormer

Code, derived data, and trained-model outputs for *TriadFormer: Cross-Attention Fusion of Hyperspectral, Topographic, and FeO Data for Unsupervised Clustering of a Chandrayaan-2 IIRS Strip* (Astronomy & Computing, under revision).

TriadFormer is a self-supervised autoencoder in which a Chandrayaan-2 IIRS patch queries elevation (TMC-2) and FeO context through cross-attention; the 64-dimensional latent vectors are clustered with K-means.

## Contents

| Path | Content |
|---|---|
| `code/fetch_feo.py` | Downloads the Clementine UVVIS 200 m mosaic rows of the strip and computes FeO in wt% (Lucey et al., 2000) |
| `code/fetch_mi_check.py` | Downloads the Kaguya MI FeO strip, used for comparison only |
| `code/prep.py` | Masking, resampling, patch selection, destriping factors, data audit |
| `code/models.py` | TriadFormer, TriadFormer-R, TriadFormer-S, and all comparison and control models |
| `code/train.py` | Plan and training of every run: main experiment (`--stage all`, 278 runs), extended experiment (`v2`, `v2ctl`, `v2post`, 165 runs), confirmation on new seeds (`v3`, 180 runs) |
| `code/analyze.py`, `code/compare_v2.py`, `code/compare_v3.py` | Clustering, stability, K sweep, resampling, statistics, read-out, unit description |
| `code/baselines.py` | PCA + K-means baseline (no network) |
| `code/make_paper*.py`, `code/figs.py`, `code/channel_table.py` | Write every table, number, result sentence, and figure of the paper; they stop if a worded claim no longer matches the results |
| `training/` | `run_training.py` for any CUDA machine, Kaggle, or Colab, and a Colab notebook |
| `data/` | Derived products: patch table, patch-mean spectra, channel table, data audit |
| `results/runs*/` | Configuration, metrics, and latent vectors of every trained model |
| `results/analysis/` | All aggregated numbers reported in the paper |
| `SUCCESS_RULE.md`, `SUCCESS_RULE_V3.md` | Criteria written before the extended and the confirmation runs |

## Reproduce the reported numbers (no GPU)

```bash
pip install -r requirements.txt
bash reproduce.sh
```

## Full pipeline from the public data

1. Download the IIRS reflectance cube and the TMC-2 DTM from the ISSDC PRADAN portal (https://pradan.issdc.gov.in/).
2. `python code/fetch_feo.py data/clementine_feo_lucey2000_strip.tif`
3. `python code/prep.py --iirs data.qub --hdr data.hdr --dem <TMC-2 DTM>.tif --feo_rgb <ClrBinned>.tif --feo_wt data/clementine_feo_lucey2000_strip.tif --out data` (writes `data/strip_patches.npz`, 565 MB, not stored here)
4. Train on a GPU: `python training/run_training.py` (main experiment), then `python code/train.py --data data/strip_patches.npz --out results/runs_v2 --stage v2` (and `v2ctl`, `v2post`), and `--out results/runs_v3 --stage v3`
5. `python code/baselines.py --data data --out results/analysis/baselines.json`, then `bash reproduce.sh`

Seeds: training 0-4 (main and extended), 5-14 (confirmation); random split 42. The split, patch list, and scaling rules are the same for all models.

## Data sources

IIRS and TMC-2: Indian Space Science Data Centre (PRADAN). Clementine UVVIS mosaic and Kaguya MI mineral maps: USGS Astrogeology Science Center.
