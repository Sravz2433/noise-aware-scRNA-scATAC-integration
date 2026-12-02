# QC-guided noise-aware multimodal VAE-Transformer (V2)

Paired scRNA-seq + scATAC-seq integration, with measured QC variables used to
shape a technical-noise latent branch.

> Status: written but **not yet executed**. Run `python tests/test_smoke.py`
> first; it exercises every module on a tiny synthetic dataset.

## Folder map

```
configs/        bmmc.yaml (main), pbmc10k.yaml (secondary)
scripts/        prepare_data.py -> train.py -> evaluate.py
src/
  config.py, utils.py
  data/         loading.py     read .h5ad / 10x .h5, split RNA vs ATAC
                qc.py          build + normalise the QC variables
                preprocess.py  RNA (HVG, z-score), ATAC (TF-IDF, LSI, peak subset)
                splits.py      random-stratified or held-out-batch split
                pipeline.py    the full prepare step (fit on train only)
                dataset.py     PyTorch Dataset / DataLoader
  models/       encoders.py, vae.py, decomposition.py, transformer.py,
                decoders.py, model.py
  losses/       reconstruction.py, regularizers.py, composite.py
  training/     trainer.py (loop, schedules, early stopping), latents.py
  evaluation/   metrics.py (biology / batch / QC / reconstruction), baselines.py
tests/          make_synthetic.py, test_smoke.py
```

## Run order

```bash
pip install -r requirements.txt
python tests/test_smoke.py                                   # sanity check
python scripts/prepare_data.py --config configs/bmmc.yaml
python scripts/train.py        --config configs/bmmc.yaml
python scripts/evaluate.py     --run outputs/bmmc_v2

# comparison run: same architecture, no QC supervision / adversary / independence
python scripts/train.py --config configs/bmmc.yaml \
  --override loss.qc_weight=0 loss.adv_weight=0 loss.indep_weight=0 train.out_dir=outputs/bmmc_no_qc
python scripts/evaluate.py --run outputs/bmmc_no_qc
```

## What changed from V1, and why

| V1 problem | V2 fix | Where |
|---|---|---|
| `z_bio` fed nothing: unconstrained | `z_bio` is a Transformer token, so it affects reconstruction | `models/transformer.py` |
| Nothing stopped QC information sitting in `z_bio` | Adversary with gradient reversal predicts QC from `z_bio`; the encoder is trained to make it fail | `models/decomposition.py`, `losses/composite.py` |
| Branches only "designated", free to overlap | Cross-correlation penalty between `z_bio` and `z_noise` | `losses/regularizers.py` |
| ATAC trained with MSE on 111k binary features | BCE with logits on a 30k-peak target | `losses/reconstruction.py` |
| Single PBMC batch: noise removal untestable | Batch-rich BMMC data + iLISI / batch ASW | `evaluation/metrics.py` |
| QC link could be pure biology | QC metrics also reported *within cell types* | `evaluation/metrics.py` |
| No reference point | PCA+LSI baseline and a no-QC run | `evaluation/baselines.py` |

## Things to know

* **No leakage:** HVGs, TF-IDF, LSI, QC normalisation are fitted on train cells only
  (`data/pipeline.py`).
* **QC variables** are computed from counts (RNA depth, genes detected, % mito,
  peaks detected) plus any numeric obs columns listed in `extra_qc_columns`.
  Check the printed `[qc] using ...` line and edit the list.
* **`drop_first_component: false`** keeps the depth-correlated first LSI component,
  as in V1. Setting it to true removes depth from the ATAC input, which makes QC
  harder to predict from the latent; try both and report.
* **Independence is linear only** (`cross_correlation_loss`). Say "decorrelation",
  not "disentanglement", in the paper.
* **Honest comparison:** `integrated` is 256-d; `z_bio` / `z_noise` are 32-d. When
  you compare them, state the dimension gap (the metrics table prints `dim`).
* The Transformer no longer returns attention maps (V1 did). Add hooks if you
  want attention figures.