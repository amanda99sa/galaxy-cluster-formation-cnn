# Recovering the Formation History of Galaxy Clusters from Mock X-ray Images with a CNN

Can a convolutional neural network recover how a galaxy cluster formed from an X-ray image, its mass and its radius?
This repository contains the code of my master's thesis (University of Bonn, Argelander-Institut für Astronomie), in which a CNN predicts formation-history parameters of simulated galaxy clusters from mock X-ray images.

**Main target in this repo: formation redshift z50**, the redshift at which a cluster had assembled 50% of its final mass.

![Predicted vs. true z50 on the test set](results/z50_pred_vs_true_test.png)

## Results at a glance

| | R² | MAE | RMSE |
|---|---:|---:|---:|
| 5-fold cross-validation (mean ± std) | 0.467 ± 0.066 | 0.121 ± 0.009 | 0.158 ± 0.013 |
| Held-out test set (91 clusters, 273 images) | 0.422 | 0.129 | 0.168 |

Metrics use image projections in log10(z50) space. CV values are the mean and sample standard deviation of the five rows in the bundled CSV. These archived results predate the early-stopping correction. The archived prediction tables contain 599 distinct clusters (419 train, 89 validation, 91 test); the five CV folds partition the 508 training and validation clusters. The thesis reports 600 clusters and a 90-cluster test split, so its tables and the archived run differ slightly. The prediction tables do not record the reason for the one-cluster difference.
The thesis also trained models on three further targets (fractional growth, dynamical accretion rate, specific accretion rate); z50 and fractional growth are recovered best (see the thesis for all four).

**Mass-only comparison (thesis, Table 4.4).** On the thesis test split of 90 clusters, the CNN reduced RMSE by 24–26% in the four lower mass bins relative to the mass-only baseline. In the highest mass bin its RMSE was 10.84% higher.

**Known limitations**
- Predictions regress toward the mean: late-forming clusters are over-predicted and early-forming ones under-predicted.
- Simulations only (IllustrisTNG); no real observations.
- Small sample (600 clusters), so the mass-bin comparison has large error bars (5 bins with 18 clusters each).

## Data

- **Clusters:** 600 halos with M200c ≥ 10^14 Msun at z = 0.1 (248 from TNG300-1, 352 from TNG-Cluster). Source: [IllustrisTNG](https://www.tng-project.org/). The data is not included in this repo.
- **Images:** mock X-ray observations created with pyXSIM (photon lists) and SIXTE (instrument simulation), three projections (x, y, z) per cluster, so 1800 images in total.
- **Split:** approximately 70/15/15 by cluster. All three projections of a cluster always stay in the same subset, which avoids data leakage.

| Raw SIXTE image | Exposure-corrected image |
|---|---|
| ![raw](results/example_raw.png) | ![corrected](results/example_corrected.png) |

## Method

- **Model:** ResNet-style CNN with residual blocks, plus a branch for two metadata inputs (R200c and M200c), and a fully connected head that outputs a prediction and an uncertainty (σ).
- **Loss:** Gaussian negative log-likelihood plus smooth L1.
- **Target:** log10(z50), scaled to [-1, 1] with training-set statistics.
- **Training details:** images log-scaled, normalized and resized to 256×256, random 90° rotations and flips, a sampler that up-weights rare target values, early stopping, and learning-rate scheduling.
- **Tuning:** Optuna in three stages (architecture, training dynamics, sampler), selected on the validation set.
- **Evaluation:** one held-out test set, plus 5-fold cross-validation split by cluster.

## Usage

Run from the repository root. Install dependencies with `pip install -r requirements.txt`. The CSVs and figures in `results/` can be viewed without the original simulation inputs.

For training, set `TNG_DATA_DIR` to the directory containing the image folders `300-1/` and `cluster/` and the catalogs `dataset_300_final_strongest_disturbance.csv` and `dataset_cluster_final_strongest_disturbance.csv`. It defaults to `data/`. Individual paths can be overridden with `TNG300_IMAGE_DIR`, `TNG_CLUSTER_IMAGE_DIR`, `TNG300_LABEL_CSV` and `TNG_CLUSTER_LABEL_CSV`. Catalogs require GroupID, Formation_Redshift_z50, R200c_Mpc and Current_M200c_Msun. Image filenames follow `sim_img_<GroupID>_<view>_corr.fits` (or `sim_img_<GroupID>_corr.fits` for z).

```bash
python fr_tune.py              # train using the included parameters
python fr_tune.py cv           # run grouped cross-validation
python fr_tune.py eval         # evaluate best_model_z50_log10.pt after training
```

Optional tuning stages, in order: `python fr_tune.py tune_arch`, `python fr_tune.py tune`, `python fr_tune.py tune_sampler`. Training and tuning write outputs to the working directory; tuning updates the hyperparameter JSON.

## What this project shows

Image regression with CNNs (PyTorch), uncertainty estimation, hyperparameter optimization (Optuna), leakage-safe validation (split by cluster), baseline comparison, and an honest discussion of limitations.

## Citation and contact

Master's thesis, University of Bonn, 2026. Amanda Sabovic.
