# KS-PAF: patient-level kidney stone detection on axial CT

Code and result files for the paper *Patient-Level Kidney Stone Detection on Axial CT Using a Compact Convolutional Network: Duplicate-Aware Development and External Testing* (under review).

One notebook runs the whole study. It covers the duplicate audit and cluster-disjoint folds, KS-PAF-Net training (5 folds x 3 seeds), patient-level fusion, calibration, Grad-CAM++ checks, cross-fitted MIL, the leakage experiment, leave-one-hospital-out, ablations, six pretrained baselines and the external test. The CSV files in `results/` are the outputs we report in the paper, so every number can be checked without retraining.

## Layout

```
notebook/KS-PAF.ipynb          full pipeline
data/annotations/              stone boxes, blinded control set, second-rater set
data/metadata/                 duplicate audit, clusters, fold assignment (seeds 0-2), body crops
results/                       tables, out-of-fold predictions, external test, training histories
results/figdata/               small arrays used by the figure script
figures/kspaf_jiim_figures.py  data figures, redrawn from results/
figures/schematics/            schematic figures (SVG -> PDF)
scripts/build_esm.py           tables of Online Resource 1
scripts/make_axial_subset.py   builds the external axial set from the CT-KIDNEY download
```

## Data

Images are not included here. Download them from the original sources.

- **Development set:** Abdalla et al. (2025), *Data Brief* 59:111446, Mendeley Data [doi:10.17632/fwhytt5mzd.2](https://doi.org/10.17632/fwhytt5mzd.2), CC BY 4.0. The notebook expects the `Original/{Stone, Non-Stone}` folders.
- **External set:** the CT-KIDNEY dataset of Islam et al. (2022), *Sci Rep* 12:11440, [doi:10.1038/s41598-022-15634-4](https://doi.org/10.1038/s41598-022-15634-4). We used the 4,130 axial Stone and Normal images. To rebuild that set:

  ```
  python scripts/make_axial_subset.py <CT-KIDNEY folder> AXIAL_ONLY_ready
  ```

  The file list comes from `results/external_islam_slices.csv`.
- **Stone boxes:** `data/annotations/Annotations/`. It holds the box file, the blinded control set and the second-rater set. The images in these folders are slices from the Abdalla dataset (CC BY 4.0).

## Running

We ran the notebook on Kaggle with one T4 GPU. Attach the three inputs as Kaggle datasets and run all cells. Internet is needed only for the timm weights of the baselines and for Uçar's reference grouping, which is used only as a cross-check.

A full run takes about 35 GPU hours, so it does not fit in one Kaggle session. Every stage caches its output and skips finished work. Save the output, attach it as an input and run again. Single stages can be switched off in the `RUN` dict (Section 1.4).

To run elsewhere:

```
pip install -r requirements.txt
export KSPAF_INPUT_ROOT=/path/to/inputs   # folder holding the three datasets
export KSPAF_WORK_ROOT=/path/to/work      # outputs go to <work>/outputs_v23
jupyter nbconvert --to notebook --execute notebook/KS-PAF.ipynb
```

`KSPAF_SMOKE=1` runs a small CPU test.

## Figures and supplementary tables

```
python figures/kspaf_jiim_figures.py results figs --meta data/metadata [--tiff]
python scripts/build_esm.py results figs/tables ESM_1.tex
```

The schematics are drawn in two steps: first the CT thumbnails, then the figures.

```
cd figures/schematics
python thumbs_ct.py ../../results/figdata thumbs
python thumbs_crops.py ../../results/figdata thumbs
python fig_arch.py thumbs out
python fig_audit.py thumbs out
python fig_overview.py thumbs out
```

`FigS3_external_duplicates`, `thumbs_external.py` and `fig_external.py` need `ext_dup_pairs_img.npy`. That file holds images from the Islam dataset, so it is not in this repository. The notebook writes it to `outputs_v23/Results/figdata/` when Stage XI runs.

## Not included

- CT images from either dataset
- trained weights (to be released on Zenodo)
- executed notebook and run logs

## Citation

Will be added after review.
