# Self-Supervised Texture-Decomposition and Defect Amplification Network (STDAN)

This repository provides the full reproducible implementation of the manuscript:

**Texture Conditioned GAN Based Self Supervised Framework for Fabric Defect Detection**

## Dataset

FD Dataset (Figshare):
https://figshare.com/articles/dataset/FD_Dataset_7z/25546465

Place images inside:

```text
data/train
data/test
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Training

```bash
python main.py
```

---

## Figure Reproduction

```bash
python src/reproduce_figures.py
```

---

## Outputs

```text
outputs/checkpoints/
outputs/plots/
outputs/metrics/
```

---

## Model

STDAN consists of:

* texture encoder
* defect amplification decoder
* self-supervised reconstruction objective
* ROC/AUC based evaluation

---

## Reproducibility

All experiments were performed using fixed architecture settings and reproducible scripts suitable for Zenodo DOI archival.
