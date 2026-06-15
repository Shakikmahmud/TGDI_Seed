# TGDI-ES: Adaptive Temporal Germination Dynamics Framework

This repository contains the source code and reproducible outputs for the study:

**An Adaptive Temporal Germination Dynamics Framework for Early Maize Seed Vigor Screening from RGB Annotation Sequences**

TGDI-ES converts object-level RGB seed germination annotations into temporal seed-lot trajectories, derives interpretable seed-vigor indicators, predicts final vigor from early observation windows, and applies an adaptive early-stopping rule to decide when enough temporal evidence is available for early screening.

---

## 1. Key idea

Most seed-germination computer vision studies focus on detecting visible states, such as ungerminated seed, germinating seed, primary root, or secondary root. TGDI-ES uses those detected/annotated states for a higher-level task:

> **early seed-vigor decision support from temporal germination dynamics.**

The framework has four main components:

1. **TGDI temporal index**  
   Converts five germination states into a continuous Temporal Germination Dynamics Index.

2. **Temporal vigor indicators**  
   Extracts biologically meaningful metrics such as final TGDI, TGDI-AUC, T25, T50, T75, maximum TGDI slope, primary-root onset, and secondary-root onset.

3. **Fixed-window early prediction**  
   Predicts final TGDI from partial observation windows such as 24 h, 48 h, and 72 h.

4. **Adaptive early stopping**  
   Stops observation automatically when predicted final TGDI becomes stable across consecutive temporal windows.

---

## 2. TGDI formulation

The dataset contains five object-level germination states:

| State | Weight |
|---|---:|
| Ungerminated | 0.00 |
| Germinating | 0.25 |
| Germinated | 0.50 |
| Primary root | 0.75 |
| Secondary root | 1.00 |

For each image or sequence-time record, TGDI is calculated as:

```text
TGDI = weighted_sum(germination_state_counts) / total_detected_objects
```

Higher TGDI indicates more advanced germination and stronger seed-lot development.

---

## 3. Repository structure

```text
TGDI_ES_GitHub/
│
├── src/
│   └── tgdi_es_pipeline.py             
│
├── data/
│
├── results/
│   ├── binary_model_data.csv
│   ├── tgdi_adaptive_early_stopping_decisions.csv
│   ├── tgdi_adaptive_early_stopping_summary.csv
│   ├── tgdi_regression_results.csv
│   ├── tgdi_sequence_time_dataset.csv
│   └── tgdi_temporal_vigor_metrics.csv
│
├── requirements.txt
├── README.md
```

---

## 4. Dataset

This work uses the public **Seed Vigor Detection RGB Image** dataset, which contains maize seed germination RGB images and Pascal VOC XML annotations.

Recommended execution environment:

- **Kaggle Notebook** for reading the original dataset directly without slow file-by-file download.
- **Colab/local Python** for re-running the analysis from the generated `tgdi_sequence_time_dataset.csv`.

The raw image dataset is large, so this repository does **not** include raw images. The code can parse the original XML files when the dataset is mounted locally or through Kaggle input.

---

## 5. Installation

Clone the repository

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
# .venv\Scripts\activate       # Windows
```

Install requirements:

```bash
pip install -r requirements.txt
```

---

## 6. Run from existing sequence-time CSV

If you already have `tgdi_sequence_time_dataset.csv`, run:

```bash
python src/tgdi_es_pipeline.py \
  --sequence-csv results/tgdi_sequence_time_dataset.csv \
  --output-dir outputs
```

This will generate:

```text
outputs/tgdi_temporal_vigor_metrics.csv
outputs/tgdi_regression_results.csv
outputs/binary_model_data.csv
outputs/tgdi_adaptive_early_stopping_decisions.csv
outputs/tgdi_adaptive_early_stopping_summary.csv
outputs/tgdi_trend.png
outputs/fixed_window_regression_grouped_bar.png
outputs/adaptive_early_stopping_summary.png
```

---

## 7. Run from raw XML annotations

If the original dataset is available in a Kaggle Notebook, use:

```bash
python src/tgdi_es_pipeline.py \
  --input-root /kaggle/input \
  --output-dir /kaggle/working/tgdi_es_outputs
```

If the annotations are stored locally:

```bash
python src/tgdi_es_pipeline.py \
  --input-root path/to/Annotations \
  --output-dir outputs
```

The script will recursively search for XML files, parse Pascal VOC annotations, and generate object-level, image-level, and sequence-time TGDI datasets.

---

## 8. Main outputs

### 8.1 Extracted temporal dataset

| Item | Value |
|---|---:|
| Sequence folders | 120 |
| Sequence-time records | 16,508 |
| Germination states | 5 |
| Main temporal index | TGDI |

### 8.2 Fixed-window final TGDI prediction

| Window | Best model | Approx. R² |
|---|---|---:|
| 24 h | Ridge Regression | 0.243 |
| 48 h | Random Forest / Ridge | about 0.70 |
| 72 h | Ridge Regression | 0.834 |

### 8.3 Adaptive early stopping

Using the stability rule:

```text
Stop when predicted final TGDI changes by less than 0.03 for two consecutive windows.
```

Representative result:

| Model | Mean decision hour | Mean saved hours | R² | Binary accuracy |
|---|---:|---:|---:|---:|
| Ridge | about 92 h | about 61 h | about 0.95 | about 96.7% |
| Random Forest | about 90 h | about 63 h | about 0.90 | about 93.3% |
| Gradient Boosting | about 100 h | about 53 h | about 0.94 | about 96.7% |

---

## 9. Method summary

The pipeline performs the following steps:

```text
Pascal VOC XML annotations
        ↓
Object-level germination state extraction
        ↓
Image-level state counts and TGDI calculation
        ↓
Sequence-time temporal TGDI trajectory construction
        ↓
Temporal vigor metrics: AUC, slope, T25, T50, onset times
        ↓
Fixed-window final TGDI regression
        ↓
Binary low/acceptable vigor screening
        ↓
Adaptive early-stopping decision analysis
```

---

## 10. Important files

### `src/tgdi_es_pipeline.py`

Complete source code for:

- XML parsing
- label cleaning
- TGDI calculation
- temporal metrics
- fixed-window regression
- binary screening
- adaptive early stopping
- figure generation

### `results/tgdi_sequence_time_dataset.csv`

Main derived input table for reproducing all ML and temporal analyses.

### `results/tgdi_temporal_vigor_metrics.csv`

Temporal vigor indicators for each sequence.

### `results/tgdi_adaptive_early_stopping_summary.csv`

Main adaptive early-stopping result table.
