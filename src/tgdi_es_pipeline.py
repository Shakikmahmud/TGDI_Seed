#!/usr/bin/env python3
"""
TGDI-ES: Adaptive Temporal Germination Dynamics Framework
=========================================================

This script reproduces the main computational workflow for the paper:
"An Adaptive Temporal Germination Dynamics Framework for Early Maize Seed
Vigor Screening from RGB Annotation Sequences".

The pipeline can start from either:
1. Pascal VOC XML annotation files from the Seed Vigor Detection RGB Image dataset, or
2. a precomputed sequence-time CSV file.

Main outputs:
- object-level annotation table
- image-level TGDI dataset
- sequence-time TGDI dataset
- temporal vigor metrics
- fixed-window final TGDI regression results
- binary low/acceptable vigor screening results
- adaptive early-stopping decisions and summary
- publication-style figures

Author: Replace with your name/lab
License: MIT
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

GERMINATION_STATES = [
    "ungerminated",
    "germinating",
    "germinated",
    "primary_root",
    "secondary_root",
]

TGDI_WEIGHTS = {
    "ungerminated": 0.00,
    "germinating": 0.25,
    "germinated": 0.50,
    "primary_root": 0.75,
    "secondary_root": 1.00,
}

RANDOM_STATE = 42


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_trapz(y: Sequence[float], x: Sequence[float]) -> float:
    """Compatibility wrapper for NumPy trapezoidal integration."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if len(y_arr) < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y_arr, x_arr))
    return float(np.trapz(y_arr, x_arr))


def clean_label(label: str) -> str:
    """Normalize label names from LabelImg/Pascal VOC XML annotations."""
    x = str(label).lower().strip().replace("_", " ").replace("-", " ")
    x = re.sub(r"\s+", " ", x)

    if "secondary" in x:
        return "secondary_root"
    if "primary" in x:
        return "primary_root"
    if "ungerminated" in x or "un germinated" in x or "not germinated" in x:
        return "ungerminated"
    if "germinating" in x:
        return "germinating"
    if "germinated" in x:
        return "germinated"
    return x.replace(" ", "_")


def extract_datetime_from_filename(name: str) -> pd.Timestamp:
    """Extract datetime from filenames such as IMG_20230322_220059.jpg."""
    text = str(name)
    match = re.search(r"(\d{8})[_-](\d{4,6})", text)
    if not match:
        return pd.NaT
    date_part = match.group(1)
    time_part = match.group(2)[:4]  # HHMM
    dt_text = date_part + time_part
    return pd.to_datetime(dt_text, format="%Y%m%d%H%M", errors="coerce")


def extract_sequence_id_from_path(path: str | Path) -> Optional[int]:
    """Extract sequence folder ID from annotation path.

    Expected paths may contain something like:
    Annotations/Annotations/1/IMG_20230322_220059.xml
    """
    text = str(path).replace("\\", "/")
    match = re.search(r"Annotations/Annotations/(\d+)/", text)
    if match:
        return int(match.group(1))

    parts = Path(path).parts
    for part in reversed(parts):
        if str(part).isdigit():
            return int(part)
    return None


def final_vigor_class(score: float) -> str:
    """Three-class TGDI category used as a baseline task."""
    if score < 0.34:
        return "low"
    if score < 0.67:
        return "medium"
    return "high"


def binary_vigor_class(score: float) -> str:
    """Practical two-class screening label."""
    return "low" if score < 0.34 else "acceptable"


# -----------------------------------------------------------------------------
# XML parsing and TGDI dataset construction
# -----------------------------------------------------------------------------

def parse_voc_xml(xml_path: str | Path) -> List[Dict]:
    """Parse a Pascal VOC XML annotation file into object-level rows."""
    xml_path = Path(xml_path)
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as exc:
        print(f"[WARN] Could not parse XML: {xml_path} | {exc}")
        return []

    filename_node = root.find("filename")
    filename = filename_node.text if filename_node is not None and filename_node.text else xml_path.stem + ".jpg"
    sequence_id = extract_sequence_id_from_path(xml_path)
    datetime_value = extract_datetime_from_filename(filename)

    size_node = root.find("size")
    image_width, image_height = None, None
    if size_node is not None:
        w = size_node.find("width")
        h = size_node.find("height")
        image_width = int(w.text) if w is not None and w.text else None
        image_height = int(h.text) if h is not None and h.text else None

    rows: List[Dict] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        label = name_node.text.strip().lower() if name_node is not None and name_node.text else "unknown"
        label_clean = clean_label(label)

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        try:
            xmin = int(float(bndbox.find("xmin").text))
            ymin = int(float(bndbox.find("ymin").text))
            xmax = int(float(bndbox.find("xmax").text))
            ymax = int(float(bndbox.find("ymax").text))
        except Exception:
            continue

        box_width = max(0, xmax - xmin)
        box_height = max(0, ymax - ymin)
        box_area = box_width * box_height

        rows.append(
            {
                "sequence_id": sequence_id,
                "xml_file": xml_path.name,
                "filename": filename,
                "datetime": datetime_value,
                "label": label,
                "label_clean": label_clean,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "box_width": box_width,
                "box_height": box_height,
                "box_area": box_area,
                "image_width": image_width,
                "image_height": image_height,
                "xml_path": str(xml_path),
            }
        )
    return rows


def parse_xml_annotations(input_root: str | Path, output_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse XML annotations and create object/image/sequence-level datasets."""
    output_dir = ensure_dir(output_dir)
    input_root = Path(input_root)
    xml_paths = sorted(input_root.rglob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"No XML files found under: {input_root}")

    print(f"[INFO] Found {len(xml_paths):,} XML files")
    records: List[Dict] = []
    for i, xml_path in enumerate(xml_paths, start=1):
        records.extend(parse_voc_xml(xml_path))
        if i % 1000 == 0:
            print(f"[INFO] Parsed {i:,}/{len(xml_paths):,} XML files | records={len(records):,}")

    df_obj = pd.DataFrame(records)
    if df_obj.empty:
        raise ValueError("No annotation objects were parsed. Check XML format and labels.")

    df_obj["datetime"] = pd.to_datetime(df_obj["datetime"], errors="coerce")
    if df_obj["datetime"].isna().all():
        raise ValueError("Could not extract datetime from filenames. Check naming convention.")

    start_time = df_obj["datetime"].min()
    df_obj["hour"] = ((df_obj["datetime"] - start_time).dt.total_seconds() / 3600).round().astype("Int64")

    df_img = create_image_level_dataset(df_obj)
    df_seq_time = create_sequence_time_dataset(df_img)

    df_obj.to_csv(output_dir / "tgdi_object_level_annotations.csv.gz", index=False, compression="gzip")
    df_img.to_csv(output_dir / "tgdi_image_level_dataset.csv", index=False)
    df_seq_time.to_csv(output_dir / "tgdi_sequence_time_dataset.csv", index=False)
    print(f"[INFO] Saved parsed datasets to {output_dir}")
    return df_obj, df_img, df_seq_time


def create_image_level_dataset(df_obj: pd.DataFrame) -> pd.DataFrame:
    """Aggregate object-level labels into image-level TGDI records."""
    for col in ["sequence_id", "filename", "datetime", "hour", "label_clean"]:
        if col not in df_obj.columns:
            raise KeyError(f"Missing required column in object dataframe: {col}")

    count_table = (
        df_obj.groupby(["sequence_id", "filename", "datetime", "hour", "label_clean"])
        .size()
        .reset_index(name="count")
    )

    df_img = count_table.pivot_table(
        index=["sequence_id", "filename", "datetime", "hour"],
        columns="label_clean",
        values="count",
        fill_value=0,
    ).reset_index()
    df_img.columns.name = None

    for state in GERMINATION_STATES:
        if state not in df_img.columns:
            df_img[state] = 0

    df_img["total_objects"] = df_img[GERMINATION_STATES].sum(axis=1)
    df_img["raw_tgdi"] = sum(TGDI_WEIGHTS[state] * df_img[state] for state in GERMINATION_STATES)
    df_img["tgdi"] = df_img["raw_tgdi"] / df_img["total_objects"].replace(0, np.nan)
    df_img["tgdi"] = df_img["tgdi"].fillna(0)
    df_img["vigor_class"] = df_img["tgdi"].apply(final_vigor_class)
    return df_img.sort_values(["sequence_id", "hour", "filename"]).reset_index(drop=True)


def create_sequence_time_dataset(df_img: pd.DataFrame) -> pd.DataFrame:
    """Aggregate image-level records into sequence-hour temporal trajectories."""
    cols = GERMINATION_STATES + ["total_objects", "tgdi"]
    df_seq_time = (
        df_img.groupby(["sequence_id", "hour"])[cols]
        .mean()
        .reset_index()
        .sort_values(["sequence_id", "hour"])
        .reset_index(drop=True)
    )
    df_seq_time.columns.name = None
    return df_seq_time


# -----------------------------------------------------------------------------
# TGDI temporal metrics
# -----------------------------------------------------------------------------

def time_to_threshold(group: pd.DataFrame, threshold: float) -> float:
    reached = group[group["tgdi"] >= threshold]
    return float(reached["hour"].min()) if len(reached) else np.nan


def first_nonzero_time(group: pd.DataFrame, col: str) -> float:
    reached = group[group[col] > 0]
    return float(reached["hour"].min()) if len(reached) else np.nan


def compute_temporal_metrics(df_seq_time: pd.DataFrame) -> pd.DataFrame:
    """Calculate biologically meaningful temporal vigor indicators per sequence."""
    rows: List[Dict] = []
    for seq_id, group in df_seq_time.groupby("sequence_id"):
        group = group.sort_values("hour").copy()
        group["tgdi_slope"] = group["tgdi"].diff() / group["hour"].diff()

        rows.append(
            {
                "sequence_id": seq_id,
                "final_hour": float(group["hour"].max()),
                "final_tgdi": float(group["tgdi"].iloc[-1]),
                "max_tgdi": float(group["tgdi"].max()),
                "mean_tgdi": float(group["tgdi"].mean()),
                "tgdi_auc": safe_trapz(group["tgdi"], group["hour"]),
                "max_tgdi_slope": float(group["tgdi_slope"].max(skipna=True)),
                "mean_tgdi_slope": float(group["tgdi_slope"].mean(skipna=True)),
                "t25": time_to_threshold(group, 0.25),
                "t50": time_to_threshold(group, 0.50),
                "t75": time_to_threshold(group, 0.75),
                "first_germinating_hour": first_nonzero_time(group, "germinating"),
                "first_germinated_hour": first_nonzero_time(group, "germinated"),
                "first_primary_root_hour": first_nonzero_time(group, "primary_root"),
                "first_secondary_root_hour": first_nonzero_time(group, "secondary_root"),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------

def final_targets(df_seq_time: pd.DataFrame) -> pd.DataFrame:
    """Extract final TGDI and target labels for each sequence."""
    final_df = (
        df_seq_time.sort_values(["sequence_id", "hour"])
        .groupby("sequence_id")
        .tail(1)[["sequence_id", "hour", "tgdi"]]
        .rename(columns={"hour": "final_hour", "tgdi": "final_tgdi"})
        .reset_index(drop=True)
    )
    final_df["final_vigor_class"] = final_df["final_tgdi"].apply(final_vigor_class)
    final_df["binary_vigor_class"] = final_df["final_tgdi"].apply(binary_vigor_class)
    return final_df


def build_early_features(df_seq_time: pd.DataFrame, cutoff_hour: int, final_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Create fixed-window early temporal features up to a cutoff hour."""
    early = df_seq_time[df_seq_time["hour"] <= cutoff_hour].copy()
    rows: List[Dict] = []

    for seq_id, group in early.groupby("sequence_id"):
        group = group.sort_values("hour").copy()
        if group.empty:
            continue

        group["tgdi_slope"] = group["tgdi"].diff() / group["hour"].diff()

        row = {
            "sequence_id": seq_id,
            "cutoff_hour": cutoff_hour,
            "early_tgdi_mean": float(group["tgdi"].mean()),
            "early_tgdi_max": float(group["tgdi"].max()),
            "early_tgdi_last": float(group["tgdi"].iloc[-1]),
            "early_tgdi_std": float(group["tgdi"].std()) if len(group) > 1 else 0.0,
            "early_tgdi_auc": safe_trapz(group["tgdi"], group["hour"]),
            "early_max_slope": float(group["tgdi_slope"].max(skipna=True)) if len(group) > 1 else 0.0,
            "early_mean_slope": float(group["tgdi_slope"].mean(skipna=True)) if len(group) > 1 else 0.0,
            "last_ungerminated": float(group["ungerminated"].iloc[-1]),
            "last_germinating": float(group["germinating"].iloc[-1]),
            "last_germinated": float(group["germinated"].iloc[-1]),
            "last_primary_root": float(group["primary_root"].iloc[-1]),
            "last_secondary_root": float(group["secondary_root"].iloc[-1]),
            "mean_ungerminated": float(group["ungerminated"].mean()),
            "mean_germinating": float(group["germinating"].mean()),
            "mean_germinated": float(group["germinated"].mean()),
            "mean_primary_root": float(group["primary_root"].mean()),
            "mean_secondary_root": float(group["secondary_root"].mean()),
        }
        rows.append(row)

    features = pd.DataFrame(rows).fillna(0)
    if final_df is not None:
        features = features.merge(final_df, on="sequence_id", how="inner")
    return features


def feature_columns() -> List[str]:
    return [
        "early_tgdi_mean",
        "early_tgdi_max",
        "early_tgdi_last",
        "early_tgdi_std",
        "early_tgdi_auc",
        "early_max_slope",
        "early_mean_slope",
        "last_ungerminated",
        "last_germinating",
        "last_germinated",
        "last_primary_root",
        "last_secondary_root",
        "mean_ungerminated",
        "mean_germinating",
        "mean_germinated",
        "mean_primary_root",
        "mean_secondary_root",
    ]


# -----------------------------------------------------------------------------
# Model definitions
# -----------------------------------------------------------------------------

def regression_models() -> Dict[str, object]:
    return {
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE))]
        ),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def classification_models() -> Dict[str, object]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def split_sequences(final_df: pd.DataFrame, test_size: float = 0.25, seed: int = RANDOM_STATE) -> Tuple[np.ndarray, np.ndarray]:
    seqs = final_df["sequence_id"].values
    return train_test_split(seqs, test_size=test_size, random_state=seed)


# -----------------------------------------------------------------------------
# Experiments
# -----------------------------------------------------------------------------

def run_fixed_window_regression(
    df_seq_time: pd.DataFrame,
    output_dir: str | Path,
    cutoffs: Sequence[int] = (24, 48, 72),
    test_size: float = 0.25,
) -> pd.DataFrame:
    output_dir = ensure_dir(output_dir)
    final_df = final_targets(df_seq_time)
    train_seqs, test_seqs = split_sequences(final_df, test_size=test_size)
    rows: List[Dict] = []

    for cutoff in cutoffs:
        features = build_early_features(df_seq_time, cutoff, final_df)
        train_df = features[features["sequence_id"].isin(train_seqs)]
        test_df = features[features["sequence_id"].isin(test_seqs)]
        X_train = train_df[feature_columns()]
        y_train = train_df["final_tgdi"]
        X_test = test_df[feature_columns()]
        y_test = test_df["final_tgdi"]

        for model_name, model in regression_models().items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            rows.append(
                {
                    "cutoff_hour": cutoff,
                    "model": model_name,
                    "MAE": mean_absolute_error(y_test, pred),
                    "RMSE": math.sqrt(mean_squared_error(y_test, pred)),
                    "R2": r2_score(y_test, pred),
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "tgdi_regression_results.csv", index=False)
    plot_fixed_window_regression(results, output_dir / "fixed_window_regression_grouped_bar.png")
    return results


def run_binary_screening(
    df_seq_time: pd.DataFrame,
    output_dir: str | Path,
    cutoffs: Sequence[int] = (24, 48, 72),
    test_size: float = 0.25,
) -> pd.DataFrame:
    output_dir = ensure_dir(output_dir)
    final_df = final_targets(df_seq_time)
    rows: List[Dict] = []

    for cutoff in cutoffs:
        features = build_early_features(df_seq_time, cutoff, final_df)
        y_all = features["binary_vigor_class"]
        stratify_y = y_all if y_all.value_counts().min() >= 2 else None
        train_df, test_df = train_test_split(
            features, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify_y
        )
        X_train = train_df[feature_columns()]
        y_train = train_df["binary_vigor_class"]
        X_test = test_df[feature_columns()]
        y_test = test_df["binary_vigor_class"]

        for model_name, model in classification_models().items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            rows.append(
                {
                    "cutoff": f"First {cutoff} hours",
                    "cutoff_hour": cutoff,
                    "model": model_name,
                    "accuracy": accuracy_score(y_test, pred),
                    "weighted_f1": f1_score(y_test, pred, average="weighted"),
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "binary_model_data.csv", index=False)
    return results


def run_adaptive_early_stopping(
    df_seq_time: pd.DataFrame,
    output_dir: str | Path,
    model_names: Sequence[str] = ("Ridge Regression", "Random Forest", "Gradient Boosting"),
    min_cutoff: int = 36,
    max_cutoff: Optional[int] = None,
    step: int = 12,
    delta: float = 0.03,
    stability_k: int = 2,
    test_size: float = 0.25,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run adaptive early stopping.

    The model predicts final TGDI at repeated time windows. A sequence is stopped
    when the absolute prediction change is below ``delta`` for ``stability_k``
    consecutive windows. Otherwise, the latest available cutoff is used.
    """
    output_dir = ensure_dir(output_dir)
    final_df = final_targets(df_seq_time)
    train_seqs, test_seqs = split_sequences(final_df, test_size=test_size)

    if max_cutoff is None:
        max_cutoff = int((df_seq_time["hour"].max() // step) * step)

    cutoffs = list(range(min_cutoff, max_cutoff + 1, step))
    all_reg_models = regression_models()

    all_decisions: List[Dict] = []
    summary_rows: List[Dict] = []

    for model_name in model_names:
        if model_name not in all_reg_models:
            raise KeyError(f"Unknown regression model: {model_name}")

        # Train one model per cutoff using training sequences.
        fitted_by_cutoff: Dict[int, object] = {}
        for cutoff in cutoffs:
            features = build_early_features(df_seq_time, cutoff, final_df)
            train_df = features[features["sequence_id"].isin(train_seqs)]
            if train_df.empty:
                continue
            model = regression_models()[model_name]
            model.fit(train_df[feature_columns()], train_df["final_tgdi"])
            fitted_by_cutoff[cutoff] = model

        model_decisions: List[Dict] = []
        for seq_id in test_seqs:
            true_row = final_df[final_df["sequence_id"] == seq_id].iloc[0]
            final_hour = float(true_row["final_hour"])
            final_tgdi = float(true_row["final_tgdi"])

            predictions: List[Tuple[int, float]] = []
            for cutoff in cutoffs:
                if cutoff > final_hour or cutoff not in fitted_by_cutoff:
                    continue
                feat = build_early_features(df_seq_time[df_seq_time["sequence_id"] == seq_id], cutoff, None)
                if feat.empty:
                    continue
                pred = float(fitted_by_cutoff[cutoff].predict(feat[feature_columns()])[0])
                predictions.append((cutoff, pred))

            if not predictions:
                continue

            stop_cutoff, stop_pred = predictions[-1]
            stable_count = 0
            previous_pred: Optional[float] = None
            for cutoff, pred in predictions:
                if previous_pred is not None and abs(pred - previous_pred) < delta:
                    stable_count += 1
                else:
                    stable_count = 0
                previous_pred = pred
                if stable_count >= stability_k:
                    stop_cutoff, stop_pred = cutoff, pred
                    break

            model_decisions.append(
                {
                    "sequence_id": seq_id,
                    "final_tgdi": final_tgdi,
                    "final_hour": final_hour,
                    "cutoff_hour": float(stop_cutoff),
                    "pred_final_tgdi": float(stop_pred),
                    "model": model_name.replace(" Regression", ""),
                    "saved_hours": float(final_hour - stop_cutoff),
                }
            )

        decision_df = pd.DataFrame(model_decisions)
        if decision_df.empty:
            continue

        y_true = decision_df["final_tgdi"]
        y_pred = decision_df["pred_final_tgdi"]
        true_binary = y_true.apply(binary_vigor_class)
        pred_binary = y_pred.apply(binary_vigor_class)

        summary_rows.append(
            {
                "model": model_name.replace(" Regression", ""),
                "delta": delta,
                "stability_k": stability_k,
                "min_cutoff": min_cutoff,
                "n_test": len(decision_df),
                "mean_decision_hour": decision_df["cutoff_hour"].mean(),
                "median_decision_hour": decision_df["cutoff_hour"].median(),
                "mean_saved_hours": decision_df["saved_hours"].mean(),
                "MAE": mean_absolute_error(y_true, y_pred),
                "RMSE": math.sqrt(mean_squared_error(y_true, y_pred)),
                "R2": r2_score(y_true, y_pred),
                "binary_acc": accuracy_score(true_binary, pred_binary),
                "binary_f1": f1_score(true_binary, pred_binary, average="weighted"),
            }
        )
        all_decisions.extend(model_decisions)

    decisions = pd.DataFrame(all_decisions)
    summary = pd.DataFrame(summary_rows)
    decisions.to_csv(output_dir / "tgdi_adaptive_early_stopping_decisions.csv", index=False)
    summary.to_csv(output_dir / "tgdi_adaptive_early_stopping_summary.csv", index=False)
    plot_adaptive_summary(summary, output_dir / "adaptive_early_stopping_summary.png")
    return decisions, summary


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

def plot_tgdi_trend(df_seq_time: pd.DataFrame, output_path: str | Path) -> None:
    tgdi_time = df_seq_time.groupby("hour")["tgdi"].mean().reset_index()
    plt.figure(figsize=(9, 4.8))
    plt.plot(tgdi_time["hour"], tgdi_time["tgdi"], marker="o", linewidth=2)
    plt.xlabel("Observation time (hours)")
    plt.ylabel("Mean TGDI")
    plt.title("Temporal Germination Dynamics Index Over Time")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fixed_window_regression(results: pd.DataFrame, output_path: str | Path) -> None:
    """Grouped bar chart for fixed-window final TGDI prediction."""
    models = ["Ridge Regression", "Random Forest", "Gradient Boosting"]
    labels = {"Ridge Regression": "Ridge", "Random Forest": "Random Forest", "Gradient Boosting": "Gradient Boosting"}
    cutoffs = sorted(results["cutoff_hour"].unique())
    x = np.arange(len(cutoffs))
    width = 0.24

    plt.figure(figsize=(9, 5))
    for i, model_name in enumerate(models):
        sub = results[results["model"] == model_name].set_index("cutoff_hour").reindex(cutoffs)
        values = sub["R2"].values
        bars = plt.bar(x + (i - 1) * width, values, width=width, label=labels[model_name])
        for bar, val in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=9)

    plt.xticks(x, [str(c) for c in cutoffs])
    plt.ylim(0, 0.92)
    plt.xlabel("Early observation window (hours)")
    plt.ylabel(r"$R^2$ for final TGDI prediction")
    plt.title("Fixed-Window Early Prediction of Final TGDI")
    plt.grid(axis="y", linestyle="--", alpha=0.45)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_adaptive_summary(summary: pd.DataFrame, output_path: str | Path) -> None:
    if summary.empty:
        return
    labels = summary["model"].tolist()
    x = np.arange(len(labels))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax1.bar(x - width / 2, summary["R2"], width=width, label="R²")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Adaptive prediction R²")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, summary["mean_saved_hours"], width=width, label="Saved hours", alpha=0.65)
    ax2.set_ylabel("Mean saved hours")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center")
    plt.title("Adaptive Early-Stopping Performance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)

    if args.sequence_csv:
        df_seq_time = pd.read_csv(args.sequence_csv)
        print(f"[INFO] Loaded sequence-time dataset: {args.sequence_csv} | shape={df_seq_time.shape}")
    else:
        if not args.input_root:
            raise ValueError("Provide either --input-root for XML annotations or --sequence-csv for an existing sequence-time dataset.")
        _, _, df_seq_time = parse_xml_annotations(args.input_root, output_dir)

    df_seq_time = df_seq_time.sort_values(["sequence_id", "hour"]).reset_index(drop=True)
    df_seq_time.to_csv(output_dir / "tgdi_sequence_time_dataset.csv", index=False)

    metrics = compute_temporal_metrics(df_seq_time)
    metrics.to_csv(output_dir / "tgdi_temporal_vigor_metrics.csv", index=False)
    print(f"[INFO] Temporal metrics saved: {output_dir / 'tgdi_temporal_vigor_metrics.csv'}")

    plot_tgdi_trend(df_seq_time, output_dir / "tgdi_trend.png")

    reg_results = run_fixed_window_regression(df_seq_time, output_dir, cutoffs=args.cutoffs)
    print("\n[INFO] Fixed-window regression results")
    print(reg_results)

    binary_results = run_binary_screening(df_seq_time, output_dir, cutoffs=args.cutoffs)
    print("\n[INFO] Binary screening results")
    print(binary_results)

    decisions, summary = run_adaptive_early_stopping(
        df_seq_time,
        output_dir,
        min_cutoff=args.min_cutoff,
        step=args.step,
        delta=args.delta,
        stability_k=args.stability_k,
    )
    print("\n[INFO] Adaptive early-stopping summary")
    print(summary)

    print(f"\n[DONE] All outputs saved to: {output_dir}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TGDI-ES seed vigor analysis pipeline")
    parser.add_argument("--input-root", type=str, default=None, help="Root folder containing Pascal VOC XML annotation files")
    parser.add_argument("--sequence-csv", type=str, default=None, help="Existing tgdi_sequence_time_dataset.csv file")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[24, 48, 72], help="Fixed-window cutoffs in hours")
    parser.add_argument("--min-cutoff", type=int, default=36, help="Minimum cutoff for adaptive early stopping")
    parser.add_argument("--step", type=int, default=12, help="Adaptive window step in hours")
    parser.add_argument("--delta", type=float, default=0.03, help="Prediction stability threshold for adaptive stopping")
    parser.add_argument("--stability-k", type=int, default=2, help="Number of consecutive stable windows required")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
