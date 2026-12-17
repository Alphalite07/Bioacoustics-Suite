"""Deterministic, file-grouped data splitting and lightweight embedding-probe training."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .audio import audio_to_pil_spectrogram
from .config import get_device
from .models import build_image_backbone
from . import project as project_store
from .manifest import atomic_write_json, write_run_manifest


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable data and model operations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def grouped_train_val_test_split(
    labels: Sequence[str],
    group_ids: Sequence[str],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Split sample indexes by group, ensuring every source file belongs to one split only."""
    if len(labels) != len(group_ids):
        raise ValueError("labels and group_ids must have equal length.")
    if not 0 <= val_ratio < 1 or not 0 <= test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("Validation and test ratios must be non-negative and sum to less than one.")
    groups = sorted(set(group_ids))
    if not groups:
        return {"train": [], "val": [], "test": []}

    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    labels_by_group: dict[str, set[str]] = {group: set() for group in groups}
    for label, group in zip(labels, group_ids):
        labels_by_group[group].add(label)
    remaining_by_label: dict[str, int] = {}
    for group_labels in labels_by_group.values():
        for label in group_labels:
            remaining_by_label[label] = remaining_by_label.get(label, 0) + 1

    assigned: dict[str, str] = {}
    for split_name, ratio, available_groups in (
        ("test", test_ratio, len(groups)),
        ("val", val_ratio, len(groups)),
    ):
        target_count = int(round(available_groups * ratio))
        if ratio > 0 and available_groups >= 3:
            target_count = max(1, target_count)
        for group in shuffled:
            if len([value for value in assigned.values() if value == split_name]) >= target_count:
                break
            if group in assigned:
                continue
            if all(remaining_by_label[label] > 1 for label in labels_by_group[group]):
                assigned[group] = split_name
                for label in labels_by_group[group]:
                    remaining_by_label[label] -= 1
    group_to_split = {
        group: assigned.get(group, "train") for group in groups
    }
    splits = {"train": [], "val": [], "test": []}
    for index, group in enumerate(group_ids):
        splits[group_to_split[group]].append(index)
    return splits


def _extract_embeddings(
    image_dataset: datasets.ImageFolder,
    extractor: torch.nn.Module,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(image_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    vectors: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for images, target in loader:
            embeddings = extractor(images.to(device))
            vectors.append(embeddings.detach().cpu().numpy())
            labels.append(target.numpy())
    return np.concatenate(vectors), np.concatenate(labels)


def _probe_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    one_hot = np.eye(len(class_names), dtype=np.int32)[y_true]
    pr_auc_values = []
    if len(class_names) > 1:
        for index in labels:
            if np.any(one_hot[:, index]):
                pr_auc_values.append(average_precision_score(one_hot[:, index], probabilities[:, index]))
    return {
        "classes": class_names,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": [
            {
                "class": class_names[index],
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index in labels
        ],
        "macro_f1": round(float(np.mean(f1)), 4) if len(f1) else 0.0,
        "macro_pr_auc": round(float(np.mean(pr_auc_values)), 4) if pr_auc_values else None,
    }


def train_embedding_probe(
    data_dir: str,
    output_dir: str,
    backbone: str = "resnet18",
    seed: int = 42,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Train a CPU-friendly LogisticRegression head over fixed spectrogram embeddings."""
    seed_everything(seed)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_dir = os.path.join(data_dir, "train")
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Missing dataset directory '{train_dir}'.")
    train_data = datasets.ImageFolder(train_dir, transform)
    if len(train_data.classes) < 2:
        raise ValueError("Few-shot embedding probe requires at least two training classes.")

    device = get_device()
    _, extractor = build_image_backbone(
        backbone=backbone, num_classes=len(train_data.classes), pretrained=True
    )
    extractor.eval().to(device)
    train_x, train_y = _extract_embeddings(train_data, extractor, device, batch_size)
    classifier = LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    classifier.fit(train_x, train_y)

    eval_split = "test"
    eval_dir = os.path.join(data_dir, eval_split)
    if not os.path.isdir(eval_dir) or not any(os.scandir(eval_dir)):
        eval_split = "val"
        eval_dir = os.path.join(data_dir, eval_split)
    if not os.path.isdir(eval_dir) or not any(os.scandir(eval_dir)):
        eval_split = "train"
        eval_data = train_data
        eval_x, eval_y = train_x, train_y
    else:
        eval_data = datasets.ImageFolder(eval_dir, transform)
        train_class_indexes = train_data.class_to_idx
        eval_data.samples = [
            (path, train_class_indexes[eval_data.classes[target]])
            for path, target in eval_data.samples
            if eval_data.classes[target] in train_class_indexes
        ]
        if not eval_data.samples:
            eval_split = "train"
            eval_data = train_data
            eval_x, eval_y = train_x, train_y
        else:
            eval_data.imgs = eval_data.samples
            eval_data.targets = [target for _, target in eval_data.samples]
            eval_data.classes = train_data.classes
            eval_data.class_to_idx = train_class_indexes
            eval_x, eval_y = _extract_embeddings(eval_data, extractor, device, batch_size)

    predicted = classifier.predict(eval_x)
    probabilities = classifier.predict_proba(eval_x)
    metrics = _probe_metrics(eval_y, predicted, probabilities, train_data.classes)
    metrics["evaluation_split"] = eval_split
    metrics["seed"] = int(seed)
    metrics["backbone"] = backbone
    metrics["embedding_count"] = int(len(train_y))

    os.makedirs(output_dir, exist_ok=True)
    import joblib

    model_path = os.path.join(output_dir, "few_shot_probe.joblib")
    metrics_path = os.path.join(output_dir, "metrics.json")
    matrix_path = os.path.join(output_dir, "confusion_matrix.png")
    metrics["model_path"] = model_path
    metrics["metrics_path"] = metrics_path
    metrics["confusion_matrix_path"] = matrix_path
    joblib.dump(
        {
            "classifier": classifier,
            "classes": train_data.classes,
            "backbone": backbone,
            "seed": int(seed),
        },
        model_path,
    )
    write_run_manifest(
        model_path,
        training_seed=seed,
        model_checkpoint_path=model_path,
        extra={"backbone": backbone, "dataset_dir": os.path.realpath(data_dir)},
    )
    atomic_write_json(metrics_path, metrics)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    figure, axis = plt.subplots(figsize=(max(5, len(train_data.classes) * 0.8), 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(train_data.classes)), train_data.classes, rotation=45, ha="right")
    axis.set_yticks(range(len(train_data.classes)), train_data.classes)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(f"Few-shot confusion matrix · {eval_split} split")
    figure.tight_layout()
    figure.savefig(matrix_path, dpi=300)
    plt.close(figure)

    for output_path in (metrics_path, matrix_path):
        write_run_manifest(
            output_path,
            training_seed=seed,
            model_checkpoint_path=model_path,
            extra={"backbone": backbone, "dataset_dir": os.path.realpath(data_dir)},
        )
    return metrics


def build_verified_project_splits(
    project_id: str,
    output_dir: str,
    db_path: str,
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict[str, Any]:
    """Export accepted human slices and split by source recording to prevent file leakage."""
    annotations = [
        item
        for item in project_store.list_project_annotations(project_id, db_path=db_path)
        if item["verified_status"] in ("accepted", "relabeled") and item["file_id"]
    ]
    if not annotations:
        raise ValueError("No accepted or relabeled project annotations are available for training.")

    seed_everything(seed)
    staging_dir = os.path.join(output_dir, "_staging")
    os.makedirs(staging_dir, exist_ok=True)
    image_paths: list[str] = []
    labels: list[str] = []
    groups: list[str] = []
    for annotation in annotations:
        duration = float(annotation["end_sec"]) - float(annotation["start_sec"])
        if duration <= 0 or duration > 30:
            raise ValueError(
                f"Annotation {annotation['id']} must be a positive slice no longer than 30 seconds."
            )
        audio, sample_rate = project_store.read_audio_slice(
            project_id,
            annotation["file_id"],
            float(annotation["start_sec"]),
            duration,
            db_path=db_path,
        )
        label = re.sub(r"[^a-zA-Z0-9_-]+", "_", annotation["label"].strip()).strip("_")
        if not label:
            raise ValueError(f"Annotation {annotation['id']} has an invalid class label.")
        image = audio_to_pil_spectrogram(
            audio,
            sample_rate,
            cmap="gray",
            fmin=int(annotation["min_hz"]),
            fmax=int(annotation["max_hz"]) or None,
        )
        path = os.path.join(staging_dir, f"{annotation['id']}.png")
        image.save(path, format="PNG")
        image_paths.append(path)
        labels.append(label)
        groups.append(annotation["file_id"])

    splits = grouped_train_val_test_split(
        labels,
        groups,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    for split_name, indexes in splits.items():
        for index in indexes:
            destination_dir = os.path.join(output_dir, split_name, labels[index])
            os.makedirs(destination_dir, exist_ok=True)
            shutil.copy2(
                image_paths[index],
                os.path.join(destination_dir, f"{annotations[index]['id']}.png"),
            )
    shutil.rmtree(staging_dir)
    split_groups = {
        split_name: sorted({groups[index] for index in indexes})
        for split_name, indexes in splits.items()
    }
    return {
        "data_dir": output_dir,
        "seed": int(seed),
        "sample_counts": {name: len(indexes) for name, indexes in splits.items()},
        "group_ids": split_groups,
        "annotation_count": len(annotations),
    }
