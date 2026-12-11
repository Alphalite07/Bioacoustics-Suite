"""Multi-taxa dataset compilation and neural network training utilities."""

from __future__ import annotations

import copy
import glob
import os
import random
import shutil
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms

from .config import (
    BEHAVIOR_CLASS_MAP,
    BEHAVIOR_MODEL_PATH,
    SEQUENCE_LENGTH,
    discover_vocal_classes,
    get_device,
    get_model_path_for_taxon,
)
from .models import BehaviorLSTM, build_image_backbone
from .learning import seed_everything
from .manifest import write_run_manifest
from .taxa import get_taxon_profile


def _collect_images_by_class(
    raw_dir: str,
    target_classes: list[str],
    taxon_id: str = "universal",
) -> dict[str, list[str]]:
    """Collect image paths grouped by class from flat `<raw_dir>/<class>/` or `<raw_dir>/<taxon>/<class>/`."""
    profile = get_taxon_profile(taxon_id)
    grouped: dict[str, list[str]] = {}
    if not os.path.exists(raw_dir):
        return grouped

    for root, _, files in os.walk(raw_dir):
        rel = os.path.relpath(root, raw_dir)
        if rel == ".":
            continue
        parts = rel.split(os.sep)
        cls_name = os.path.basename(root).lower()
        if len(parts) >= 2 and profile.id != "universal" and parts[0].lower() != profile.id:
            continue
        if target_classes and cls_name not in target_classes:
            continue
        imgs = [
            os.path.join(root, f)
            for f in sorted(files)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if imgs:
            grouped.setdefault(cls_name, []).extend(imgs)

    return grouped


def compile_image_dataset(
    raw_dir: str = "raw_images",
    base_out_dir: str = "dataset",
    classes: Optional[list[str]] = None,
    taxon_id: str = "universal",
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile class-organized spectrogram images into a stratified train/val ImageFolder tree."""
    if not os.path.exists(raw_dir):
        return {
            "success": False,
            "message": f"Missing '{raw_dir}' directory.",
            "train": 0,
            "val": 0,
            "per_class": {},
        }

    target_classes = classes or discover_vocal_classes(raw_images_dir=raw_dir, taxon_id=taxon_id)
    grouped = _collect_images_by_class(raw_dir, target_classes, taxon_id=taxon_id)

    if os.path.exists(base_out_dir):
        shutil.rmtree(base_out_dir)

    rng = random.Random(seed)
    counters = {"train": 0, "val": 0}
    per_class: dict[str, dict[str, int]] = {}

    for class_name, image_files in sorted(grouped.items()):
        rng.shuffle(image_files)
        if len(image_files) == 1:
            n_val = 0
        else:
            n_val = max(1, int(round(len(image_files) * val_ratio)))
            if n_val >= len(image_files):
                n_val = len(image_files) - 1

        val_files = set(image_files[:n_val])
        per_class[class_name] = {"train": 0, "val": 0}

        for i, img_path in enumerate(image_files):
            split = "val" if img_path in val_files else "train"
            out_folder = os.path.join(base_out_dir, split, class_name)
            os.makedirs(out_folder, exist_ok=True)
            ext = os.path.splitext(img_path)[1].lower()
            out_file = os.path.join(out_folder, f"sample_{class_name}_{i:03d}{ext}")
            shutil.copy2(img_path, out_file)
            counters[split] += 1
            per_class[class_name][split] += 1

    if counters["train"] == 0:
        return {
            "success": False,
            "message": f"No training images found under '{raw_dir}' for taxon '{taxon_id}'.",
            "train": 0,
            "val": 0,
            "per_class": per_class,
        }

    return {
        "success": True,
        "message": f"Matrix Compiled (Train: {counters['train']} | Val: {counters['val']} | Classes: {len(per_class)})",
        "train": counters["train"],
        "val": counters["val"],
        "classes": sorted(per_class.keys()),
        "per_class": per_class,
    }


def train_acoustic_model(
    data_dir: str = "dataset",
    model_path: Optional[str] = None,
    taxon_id: str = "universal",
    backbone: str = "resnet18",
    epochs: int = 12,
    lr: float = 5e-4,
    batch_size: int = 8,
    seed: int = 42,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Train acoustic spectrogram classifier (ResNet-18 / ConvNeXt-Tiny / EfficientNet-B0 / MobileNetV3) and export checkpoint."""
    seed_everything(seed)
    profile = get_taxon_profile(taxon_id)
    out_model_path = model_path or get_model_path_for_taxon(profile.id)
    os.makedirs(os.path.dirname(out_model_path) or ".", exist_ok=True)

    train_dir = os.path.join(data_dir, "train")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Missing dataset directory '{train_dir}'. Compile dataset first.")

    data_transforms = {
        "train": transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=5, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    }

    image_datasets: dict[str, datasets.ImageFolder] = {
        "train": datasets.ImageFolder(train_dir, data_transforms["train"])
    }
    val_dir = os.path.join(data_dir, "val")
    if os.path.exists(val_dir) and any(
        os.scandir(os.path.join(val_dir, d))
        for d in os.listdir(val_dir)
        if os.path.isdir(os.path.join(val_dir, d))
    ):
        image_datasets["val"] = datasets.ImageFolder(val_dir, data_transforms["val"])

    dataloaders = {
        x: torch.utils.data.DataLoader(
            image_datasets[x], batch_size=batch_size, shuffle=(x == "train")
        )
        for x in image_datasets
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in image_datasets}
    class_names = image_datasets["train"].classes

    device = get_device()
    model, _ = build_image_backbone(backbone=backbone, num_classes=len(class_names), pretrained=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    has_val = "val" in dataloaders and dataset_sizes.get("val", 0) > 0
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_acc = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(epochs):
        epoch_metrics: dict[str, Any] = {"epoch": epoch + 1, "total_epochs": epochs}
        for phase in (["train", "val"] if has_val else ["train"]):
            model.train() if phase == "train" else model.eval()
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += float(loss.item()) * inputs.size(0)
                running_corrects += int(torch.sum(preds == labels.data).item())

            epoch_loss = running_loss / max(1, dataset_sizes[phase])
            epoch_acc = running_corrects / max(1, dataset_sizes[phase])
            epoch_metrics[f"{phase}_loss"] = round(epoch_loss, 4)
            epoch_metrics[f"{phase}_acc"] = round(epoch_acc, 4)

            if phase == "val" and epoch_acc >= best_val_acc:
                best_val_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        if not has_val:
            best_model_wts = copy.deepcopy(model.state_dict())

        history.append(epoch_metrics)
        if progress_cb:
            progress_cb(epoch_metrics)

    model.load_state_dict(best_model_wts)

    eval_summary: Optional[dict[str, Any]] = None
    eval_phase = "val" if has_val else "train"
    if eval_phase in dataloaders and dataset_sizes.get(eval_phase, 0) > 0:
        model.eval()
        n_cls = len(class_names)
        cm = np.zeros((n_cls, n_cls), dtype=int)
        with torch.no_grad():
            for inputs, labels in dataloaders[eval_phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                for t_idx, p_idx in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                    cm[int(t_idx), int(p_idx)] += 1

        per_class = []
        f1_vals = []
        for idx, cname in enumerate(class_names):
            tp = int(cm[idx, idx])
            fp = int(np.sum(cm[:, idx]) - tp)
            fn = int(np.sum(cm[idx, :]) - tp)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1_vals.append(f1)
            per_class.append(
                {
                    "class": cname,
                    "precision": round(prec, 3),
                    "recall": round(rec, 3),
                    "f1": round(f1, 3),
                    "support": int(np.sum(cm[idx, :])),
                }
            )
        eval_summary = {
            "split": eval_phase,
            "classes": class_names,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
            "macro_f1": round(float(np.mean(f1_vals)) if f1_vals else 0.0, 3),
        }

    checkpoint = {
        "state_dict": model.state_dict(),
        "classes": class_names,
        "backbone": backbone,
        "taxon": profile.id,
        "fmin": profile.fmin,
        "fmax": profile.fmax,
        "n_mels": profile.n_mels,
        "evaluation": eval_summary,
    }
    torch.save(checkpoint, out_model_path)
    write_run_manifest(
        out_model_path,
        training_seed=seed,
        model_checkpoint_path=out_model_path,
        extra={"taxon": profile.id, "backbone": backbone, "dataset_dir": os.path.realpath(data_dir)},
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_path": out_model_path,
        "taxon": profile.id,
        "backbone": backbone,
        "classes": class_names,
        "dataset_sizes": dataset_sizes,
        "seed": int(seed),
        "device": device.type,
        "best_val_acc": round(best_val_acc, 4) if has_val else None,
        "history": history,
        "evaluation": eval_summary,
    }


def load_behavior_sequences(
    behavior_dir: str = "behavior_data", sequence_length: int = SEQUENCE_LENGTH
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Load 17-point skeletal sequences from behavior_data/<class>.npy or <class>/*.npy."""
    if not os.path.exists(behavior_dir):
        raise FileNotFoundError(f"Directory '{behavior_dir}' does not exist.")

    x_chunks: list[np.ndarray] = []
    y_labels: list[int] = []
    counts_by_class: dict[str, int] = {k: 0 for k in BEHAVIOR_CLASS_MAP}

    candidate_files: list[tuple[str, str]] = []
    for file_path in sorted(glob.glob(os.path.join(behavior_dir, "*.npy"))):
        cls_name = os.path.splitext(os.path.basename(file_path))[0].lower()
        if cls_name in BEHAVIOR_CLASS_MAP:
            candidate_files.append((cls_name, file_path))

    for cls_name in BEHAVIOR_CLASS_MAP:
        sub_dir = os.path.join(behavior_dir, cls_name)
        if os.path.isdir(sub_dir):
            for file_path in sorted(glob.glob(os.path.join(sub_dir, "*.npy"))):
                candidate_files.append((cls_name, file_path))

    for cls_name, file_path in candidate_files:
        label = BEHAVIOR_CLASS_MAP[cls_name]
        matrix = np.load(file_path)
        if matrix.ndim == 3 and matrix.shape[1:] == (17, 2):
            flat = matrix.reshape(matrix.shape[0], 34)
        elif matrix.ndim == 2 and matrix.shape[1] == 34:
            flat = matrix
        else:
            continue

        if len(flat) < sequence_length:
            continue

        stride = max(1, sequence_length // 2)
        for i in range(0, len(flat) - sequence_length + 1, stride):
            x_chunks.append(flat[i : i + sequence_length])
            y_labels.append(label)
            counts_by_class[cls_name] += 1

    if not x_chunks:
        raise ValueError(
            f"No valid >={sequence_length}-frame skeletal sequences found in '{behavior_dir}'."
        )

    return (
        torch.tensor(np.array(x_chunks), dtype=torch.float32),
        torch.tensor(np.array(y_labels), dtype=torch.long),
        counts_by_class,
    )


def train_behavior_model(
    behavior_dir: str = "behavior_data",
    model_path: str = BEHAVIOR_MODEL_PATH,
    epochs: int = 150,
    lr: float = 1e-3,
    sequence_length: int = SEQUENCE_LENGTH,
    seed: int = 42,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Train BehaviorLSTM on skeletal trajectories and save weights."""
    seed_everything(seed)
    X, Y, counts = load_behavior_sequences(behavior_dir, sequence_length=sequence_length)
    device = get_device()
    model = BehaviorLSTM().to(device)
    X, Y = X.to(device), Y.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history: list[dict[str, Any]] = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, Y)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            preds = torch.argmax(outputs, dim=1)
            acc = float(torch.mean((preds == Y).float()).item())

        metrics = {
            "epoch": epoch + 1,
            "total_epochs": epochs,
            "loss": round(float(loss.item()), 4),
            "acc": round(acc, 4),
        }
        history.append(metrics)
        if progress_cb and ((epoch + 1) % 10 == 0 or epoch == epochs - 1):
            progress_cb(metrics)

    torch.save(model.state_dict(), model_path)
    write_run_manifest(
        model_path,
        training_seed=seed,
        model_checkpoint_path=model_path,
        extra={"dataset_dir": os.path.realpath(behavior_dir), "sequence_length": sequence_length},
    )
    return {
        "model_path": model_path,
        "chunks": int(len(X)),
        "counts_by_class": counts,
        "final_loss": history[-1]["loss"],
        "final_acc": history[-1]["acc"],
        "device": device.type,
        "history": history,
    }
