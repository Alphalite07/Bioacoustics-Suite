"""Universal ML engine: Dolphin/Wildlife Photo ID, HuggingFace & ZIP dataset ingestion, and Tabular Behavior/Signal ML."""

from __future__ import annotations

import copy
import io
import json
import os
import re
import zipfile
from typing import Any, Callable, Optional

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torchvision import datasets, models, transforms

from .audio import audio_to_pil_spectrogram
from .config import MODELS_DIR, get_device
from .dataset import compile_image_dataset
from .models import pil_to_base64
from .taxa import get_taxon_profile

RAW_PHOTOS_DIR = "raw_photos"
TABULAR_DATA_DIR = "tabular_data"
VISUAL_MODEL_PATH = os.path.join(MODELS_DIR, "visual_classifier.pth")
TABULAR_MODEL_PATH = os.path.join(MODELS_DIR, "tabular_classifier.joblib")


def _safe_label(val: Any) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(val or "unlabeled").strip().lower()).strip("_")
    return cleaned or "unlabeled"


def discover_visual_classes(raw_photos_dir: str = RAW_PHOTOS_DIR) -> dict[str, int]:
    """Discover user-created photo/image classification folders and file counts."""
    counts: dict[str, int] = {}
    if not os.path.isdir(raw_photos_dir):
        return counts
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    for entry in sorted(os.listdir(raw_photos_dir)):
        full = os.path.join(raw_photos_dir, entry)
        if os.path.isdir(full):
            n = sum(1 for f in os.listdir(full) if f.lower().endswith(exts))
            counts[entry.lower()] = n
    return counts


class VisualPredictor:
    """User-trained ResNet-18 photo/image classifier + 512-D similarity matcher (dolphin fins, species ID, etc.)."""

    def __init__(
        self,
        model_path: str = VISUAL_MODEL_PATH,
        raw_photos_dir: str = RAW_PHOTOS_DIR,
        device: Optional[torch.device] = None,
    ):
        self.model_path = model_path
        self.raw_photos_dir = raw_photos_dir
        self.device = device or get_device()
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.classes: list[str] = sorted(discover_visual_classes(raw_photos_dir).keys())
        self.is_trained = False
        self.model: Optional[nn.Module] = None
        self.extractor: Optional[nn.Module] = None
        self.pool: dict[str, list[dict[str, Any]]] = {}
        self.reload()
        self.load_pool()

    def reload(self) -> None:
        if os.path.exists(self.model_path):
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
            state = ckpt["state_dict"]
            self.classes = list(ckpt.get("classes", self.classes))
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, max(1, len(self.classes)))
            model.load_state_dict(state)
            self.is_trained = True
        else:
            try:
                model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception:
                model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, max(1, len(self.classes)))
            self.is_trained = False

        model = model.to(self.device).eval()
        self.model = model
        self.extractor = nn.Sequential(*list(model.children())[:-1]).to(self.device).eval()

    def extract_features(self, img: Image.Image) -> np.ndarray:
        assert self.extractor is not None
        t = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.extractor(t).detach().cpu().numpy().flatten()

    def load_pool(self) -> dict[str, list[dict[str, Any]]]:
        pool: dict[str, list[dict[str, Any]]] = {}
        if os.path.isdir(self.raw_photos_dir):
            exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            for cls_name in sorted(os.listdir(self.raw_photos_dir)):
                cdir = os.path.join(self.raw_photos_dir, cls_name)
                if not os.path.isdir(cdir):
                    continue
                lbl = cls_name.upper()
                for fn in sorted(os.listdir(cdir)):
                    if not fn.lower().endswith(exts):
                        continue
                    p = os.path.join(cdir, fn)
                    try:
                        img = Image.open(p).convert("RGB")
                        feats = self.extract_features(img)
                        thumb = img.copy()
                        thumb.thumbnail((256, 256))
                        pool.setdefault(lbl, []).append(
                            {"name": fn, "features": feats, "image": thumb}
                        )
                    except Exception:
                        continue
        self.pool = pool
        return pool

    def predict_pil(self, img: Image.Image) -> dict[str, Any]:
        assert self.model is not None
        rgb = img.convert("RGB")
        feats = self.extract_features(rgb)

        best_label = "UNKNOWN"
        best_name = "None"
        best_score = 0.0
        best_img_b64: Optional[str] = None
        class_scores: dict[str, float] = {}

        if self.pool:
            best_mse = float("inf")
            for lbl, items in self.pool.items():
                dists = [float(np.mean((feats - it["features"]) ** 2)) for it in items]
                if not dists:
                    continue
                min_d = min(dists)
                class_scores[lbl.lower()] = 1.0 / (1.0 + min_d)
                for it, d in zip(items, dists):
                    if d < best_mse:
                        best_mse = d
                        best_label = lbl
                        best_name = it["name"]
                        best_score = round(100.0 / (1.0 + best_mse), 1)
                        best_img_b64 = pil_to_base64(it["image"])

        if not self.classes and not class_scores:
            return {
                "pred_label": "unconfigured",
                "pred_conf": 0.0,
                "prob_dict": {},
                "match_label": "NONE",
                "match_name": "No reference photos uploaded",
                "match_conf": 0.0,
                "match_image_b64": None,
                "inference_mode": "no_classes_configured",
            }

        if self.is_trained and self.classes:
            t = self.transform(rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(t), dim=1).cpu().numpy()[0]
            prob_dict = {
                cls_name: round(float(probs[i]) * 100.0, 2)
                for i, cls_name in enumerate(self.classes)
            }
            top_idx = int(np.argmax(probs))
            pred_label = self.classes[top_idx]
            pred_conf = round(float(probs[top_idx]) * 100.0, 1)
            mode = "resnet18_visual"
        else:
            total = sum(class_scores.values()) + 1e-12
            prob_dict = {k: round((v / total) * 100.0, 2) for k, v in class_scores.items()}
            pred_label = best_label.lower() if best_label != "UNKNOWN" else "unconfigured"
            pred_conf = best_score
            mode = "zero_shot_visual"

        return {
            "pred_label": pred_label,
            "pred_conf": pred_conf,
            "prob_dict": prob_dict,
            "match_label": best_label,
            "match_name": best_name,
            "match_conf": best_score,
            "match_image_b64": best_img_b64,
            "inference_mode": mode,
        }


def train_visual_model(
    raw_photos_dir: str = RAW_PHOTOS_DIR,
    data_dir: str = "dataset_visual",
    model_path: str = VISUAL_MODEL_PATH,
    epochs: int = 10,
    lr: float = 5e-4,
    val_ratio: float = 0.2,
    batch_size: int = 8,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Train a ResNet-18 classifier on user-uploaded photos (dolphin fins, species, behaviors, etc.)."""
    comp = compile_image_dataset(
        raw_dir=raw_photos_dir,
        base_out_dir=data_dir,
        taxon_id="universal",
        val_ratio=val_ratio,
    )
    if not comp["success"]:
        raise ValueError(comp["message"])

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    tf_train = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.25, contrast=0.25),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tf_val = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    image_datasets: dict[str, datasets.ImageFolder] = {
        "train": datasets.ImageFolder(train_dir, tf_train)
    }
    if os.path.isdir(val_dir) and any(
        os.scandir(os.path.join(val_dir, d))
        for d in os.listdir(val_dir)
        if os.path.isdir(os.path.join(val_dir, d))
    ):
        image_datasets["val"] = datasets.ImageFolder(val_dir, tf_val)

    dataloaders = {
        k: torch.utils.data.DataLoader(v, batch_size=batch_size, shuffle=(k == "train"))
        for k, v in image_datasets.items()
    }
    sizes = {k: len(v) for k, v in image_datasets.items()}
    class_names = image_datasets["train"].classes

    device = get_device()
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    has_val = "val" in dataloaders and sizes.get("val", 0) > 0
    best_wts = copy.deepcopy(model.state_dict())
    best_val_acc = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(epochs):
        metrics: dict[str, Any] = {"epoch": epoch + 1, "total_epochs": epochs}
        for phase in (["train", "val"] if has_val else ["train"]):
            model.train() if phase == "train" else model.eval()
            r_loss = 0.0
            r_corr = 0
            for x, y in dataloaders[phase]:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    out = model(x)
                    _, preds = torch.max(out, 1)
                    loss = criterion(out, y)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                r_loss += float(loss.item()) * x.size(0)
                r_corr += int(torch.sum(preds == y.data).item())
            e_loss = r_loss / max(1, sizes[phase])
            e_acc = r_corr / max(1, sizes[phase])
            metrics[f"{phase}_loss"] = round(e_loss, 4)
            metrics[f"{phase}_acc"] = round(e_acc, 4)
            if phase == "val" and e_acc >= best_val_acc:
                best_val_acc = e_acc
                best_wts = copy.deepcopy(model.state_dict())
        if not has_val:
            best_wts = copy.deepcopy(model.state_dict())
        history.append(metrics)
        if progress_cb:
            progress_cb(metrics)

    model.load_state_dict(best_wts)
    eval_split = "val" if has_val else "train"
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    model.eval()
    with torch.no_grad():
        for x, y in dataloaders[eval_split]:
            x, y = x.to(device), y.to(device)
            _, preds = torch.max(model(x), 1)
            for t_i, p_i in zip(y.cpu().tolist(), preds.cpu().tolist()):
                cm[int(t_i), int(p_i)] += 1

    per_class = []
    f1s = []
    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(np.sum(cm[:, idx]) - tp)
        fn = int(np.sum(cm[idx, :]) - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append(
            {"class": cname, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}
        )

    evaluation = {
        "split": eval_split,
        "classes": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 3),
    }

    torch.save({"state_dict": model.state_dict(), "classes": class_names, "evaluation": evaluation}, model_path)
    return {
        "model_path": model_path,
        "classes": class_names,
        "dataset_sizes": sizes,
        "best_val_acc": round(best_val_acc, 4) if has_val else None,
        "history": history,
        "evaluation": evaluation,
    }


def _detect_label_col(sample: dict[str, Any], preferred: str = "") -> Optional[str]:
    if preferred and preferred in sample:
        return preferred
    for cand in ("label", "labels", "species", "class", "category", "behavior", "call_type", "ebird_code", "target"):
        if cand in sample:
            return cand
    return None


def _resolve_label_name(item: dict[str, Any], label_col: Optional[str], features: Any = None) -> str:
    if not label_col or label_col not in item:
        return "unlabeled"
    raw = item[label_col]
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if isinstance(raw, int) and features is not None and label_col in features:
        feat = features[label_col]
        if hasattr(feat, "int2str"):
            try:
                return _safe_label(feat.int2str(raw))
            except Exception:
                pass
    return _safe_label(raw)


def ingest_huggingface_dataset(
    dataset_id: str,
    config_name: Optional[str] = None,
    split: str = "train",
    label_col: str = "",
    taxon_id: str = "universal",
    max_samples: int = 100,
    target_modality: str = "auto",
    raw_images_dir: str = "raw_images",
    raw_audio_dir: str = "raw_audio",
    raw_photos_dir: str = RAW_PHOTOS_DIR,
    tabular_dir: str = TABULAR_DATA_DIR,
) -> dict[str, Any]:
    """
    Stream and ingest any HuggingFace dataset (Audio, Image/Dolphin Pics, or Tabular/Behavior)
    into the suite's training directories without needing the full dataset on disk.
    """
    from datasets import load_dataset

    tid = get_taxon_profile(taxon_id).id
    kwargs: dict[str, Any] = {"split": split}
    if config_name and config_name.strip():
        kwargs["name"] = config_name.strip()

    try:
        ds = load_dataset(dataset_id.strip(), streaming=True, **kwargs)
    except Exception:
        ds = load_dataset(dataset_id.strip(), streaming=False, **kwargs)

    ds_features = getattr(ds, "features", None)
    ingested = 0
    modality_used = target_modality
    classes_seen: dict[str, int] = {}
    tabular_rows: list[dict[str, Any]] = []

    for idx, item in enumerate(ds):
        if idx >= max(1, int(max_samples)):
            break

        eff_label_col = _detect_label_col(item, label_col.strip())
        lbl = _resolve_label_name(item, eff_label_col, ds_features)

        if modality_used == "auto":
            if any(
                k in item and isinstance(item[k], dict) and "array" in item[k]
                for k in item
            ):
                modality_used = "audio"
            elif any(
                k in item and isinstance(item[k], Image.Image)
                for k in item
            ):
                modality_used = "image"
            else:
                modality_used = "tabular"

        if modality_used == "audio":
            audio_obj = next(
                (item[k] for k in item if isinstance(item[k], dict) and "array" in item[k]),
                None,
            )
            if audio_obj is None:
                continue
            y = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj["sampling_rate"])
            sub_parts = [lbl] if tid == "universal" else [tid, lbl]
            img_dir = os.path.join(raw_images_dir, *sub_parts)
            aud_dir = os.path.join(raw_audio_dir, *sub_parts)
            os.makedirs(img_dir, exist_ok=True)
            os.makedirs(aud_dir, exist_ok=True)
            stem = f"hf_{_safe_label(dataset_id)}_{idx:05d}"
            audio_to_pil_spectrogram(y, sr, cmap="gray", taxon_id=tid).save(
                os.path.join(img_dir, f"{stem}.png")
            )
            sf.write(os.path.join(aud_dir, f"{stem}.wav"), y, sr)
            classes_seen[lbl] = classes_seen.get(lbl, 0) + 1
            ingested += 1
        elif modality_used == "image":
            pil_img = next(
                (item[k] for k in item if isinstance(item[k], Image.Image)),
                None,
            )
            if pil_img is None:
                continue
            out_dir = os.path.join(raw_photos_dir, lbl)
            os.makedirs(out_dir, exist_ok=True)
            pil_img.convert("RGB").save(
                os.path.join(out_dir, f"hf_{_safe_label(dataset_id)}_{idx:05d}.png")
            )
            classes_seen[lbl] = classes_seen.get(lbl, 0) + 1
            ingested += 1
        else:
            clean_row = {}
            for k, v in item.items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    clean_row[k] = v
            if eff_label_col and eff_label_col in clean_row:
                clean_row[eff_label_col] = lbl
            tabular_rows.append(clean_row)
            classes_seen[lbl] = classes_seen.get(lbl, 0) + 1
            ingested += 1

    saved_csv = None
    if modality_used == "tabular" and tabular_rows:
        os.makedirs(tabular_dir, exist_ok=True)
        saved_csv = os.path.join(tabular_dir, f"hf_{_safe_label(dataset_id)}.csv")
        pd.DataFrame(tabular_rows).to_csv(saved_csv, index=False)

    return {
        "dataset_id": dataset_id,
        "modality": modality_used,
        "ingested_count": ingested,
        "classes": classes_seen,
        "saved_csv": saved_csv,
        "taxon": tid,
    }


def ingest_zip_dataset(
    zip_bytes: bytes,
    target_modality: str = "auto",
    taxon_id: str = "universal",
    raw_images_dir: str = "raw_images",
    raw_audio_dir: str = "raw_audio",
    raw_photos_dir: str = RAW_PHOTOS_DIR,
    tabular_dir: str = TABULAR_DATA_DIR,
) -> dict[str, Any]:
    """
    Extract a labeled .zip archive (<class_name>/<file>) into photo, audio, or tabular training directories.
    """
    tid = get_taxon_profile(taxon_id).id
    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    aud_exts = (".wav", ".flac", ".ogg", ".mp3")
    counts: dict[str, int] = {}
    csv_files: list[str] = []
    ingested = 0

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = [p for p in info.filename.replace("\\", "/").split("/") if p and not p.startswith("__MACOSX")]
            if not parts:
                continue
            fname = os.path.basename(parts[-1])
            ext = os.path.splitext(fname)[1].lower()
            cls_name = _safe_label(parts[-2] if len(parts) >= 2 else "unlabeled")
            raw = zf.read(info.filename)

            if ext in aud_exts and target_modality in ("auto", "audio"):
                y, sr = librosa.load(io.BytesIO(raw), sr=None)
                sub_parts = [cls_name] if tid == "universal" else [tid, cls_name]
                aud_dir = os.path.join(raw_audio_dir, *sub_parts)
                img_dir = os.path.join(raw_images_dir, *sub_parts)
                os.makedirs(aud_dir, exist_ok=True)
                os.makedirs(img_dir, exist_ok=True)
                with open(os.path.join(aud_dir, fname), "wb") as f:
                    f.write(raw)
                audio_to_pil_spectrogram(y, int(sr), cmap="gray", taxon_id=tid).save(
                    os.path.join(img_dir, os.path.splitext(fname)[0] + ".png")
                )
                counts[cls_name] = counts.get(cls_name, 0) + 1
                ingested += 1
            elif ext in img_exts:
                if target_modality == "audio":
                    sub_parts = [cls_name] if tid == "universal" else [tid, cls_name]
                    out_dir = os.path.join(raw_images_dir, *sub_parts)
                else:
                    out_dir = os.path.join(raw_photos_dir, cls_name)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, fname), "wb") as f:
                    f.write(raw)
                counts[cls_name] = counts.get(cls_name, 0) + 1
                ingested += 1
            elif ext == ".csv":
                os.makedirs(tabular_dir, exist_ok=True)
                out_csv = os.path.join(tabular_dir, fname)
                with open(out_csv, "wb") as f:
                    f.write(raw)
                csv_files.append(out_csv)
                ingested += 1

    return {
        "ingested_count": ingested,
        "classes": counts,
        "csv_files": csv_files,
        "taxon": tid,
    }


def train_tabular_model(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    algorithm: str = "random_forest",
    model_path: str = TABULAR_MODEL_PATH,
    val_ratio: float = 0.25,
) -> dict[str, Any]:
    """
    Train a general-purpose classifier on ANY CSV/tabular dataset (behaviors, Praat features,
    sensor tags, Raven/click/whistle tables) with automatic preprocessing & evaluation.
    """
    if df.empty or len(df.columns) < 2:
        raise ValueError("Tabular dataset needs at least 2 columns (features + target).")

    # Pick target column cleanly
    eff_target = target_col if target_col and target_col in df.columns else None
    if eff_target is None:
        for cand in ("label", "behavior", "species", "class", "Type", "Sweep_Shape", "Pred_Class", "prediction", "hnr_class"):
            if cand in df.columns:
                eff_target = cand
                break
        if eff_target is None:
            eff_target = str(df.columns[-1])

    clean_df = df.dropna(subset=[eff_target]).copy()
    if len(clean_df) < 6:
        raise ValueError("Need at least 6 labeled rows to train a tabular classifier.")

    y_series = clean_df[eff_target].astype(str)
    drop_cols = {eff_target, "ID", "id", "file", "filename", "Matched_File", "best_match", "created_at"}
    feature_cols = [c for c in clean_df.columns if c not in drop_cols]
    if not feature_cols:
        feature_cols = [c for c in clean_df.columns if c != eff_target]

    X = clean_df[feature_cols]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    transformers = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)
        )
    if cat_cols:
        transformers.append(
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
        )

    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    if algorithm == "gradient_boosting":
        clf = HistGradientBoostingClassifier(max_iter=120, random_state=42)
    elif algorithm == "logistic":
        clf = LogisticRegression(max_iter=500, random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=150, random_state=42)

    pipe = Pipeline([("pre", pre), ("clf", clf)])

    vc = y_series.value_counts()
    can_stratify = len(vc) >= 2 and int(vc.min()) >= 2 and len(clean_df) >= 10
    if can_stratify:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y_series, test_size=val_ratio, random_state=42, stratify=y_series
        )
    else:
        X_tr, X_val, y_tr, y_val = X, X, y_series, y_series

    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_val)
    classes = sorted(y_series.unique().tolist())
    cls_to_i = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t_lbl, p_lbl in zip(y_val, preds):
        cm[cls_to_i[str(t_lbl)], cls_to_i[str(p_lbl)]] += 1

    per_class = []
    f1s = []
    for idx, cname in enumerate(classes):
        tp = int(cm[idx, idx])
        fp = int(np.sum(cm[:, idx]) - tp)
        fn = int(np.sum(cm[idx, :]) - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append(
            {"class": cname, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}
        )

    val_acc = float(np.mean(np.asarray(preds) == np.asarray(y_val)))

    # Top feature importances if RandomForest
    feat_imp: list[dict[str, Any]] = []
    if hasattr(clf, "feature_importances_"):
        try:
            names = pre.get_feature_names_out()
            imps = clf.feature_importances_
            pairs = sorted(zip(names, imps), key=lambda x: -x[1])[:12]
            feat_imp = [{"feature": str(n).split("__", 1)[-1], "importance": round(float(v), 4)} for n, v in pairs]
        except Exception:
            pass

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    bundle = {
        "pipeline": pipe,
        "target_col": eff_target,
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "classes": classes,
        "algorithm": algorithm,
    }
    joblib.dump(bundle, model_path)

    return {
        "model_path": model_path,
        "target_col": eff_target,
        "feature_cols": feature_cols,
        "classes": classes,
        "rows_trained": int(len(X_tr)),
        "rows_evaluated": int(len(X_val)),
        "val_acc": round(val_acc, 4),
        "feature_importances": feat_imp,
        "evaluation": {
            "split": "val" if can_stratify else "train",
            "classes": classes,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
            "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 3),
        },
    }


def predict_tabular_df(
    df: pd.DataFrame, model_path: str = TABULAR_MODEL_PATH
) -> dict[str, Any]:
    """Run predictions on a DataFrame using the saved tabular behavior/acoustic classifier."""
    if not os.path.exists(model_path):
        raise FileNotFoundError("No trained tabular classifier found yet. Train one first.")

    bundle = joblib.load(model_path)
    pipe = bundle["pipeline"]
    feature_cols: list[str] = bundle["feature_cols"]

    aligned = pd.DataFrame(index=df.index)
    for col in feature_cols:
        aligned[col] = df[col] if col in df.columns else np.nan

    preds = pipe.predict(aligned)
    probs = pipe.predict_proba(aligned) if hasattr(pipe, "predict_proba") else None

    rows: list[dict[str, Any]] = []
    for idx in range(len(aligned)):
        conf = round(float(np.max(probs[idx])) * 100.0, 1) if probs is not None else 100.0
        rows.append(
            {
                "row": idx + 1,
                "predicted": str(preds[idx]),
                "confidence": conf,
            }
        )

    return {
        "target_col": bundle["target_col"],
        "classes": bundle["classes"],
        "count": len(rows),
        "predictions": rows[:200],
    }
