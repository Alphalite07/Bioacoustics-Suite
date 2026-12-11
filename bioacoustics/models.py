"""Neural architectures, user-driven feature matching, PCA projection, and behavioral inference."""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from torchvision import models, transforms

from .config import (
    BEHAVIOR_MODEL_PATH,
    ETHOGRAM_BADGES,
    ETHOGRAM_MAP,
    SEQUENCE_LENGTH,
    discover_vocal_classes,
    get_device,
    get_model_path_for_taxon,
)
from .taxa import TAXA_PROFILES, get_taxon_profile


class BehaviorLSTM(nn.Module):
    """2-layer LSTM mapping 30-frame 17-joint (34-D) skeletal sequences to behavioral states."""

    def __init__(self, input_size: int = 34, hidden_size: int = 64, num_classes: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=2, batch_first=True, dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image as a data URL base64 string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() in ("JPG", "JPEG") else "image/png"
    return f"data:{mime};base64,{b64}"


def _build_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


SUPPORTED_BACKBONES = (
    "resnet18",
    "convnext_tiny",
    "efficientnet_b0",
    "mobilenet_v3_large",
    "resnet50",
)


def build_image_backbone(
    backbone: str = "resnet18", num_classes: int = 2, pretrained: bool = True
) -> tuple[nn.Module, nn.Module]:
    """Build a torchvision classification model + pooled embedding extractor."""
    b = backbone if backbone in SUPPORTED_BACKBONES else "resnet18"
    n_cls = max(1, int(num_classes))

    def _load(factory: Any, weights_enum: Any) -> nn.Module:
        if pretrained:
            weights = weights_enum.DEFAULT
            cached_path = os.path.join(
                torch.hub.get_dir(), "checkpoints", os.path.basename(weights.url)
            )
            if not os.path.isfile(cached_path) and os.environ.get(
                "BIOSUITE_ALLOW_WEIGHT_DOWNLOAD"
            ) != "1":
                return factory(weights=None)
            try:
                return factory(weights=weights)
            except Exception:
                return factory(weights=None)
        return factory(weights=None)

    if b == "convnext_tiny":
        model = _load(models.convnext_tiny, models.ConvNeXt_Tiny_Weights)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_f, n_cls)
        extractor = nn.Sequential(model.features, model.avgpool, nn.Flatten(1))
    elif b == "efficientnet_b0":
        model = _load(models.efficientnet_b0, models.EfficientNet_B0_Weights)
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, n_cls)
        extractor = nn.Sequential(model.features, model.avgpool, nn.Flatten(1))
    elif b == "mobilenet_v3_large":
        model = _load(models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights)
        in_f = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_f, n_cls)
        extractor = nn.Sequential(model.features, model.avgpool, nn.Flatten(1))
    elif b == "resnet50":
        model = _load(models.resnet50, models.ResNet50_Weights)
        model.fc = nn.Linear(model.fc.in_features, n_cls)
        extractor = nn.Sequential(*list(model.children())[:-1], nn.Flatten(1))
    else:
        model = _load(models.resnet18, models.ResNet18_Weights)
        model.fc = nn.Linear(model.fc.in_features, n_cls)
        extractor = nn.Sequential(*list(model.children())[:-1], nn.Flatten(1))

    return model, extractor


class AcousticPredictor:
    """User-trained CNN classifier (ResNet-18 / ConvNeXt / EfficientNet / MobileNetV3) + embedding baseline matcher."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        classes: Optional[list[str]] = None,
        taxon_id: str = "universal",
        backbone: str = "resnet18",
        device: Optional[torch.device] = None,
    ):
        self.taxon_id = get_taxon_profile(taxon_id).id
        self.model_path = model_path or get_model_path_for_taxon(self.taxon_id)
        self.classes = classes if classes is not None else discover_vocal_classes(taxon_id=self.taxon_id)
        self.backbone = backbone if backbone in SUPPORTED_BACKBONES else "resnet18"
        self.device = device or get_device()
        self.transform = _build_transform()
        self.is_trained = False
        self.model: Optional[nn.Module] = None
        self.extractor: Optional[nn.Module] = None
        self.pool: dict[str, list[dict[str, Any]]] = {}
        self.reload()

    def reload(self) -> None:
        """Load trained weights if present, else ImageNet feature extractor."""
        if os.path.exists(self.model_path):
            raw_ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
            if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
                state = raw_ckpt["state_dict"]
                ckpt_classes = raw_ckpt.get("classes")
                if ckpt_classes:
                    self.classes = list(ckpt_classes)
                self.backbone = raw_ckpt.get("backbone", "resnet18")
            else:
                state = raw_ckpt
                fc_w = state.get("fc.weight")
                if fc_w is not None and fc_w.shape[0] != len(self.classes):
                    self.classes = [f"class_{i}" for i in range(int(fc_w.shape[0]))]

            model, extractor = build_image_backbone(
                self.backbone, num_classes=max(1, len(self.classes)), pretrained=False
            )
            model.load_state_dict(state)
            self.is_trained = True
        else:
            model, extractor = build_image_backbone(
                self.backbone, num_classes=max(1, len(self.classes)), pretrained=True
            )
            self.is_trained = False

        self.model = model.to(self.device).eval()
        self.extractor = extractor.to(self.device).eval()

    def prepare_tensor(self, pil_image: Image.Image) -> torch.Tensor:
        return self.transform(pil_image.convert("RGB")).unsqueeze(0).to(self.device)

    def extract_features(self, pil_image: Image.Image) -> np.ndarray:
        assert self.extractor is not None
        tensor = self.prepare_tensor(pil_image)
        with torch.no_grad():
            return self.extractor(tensor).detach().cpu().numpy().flatten()

    def load_baseline_pool(
        self,
        raw_images_dir: str = "raw_images",
        raw_audio_dir: str = "raw_audio",
        audio_to_spec_fn: Optional[Callable[[np.ndarray, int], Image.Image]] = None,
        taxon_id: Optional[str] = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Populate baseline feature vectors from user-uploaded raw_images/ and raw_audio/."""
        active_taxon = get_taxon_profile(taxon_id or self.taxon_id)
        pool: dict[str, list[dict[str, Any]]] = {}

        def _should_include(rel_parts: list[str], cls_name: str) -> bool:
            if active_taxon.id == "universal":
                return True
            if len(rel_parts) >= 2:
                return rel_parts[0].lower() == active_taxon.id
            return cls_name.lower() not in TAXA_PROFILES

        if os.path.exists(raw_images_dir):
            for root, _, files in os.walk(raw_images_dir):
                rel = os.path.relpath(root, raw_images_dir)
                if rel == ".":
                    continue
                rel_parts = rel.split(os.sep)
                cls_name = os.path.basename(root)
                if not _should_include(rel_parts, cls_name):
                    continue
                lbl = cls_name.upper()
                for file in sorted(files):
                    if file.lower().endswith((".jpg", ".jpeg", ".png")):
                        img_path = os.path.join(root, file)
                        try:
                            img = Image.open(img_path).convert("RGB")
                            feats = self.extract_features(img)
                            thumb = img.copy()
                            thumb.thumbnail((256, 256))
                            pool.setdefault(lbl, []).append(
                                {
                                    "name": file,
                                    "source": "image",
                                    "taxon": rel_parts[0] if len(rel_parts) >= 2 else "custom",
                                    "features": feats,
                                    "image": thumb,
                                    "image_b64": pil_to_base64(thumb),
                                }
                            )
                        except Exception:
                            continue

        if os.path.exists(raw_audio_dir) and audio_to_spec_fn is not None:
            import librosa

            for root, _, files in os.walk(raw_audio_dir):
                rel = os.path.relpath(root, raw_audio_dir)
                if rel == ".":
                    continue
                rel_parts = rel.split(os.sep)
                cls_name = os.path.basename(root)
                if not _should_include(rel_parts, cls_name):
                    continue
                lbl = cls_name.upper()
                for file in sorted(files):
                    if file.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                        wav_path = os.path.join(root, file)
                        try:
                            y, sr = librosa.load(wav_path, sr=None)
                            img = audio_to_spec_fn(y, int(sr))
                            feats = self.extract_features(img)
                            thumb = img.copy()
                            thumb.thumbnail((256, 256))
                            pool.setdefault(lbl, []).append(
                                {
                                    "name": file,
                                    "source": "audio",
                                    "taxon": rel_parts[0] if len(rel_parts) >= 2 else "custom",
                                    "features": feats,
                                    "image": thumb,
                                    "image_b64": pil_to_base64(thumb),
                                }
                            )
                        except Exception:
                            continue

        self.pool = pool
        return pool

    def predict_pil(self, pil_image: Image.Image) -> dict[str, Any]:
        """Run trained classifier, zero-shot baseline match, or unconfigured feature extraction."""
        assert self.model is not None and self.extractor is not None
        tensor = self.prepare_tensor(pil_image)

        with torch.no_grad():
            outputs = self.model(tensor)
            features = self.extractor(tensor).detach().cpu().numpy().flatten()

        best_match_label = "NONE"
        best_match_name = "None"
        min_dist = float("inf")
        best_match_b64 = None
        class_min_dists: dict[str, float] = {}

        for label, references in self.pool.items():
            for ref in references:
                dist = float(np.mean((features - ref["features"]) ** 2))
                if label not in class_min_dists or dist < class_min_dists[label]:
                    class_min_dists[label] = dist
                if dist < min_dist:
                    min_dist = dist
                    best_match_label = label
                    best_match_name = ref["name"]
                    best_match_b64 = ref.get("image_b64")

        if self.is_trained and len(self.classes) > 0:
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            prob_dict = {
                self.classes[i]: round(float(probs[i].item() * 100.0), 2)
                for i in range(len(self.classes))
            }
            pred_conf, pred_idx = torch.max(probs, 0)
            pred_label = self.classes[int(pred_idx.item())]
            pred_conf_pct = round(float(pred_conf.item() * 100.0), 2)
            inference_mode = "resnet18"
        elif class_min_dists:
            labels_sorted = sorted(class_min_dists.keys())
            logits = np.array([-class_min_dists[k] * 25.0 for k in labels_sorted], dtype=np.float64)
            logits -= np.max(logits)
            exp_l = np.exp(logits)
            soft = (exp_l / np.sum(exp_l)) * 100.0
            prob_dict = {labels_sorted[i].lower(): round(float(soft[i]), 2) for i in range(len(labels_sorted))}
            best_i = int(np.argmax(soft))
            pred_label = labels_sorted[best_i].lower()
            pred_conf_pct = round(float(soft[best_i]), 2)
            inference_mode = "zero_shot_baseline"
        else:
            prob_dict = {}
            pred_label = "unassigned"
            pred_conf_pct = 0.0
            inference_mode = "no_classes_configured"

        match_conf = (
            round(float(max(0.0, min(100.0, 100.0 - (min_dist * 1000.0)))), 2)
            if min_dist < float("inf")
            else 0.0
        )

        return {
            "pred_label": pred_label,
            "pred_conf": pred_conf_pct,
            "prob_dict": prob_dict,
            "match_label": best_match_label,
            "match_name": best_match_name,
            "match_conf": match_conf,
            "match_mse": None if min_dist == float("inf") else round(min_dist, 6),
            "match_image_b64": best_match_b64,
            "features": features.tolist(),
            "model_trained": self.is_trained,
            "inference_mode": inference_mode,
        }

    def compute_pca_galaxy(
        self, target_features: Optional[list[float] | np.ndarray] = None, label: str = "TARGET SOUND"
    ) -> dict[str, Any]:
        """Project baseline features (and optional target vector) into 3D PCA space."""
        features_list: list[np.ndarray] = []
        labels_list: list[str] = []
        names_list: list[str] = []
        is_target_list: list[bool] = []

        for cls_label, items in self.pool.items():
            for item in items:
                features_list.append(np.asarray(item["features"], dtype=np.float32))
                labels_list.append(cls_label)
                names_list.append(item["name"])
                is_target_list.append(False)

        if target_features is not None:
            features_list.append(np.asarray(target_features, dtype=np.float32))
            labels_list.append(label)
            names_list.append("Uploaded Sample")
            is_target_list.append(True)

        if len(features_list) < 3:
            return {
                "points": [],
                "explained_variance": [],
                "message": "Upload at least 3 baseline samples in Models & Data to render the 3D PCA embedding space.",
            }

        mat = np.vstack(features_list)
        n_comp = min(3, mat.shape[0], mat.shape[1])
        pca = PCA(n_components=n_comp)
        coords = pca.fit_transform(mat)
        if coords.shape[1] < 3:
            coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])), mode="constant")

        points = [
            {
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "z": round(float(coords[i, 2]), 4),
                "label": labels_list[i],
                "name": names_list[i],
                "is_target": is_target_list[i],
            }
            for i in range(len(labels_list))
        ]
        return {
            "points": points,
            "explained_variance": [round(float(v * 100), 1) for v in pca.explained_variance_ratio_],
            "message": None,
        }


def load_behavior_lstm(
    model_path: str = BEHAVIOR_MODEL_PATH, device: Optional[torch.device] = None
) -> Optional[BehaviorLSTM]:
    """Load trained BehaviorLSTM weights if available, else return None."""
    if not os.path.exists(model_path):
        return None
    dev = device or get_device()
    model = BehaviorLSTM()
    state = torch.load(model_path, map_location=dev, weights_only=True)
    model.load_state_dict(state)
    model.to(dev).eval()
    return model


def estimate_physics_ethogram(
    chunk_keypoints: np.ndarray,
    chunk_bboxes: Optional[np.ndarray] = None,
) -> tuple[int, dict[str, float], float]:
    """Heuristic physics-based behavioral estimator from keypoints and/or bounding boxes."""
    valid_frames = (
        chunk_keypoints[np.any(chunk_keypoints > 0, axis=(1, 2))]
        if len(chunk_keypoints)
        else np.empty((0, 17, 2))
    )
    centers = []
    aspects = []

    if len(valid_frames) >= 2:
        for kp in valid_frames:
            pts = kp[np.any(kp > 0, axis=1)]
            if len(pts) == 0:
                continue
            centers.append(np.mean(pts, axis=0))
            w = float(np.max(pts[:, 0]) - np.min(pts[:, 0])) + 1e-4
            h = float(np.max(pts[:, 1]) - np.min(pts[:, 1])) + 1e-4
            aspects.append(h / w)
    elif chunk_bboxes is not None and len(chunk_bboxes) > 0:
        valid_bb = chunk_bboxes[np.any(chunk_bboxes > 0, axis=1)]
        for bb in valid_bb:
            cx = float((bb[0] + bb[2]) * 0.5)
            cy = float((bb[1] + bb[3]) * 0.5)
            centers.append(np.array([cx, cy], dtype=np.float32))
            w = max(float(bb[2] - bb[0]), 1e-4)
            h = max(float(bb[3] - bb[1]), 1e-4)
            aspects.append(h / w)

    if len(centers) < 2:
        return 0, {"UPRIGHT": 25.0, "TRANSIT": 25.0, "PERCHED": 25.0, "RESTING": 25.0}, 0.0

    centers_arr = np.array(centers)
    velocities = np.linalg.norm(np.diff(centers_arr, axis=0), axis=1)
    mean_vel = float(np.mean(velocities))

    if chunk_bboxes is not None and len(chunk_bboxes) > 0:
        valid_bb = chunk_bboxes[np.any(chunk_bboxes > 0, axis=1)]
        if len(valid_bb) > 0:
            ws = np.maximum(valid_bb[:, 2] - valid_bb[:, 0], 1e-4)
            hs = np.maximum(valid_bb[:, 3] - valid_bb[:, 1], 1e-4)
            mean_aspect = float(np.mean(hs / ws))
        else:
            mean_aspect = float(np.mean(aspects))
    else:
        mean_aspect = float(np.mean(aspects))

    transit_score = min(1.0, mean_vel / 0.018)
    rest_score = max(0.0, min(1.0, (0.62 - mean_aspect) / 0.35)) * (1.0 - 0.6 * transit_score)
    perch_score = max(0.0, min(1.0, (mean_aspect - 0.95) / 0.45)) * (1.0 - 0.7 * transit_score)
    upright_score = max(
        0.15, (1.0 - transit_score) * (1.0 - 0.5 * rest_score) * (1.0 - 0.4 * perch_score)
    )

    raw = np.array([upright_score, transit_score, perch_score, rest_score], dtype=np.float64)
    probs = (raw / np.sum(raw)) * 100.0
    state_id = int(np.argmax(probs))
    prob_map = {
        "UPRIGHT": round(float(probs[0]), 1),
        "TRANSIT": round(float(probs[1]), 1),
        "PERCHED": round(float(probs[2]), 1),
        "RESTING": round(float(probs[3]), 1),
    }
    return state_id, prob_map, round(mean_vel, 5)


def predict_behavior_timeline(
    temporal_tensor: np.ndarray,
    bboxes: Optional[np.ndarray] = None,
    lstm_model: Optional[BehaviorLSTM] = None,
    device: Optional[torch.device] = None,
    seq_len: int = SEQUENCE_LENGTH,
    stride: int = 10,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Run sliding-window ethogram or locomotion classification across a trajectory."""
    n_frames = len(temporal_tensor) if len(temporal_tensor) > 0 else (len(bboxes) if bboxes is not None else 0)
    if n_frames == 0:
        return {
            "mode": "none",
            "dominant_state": None,
            "dominant_badge": "No detections",
            "timeline": [],
            "state_summary": {},
        }

    has_keypoints = len(temporal_tensor) > 0
    dev = device or get_device()
    mode = "lstm" if (lstm_model is not None and has_keypoints and n_frames >= seq_len) else "physics_heuristic"
    fps = fps if fps > 0 else 30.0

    timeline: list[dict[str, Any]] = []
    if n_frames < seq_len:
        kp_slice = temporal_tensor if has_keypoints else np.zeros((0, 17, 2), dtype=np.float32)
        state_id, prob_map, vel = estimate_physics_ethogram(kp_slice, bboxes)
        timeline.append(
            {
                "start_frame": 0,
                "end_frame": n_frames - 1,
                "start_sec": 0.0,
                "end_sec": round(n_frames / fps, 2),
                "state_id": state_id,
                "state_name": ETHOGRAM_MAP[state_id],
                "badge": ETHOGRAM_BADGES[state_id],
                "confidence": max(prob_map.values()),
                "probabilities": prob_map,
                "velocity": vel,
            }
        )
    else:
        starts = list(range(0, n_frames - seq_len + 1, max(1, stride)))
        if starts[-1] != n_frames - seq_len:
            starts.append(n_frames - seq_len)

        for start in starts:
            end = start + seq_len
            chunk = temporal_tensor[start:end] if has_keypoints else np.zeros((0, 17, 2), dtype=np.float32)
            bb_chunk = bboxes[start:end] if bboxes is not None else None
            _, _, vel = estimate_physics_ethogram(chunk, bb_chunk)

            if lstm_model is not None and has_keypoints:
                inp = torch.tensor(
                    chunk.reshape(1, seq_len, 34), dtype=torch.float32, device=dev
                )
                with torch.no_grad():
                    logits = lstm_model(inp)
                    probs = torch.nn.functional.softmax(logits[0], dim=0).cpu().numpy() * 100.0
                state_id = int(np.argmax(probs))
                prob_map = {
                    "UPRIGHT": round(float(probs[0]), 1),
                    "TRANSIT": round(float(probs[1]), 1),
                    "PERCHED": round(float(probs[2]), 1),
                    "RESTING": round(float(probs[3]), 1),
                }
            else:
                state_id, prob_map, vel = estimate_physics_ethogram(chunk, bb_chunk)

            timeline.append(
                {
                    "start_frame": start,
                    "end_frame": end - 1,
                    "start_sec": round(start / fps, 2),
                    "end_sec": round(end / fps, 2),
                    "state_id": state_id,
                    "state_name": ETHOGRAM_MAP[state_id],
                    "badge": ETHOGRAM_BADGES[state_id],
                    "confidence": round(float(max(prob_map.values())), 1),
                    "probabilities": prob_map,
                    "velocity": vel,
                }
            )

    counts: dict[str, int] = {"UPRIGHT": 0, "TRANSIT": 0, "PERCHED": 0, "RESTING": 0}
    label_lookup = {0: "UPRIGHT", 1: "TRANSIT", 2: "PERCHED", 3: "RESTING"}
    for item in timeline:
        counts[label_lookup[item["state_id"]]] += 1

    total_windows = max(1, len(timeline))
    state_summary = {
        k: round((v / total_windows) * 100.0, 1) for k, v in counts.items()
    }
    dom_id = max(range(4), key=lambda idx: counts[label_lookup[idx]])

    return {
        "mode": mode,
        "dominant_state_id": dom_id,
        "dominant_state": ETHOGRAM_MAP[dom_id],
        "dominant_badge": ETHOGRAM_BADGES[dom_id],
        "timeline": timeline,
        "state_summary": state_summary,
    }
