"""Multi-species kinematic & spatial trajectory tracking (YOLO Pose / Detection + ByteTrack)."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch

from .config import BEHAVIOR_MODEL_PATH, DEFAULT_VISION_MODEL, MODELS_DIR
from .models import load_behavior_lstm, predict_behavior_timeline


def list_available_vision_models() -> list[dict[str, Any]]:
    """Discover uploaded .pt YOLO weights in models/ plus general multi-species COCO detector."""
    models_found: list[dict[str, Any]] = [
        {
            "id": DEFAULT_VISION_MODEL,
            "label": "yolov8n.pt (General Wildlife / Birds / Mammals Detector)",
            "path": DEFAULT_VISION_MODEL,
            "local": os.path.exists(DEFAULT_VISION_MODEL),
            "is_pose": False,
        }
    ]
    seen: set[str] = {DEFAULT_VISION_MODEL}

    if os.path.isdir(MODELS_DIR):
        for fname in sorted(os.listdir(MODELS_DIR)):
            if fname.lower().endswith(".pt"):
                path = os.path.join(MODELS_DIR, fname)
                if path in seen:
                    continue
                seen.add(path)
                is_pose = "pose" in fname.lower()
                models_found.append(
                    {
                        "id": path,
                        "label": f"{fname} ({'Custom Pose' if is_pose else 'Custom Detector'})",
                        "path": path,
                        "local": True,
                        "is_pose": is_pose,
                    }
                )

    return models_found


def _remux_to_h264(raw_path: str, out_path: str) -> str:
    """Transcode OpenCV video to browser-compatible H.264 MP4 when ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        if raw_path != out_path:
            shutil.move(raw_path, out_path)
        return out_path

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            raw_path,
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out_path,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        if raw_path != out_path and os.path.exists(raw_path):
            os.remove(raw_path)
        return out_path

    if raw_path != out_path and os.path.exists(raw_path):
        shutil.move(raw_path, out_path)
    return out_path


def summarize_spatial_trajectory(
    trajectory: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute locomotion speed, path length, and activity breakdown from 2D trajectory centers."""
    if len(trajectory) < 2:
        return {
            "total_displacement": 0.0,
            "mean_speed_per_sec": 0.0,
            "peak_speed_per_sec": 0.0,
            "detected_classes": {},
            "locomotion_summary": {"STATIONARY": 100.0, "CRUISING": 0.0, "FAST_TRANSIT": 0.0},
        }

    speeds: list[float] = []
    class_counts: dict[str, int] = {}
    loc_counts = {"STATIONARY": 0, "CRUISING": 0, "FAST_TRANSIT": 0}
    total_dist = 0.0

    for idx, pt in enumerate(trajectory):
        lbl = str(pt.get("label", "target"))
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
        if idx == 0:
            continue
        prev = trajectory[idx - 1]
        dt = max(1e-3, float(pt["sec"] - prev["sec"]))
        dist = float(np.hypot(pt["cx"] - prev["cx"], pt["cy"] - prev["cy"]))
        total_dist += dist
        spd = dist / dt
        speeds.append(spd)
        if spd < 0.03:
            loc_counts["STATIONARY"] += 1
        elif spd < 0.18:
            loc_counts["CRUISING"] += 1
        else:
            loc_counts["FAST_TRANSIT"] += 1

    total_steps = max(1, sum(loc_counts.values()))
    return {
        "total_displacement": round(total_dist, 4),
        "mean_speed_per_sec": round(float(np.mean(speeds)) if speeds else 0.0, 4),
        "peak_speed_per_sec": round(float(np.max(speeds)) if speeds else 0.0, 4),
        "detected_classes": class_counts,
        "locomotion_summary": {
            k: round((v / total_steps) * 100.0, 1) for k, v in loc_counts.items()
        },
    }


def analyze_video_kinematics(
    video_path: str,
    output_video_path: str,
    output_npy_path: str,
    pose_model_path: str = DEFAULT_VISION_MODEL,
    behavior_model_path: str = BEHAVIOR_MODEL_PATH,
    conf: float = 0.5,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Any]:
    """Run YOLO Pose or Multi-Species Detection + ByteTrack + Spatial/Ethogram inference."""
    if pose_model_path != DEFAULT_VISION_MODEL and not os.path.exists(pose_model_path):
        raise FileNotFoundError(f"Vision model weights not found: '{pose_model_path}'")

    from ultralytics import YOLO

    if progress_cb:
        progress_cb(f"Loading vision weights ({os.path.basename(pose_model_path)})...", 0.1)

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    yolo_model = YOLO(pose_model_path)
    yolo_device: Any = 0 if torch.cuda.is_available() else "cpu"
    model_task = getattr(yolo_model, "task", "detect")
    names_map = getattr(yolo_model, "names", {}) or {}

    if progress_cb:
        progress_cb(f"Running ByteTrack ({model_task}) inference...", 0.25)

    results = yolo_model.track(
        source=video_path,
        tracker="bytetrack.yaml",
        conf=conf,
        device=yolo_device,
        stream=True,
        verbose=False,
    )

    os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)
    raw_mp4 = output_video_path + ".raw.mp4"
    writer = cv2.VideoWriter(
        raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 30.0, (width, height)
    )

    temporal_buffer: list[np.ndarray] = []
    bbox_buffer: list[np.ndarray] = []
    trajectory: list[dict[str, Any]] = []
    track_ids_seen: set[int] = set()
    frame_count = 0

    try:
        for idx, r in enumerate(results):
            frame_count += 1
            annotated = r.plot()
            writer.write(annotated)

            if r.boxes is not None and len(r.boxes) > 0:
                tid = None
                if r.boxes.id is not None:
                    ids = r.boxes.id.int().cpu().tolist()
                    for val in ids:
                        track_ids_seen.add(int(val))
                    tid = int(ids[0])
                cls_idx = int(r.boxes.cls[0].item()) if r.boxes.cls is not None else 0
                cls_label = str(names_map.get(cls_idx, f"class_{cls_idx}"))
                xyxyn = r.boxes.xyxyn[0].cpu().numpy().astype(np.float32)
                bbox_buffer.append(xyxyn)
                trajectory.append(
                    {
                        "frame": idx,
                        "sec": round(float(idx / max(1.0, fps)), 3),
                        "cx": round(float((xyxyn[0] + xyxyn[2]) * 0.5), 4),
                        "cy": round(float(1.0 - (xyxyn[1] + xyxyn[3]) * 0.5), 4),
                        "label": cls_label,
                        "track_id": tid,
                    }
                )
            else:
                bbox_buffer.append(np.zeros(4, dtype=np.float32))

            if r.keypoints is not None and len(r.keypoints.xyn) > 0:
                kp = r.keypoints.xyn[0].cpu().numpy()
                if kp.shape == (17, 2):
                    temporal_buffer.append(kp.astype(np.float32))

            if progress_cb and total_frames > 0 and idx % 10 == 0:
                frac = min(0.8, 0.25 + 0.55 * (idx / total_frames))
                progress_cb(f"Tracking frame {idx + 1}/{total_frames}...", frac)
    finally:
        writer.release()

    if progress_cb:
        progress_cb("Encoding browser-ready annotated video...", 0.85)
    final_video = _remux_to_h264(raw_mp4, output_video_path)

    temporal_tensor = (
        np.array(temporal_buffer, dtype=np.float32)
        if temporal_buffer
        else np.zeros((0, 17, 2), dtype=np.float32)
    )
    bbox_tensor = (
        np.array(bbox_buffer, dtype=np.float32)
        if bbox_buffer
        else np.zeros((0, 4), dtype=np.float32)
    )

    os.makedirs(os.path.dirname(output_npy_path) or ".", exist_ok=True)
    # Save skeletal keypoints if pose model produced them, otherwise save bbox trajectory array
    np.save(
        output_npy_path,
        temporal_tensor if len(temporal_tensor) > 0 else bbox_tensor,
    )

    if progress_cb:
        progress_cb("Computing temporal behavior & trajectory telemetry...", 0.93)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm_model = (
        load_behavior_lstm(behavior_model_path, device=device)
        if len(temporal_tensor) > 0
        else None
    )
    behavior_result = predict_behavior_timeline(
        temporal_tensor=temporal_tensor,
        bboxes=bbox_tensor,
        lstm_model=lstm_model,
        device=device,
        fps=fps,
    )
    spatial_summary = summarize_spatial_trajectory(trajectory)

    if progress_cb:
        progress_cb("Kinematic scan complete.", 1.0)

    return {
        "model_used": os.path.basename(pose_model_path),
        "model_task": model_task,
        "frames_analyzed": frame_count,
        "skeletal_frames_harvested": int(len(temporal_tensor)),
        "detection_frames_harvested": int(len(trajectory)),
        "fps": round(fps, 2),
        "unique_track_ids": sorted(track_ids_seen),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "video_path": final_video,
        "npy_path": output_npy_path,
        "behavior": behavior_result,
        "trajectory": trajectory,
        "spatial_summary": spatial_summary,
    }
