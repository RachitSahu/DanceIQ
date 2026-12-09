from __future__ import annotations
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_NAME = "yolov8n-pose.pt"
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

def normalize_pose(points):
    """Return 17x3 keypoints centered at hip midpoint and scaled by torso length."""
    pts = np.asarray(points, dtype=np.float32)[:17, :3].copy()
    xy, conf = pts[:, :2], pts[:, 2]
    hips = [i for i in (11, 12) if conf[i] > 0.15]
    shoulders = [i for i in (5, 6) if conf[i] > 0.15]
    valid = np.where(conf > 0.15)[0]
    origin = np.mean(xy[hips], axis=0) if hips else (
        np.mean(xy[valid], axis=0) if len(valid) else np.zeros(2))
    if hips and shoulders:
        scale = np.linalg.norm(np.mean(xy[shoulders], axis=0) - origin)
    elif len(valid) > 1:
        scale = np.ptp(xy[valid, 1])
    else:
        scale = 1.0
    pts[:, :2] = (xy - origin) / max(float(scale), 1.0)
    return pts

def extract_pose_video(video_path, output_path, frame_stride=2, confidence=0.35,
                       max_frames=500, progress_callback=None, model_name=MODEL_NAME):
    """Track people, save annotated MP4, return track_id -> list of normalized poses."""
    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(5.0, fps / max(1, frame_stride)), (width, height))
    tracks, frame_idx, sampled = {}, 0, 0
    try:
        while sampled < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, frame_stride) == 0:
                result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                     conf=confidence, verbose=False)[0]
                writer.write(result.plot())
                if result.keypoints is not None and result.keypoints.data is not None:
                    kp = result.keypoints.data.cpu().numpy()
                    ids = None
                    if result.boxes is not None and result.boxes.id is not None:
                        ids = result.boxes.id.int().cpu().tolist()
                    for idx, person in enumerate(kp):
                        tid = int(ids[idx]) if ids and idx < len(ids) else idx
                        if person.shape[0] >= 17:
                            tracks.setdefault(tid, []).append(normalize_pose(person))
                sampled += 1
                if progress_callback:
                    denom = min(max_frames, max(1, (total + frame_stride - 1)//frame_stride))
                    progress_callback(min(1.0, sampled / denom))
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
    tracks = {k: v for k, v in tracks.items() if len(v) >= 5}
    meta = {"fps": fps, "width": width, "height": height, "total_frames": total,
            "sampled_frames": sampled, "track_count": len(tracks),
            "duration_seconds": total / fps if total and fps else 0}
    return tracks, meta
