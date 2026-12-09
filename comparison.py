from __future__ import annotations
import numpy as np

FEEDBACK_JOINTS = {
    "Left shoulder": 5, "Right shoulder": 6,
    "Left elbow": 7, "Right elbow": 8,
    "Left wrist": 9, "Right wrist": 10,
    "Left hip": 11, "Right hip": 12,
    "Left knee": 13, "Right knee": 14,
    "Left ankle": 15, "Right ankle": 16,
}

def pose_distance(a, b):
    confidence = np.minimum(a[:, 2], b[:, 2])
    valid = confidence > 0.15
    if valid.sum() < 5:
        return 1.5
    distances = np.linalg.norm(a[valid, :2] - b[valid, :2], axis=1)
    return float(np.average(distances, weights=confidence[valid]))

def dtw_align(reference, performer, max_cells=1_500_000):
    n, m = len(reference), len(performer)
    if not n or not m:
        raise ValueError("One sequence contains no pose frames.")
    if n * m > max_cells:
        raise ValueError("DTW matrix is too large. Increase frame stride or use shorter clips.")
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = pose_distance(reference[i-1], performer[j-1])
            cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        move = int(np.argmin([cost[i-1,j-1], cost[i-1,j], cost[i,j-1]]))
        if move == 0: i, j = i-1, j-1
        elif move == 1: i -= 1
        else: j -= 1
    path.reverse()
    errors = [pose_distance(reference[i], performer[j]) for i, j in path]
    return path, float(np.mean(errors)), errors

def compare_tracks(reference, performer):
    path, mean_error, frame_errors = dtw_align(reference, performer)
    score = float(np.clip(100 * np.exp(-0.72 * mean_error), 0, 100))
    joint_errors = {}
    for name, idx in FEEDBACK_JOINTS.items():
        vals = []
        for ri, pi in path:
            r, p = reference[ri][idx], performer[pi][idx]
            if min(r[2], p[2]) > 0.2:
                vals.append(float(np.linalg.norm(r[:2] - p[:2])))
        if vals:
            joint_errors[name] = float(np.mean(vals))
    feedback = []
    for name, error in sorted(joint_errors.items(), key=lambda x: x[1], reverse=True)[:5]:
        if error > 0.65: msg = "substantial pose difference; review this movement"
        elif error > 0.35: msg = "noticeable difference; adjust this body position"
        else: msg = "relatively close to the reference"
        feedback.append(f"{name}: {msg}.")
    if not feedback:
        feedback = ["Not enough confident joint observations for detailed feedback."]
    return {"overall_score": round(score, 1), "mean_pose_distance": round(mean_error, 4),
            "joint_errors": joint_errors, "feedback": feedback,
            "path": path, "frame_errors": frame_errors}

def longest_track(tracks):
    if not tracks:
        raise ValueError("No sufficiently long person track detected. Try a clear full-body video.")
    return max(tracks.items(), key=lambda item: len(item[1]))
