from __future__ import annotations
import numpy as np

# COCO indices: shoulder, elbow, wrist; hip, knee, ankle.
ANGLE_TRIPLETS = {
    "left_elbow": (5, 7, 9), "right_elbow": (6, 8, 10),
    "left_shoulder": (7, 5, 11), "right_shoulder": (8, 6, 12),
    "left_knee": (11, 13, 15), "right_knee": (12, 14, 16),
}

def joint_angle(a, b, c):
    """Angle ABC in degrees. Inputs are 2D points."""
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return np.nan
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))

def pose_angles(pose):
    """Calculate selected joint angles from one normalized 17x3 pose."""
    values = {}
    for name, (a, b, c) in ANGLE_TRIPLETS.items():
        if min(pose[a, 2], pose[b, 2], pose[c, 2]) < 0.2:
            values[name] = np.nan
        else:
            values[name] = joint_angle(pose[a, :2], pose[b, :2], pose[c, :2])
    return values

def sequence_angle_features(sequence):
    return [pose_angles(pose) for pose in sequence]
