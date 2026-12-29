"""Body features (report, Landmark Preprocessing and Joint Angle Estimation)."""
import numpy as np

NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28
L_FOOT, R_FOOT = 31, 32

# Joint name -> landmarks A, B, C. The angle is measured at B.
JOINTS = {
    "left_elbow": (L_SHOULDER, L_ELBOW, L_WRIST), "right_elbow": (R_SHOULDER, R_ELBOW, R_WRIST),
    "left_shoulder": (L_ELBOW, L_SHOULDER, L_HIP), "right_shoulder": (R_ELBOW, R_SHOULDER, R_HIP),
    "left_hip": (L_SHOULDER, L_HIP, L_KNEE), "right_hip": (R_SHOULDER, R_HIP, R_KNEE),
    "left_knee": (L_HIP, L_KNEE, L_ANKLE), "right_knee": (R_HIP, R_KNEE, R_ANKLE),
    "left_ankle": (L_KNEE, L_ANKLE, L_FOOT), "right_ankle": (R_KNEE, R_ANKLE, R_FOOT),
}
MIN_VISIBILITY = 0.5


def angle(a, b, c):
    """Angle ABC in degrees, from the normalised dot product (equation 1 in the report)."""
    u, v = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    size = np.linalg.norm(u) * np.linalg.norm(v)
    if size < 1e-9:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / size, -1.0, 1.0))))


def normalise(points):
    """Put the middle of the hips at zero and make the trunk length 1."""
    points = np.asarray(points, dtype=float)
    hips = (points[L_HIP] + points[R_HIP]) / 2
    shoulders = (points[L_SHOULDER] + points[R_SHOULDER]) / 2
    trunk = np.linalg.norm(shoulders - hips)
    return (points - hips) / (trunk if trunk > 1e-9 else 1.0)


def joint_angles(points, visibility, min_visibility=MIN_VISIBILITY):
    """Return {joint: degrees}. A joint is left out when one of its landmarks is not visible."""
    p, seen = normalise(points), np.asarray(visibility) >= min_visibility
    result = {}
    for name, (a, b, c) in JOINTS.items():
        if seen[a] and seen[b] and seen[c]:
            value = angle(p[a], p[b], p[c])
            if value is not None:
                result[name] = value

    # Left and right together, so a side view with one hidden leg still works
    for joint in ("elbow", "shoulder", "hip", "knee", "ankle"):
        sides = [result[s] for s in (f"left_{joint}", f"right_{joint}") if s in result]
        if sides:
            result[joint] = sum(sides) / len(sides)

    # Trunk: lean away from vertical. Neck: bend between trunk and head.
    if seen[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]].all():
        shoulders, hips = (p[L_SHOULDER] + p[R_SHOULDER]) / 2, (p[L_HIP] + p[R_HIP]) / 2
        up = np.zeros(p.shape[1])
        up[1] = -1.0  # image y grows downwards
        result["trunk"] = angle(hips + up, hips, shoulders)
        ears = [p[i] for i in (L_EAR, R_EAR) if seen[i]]
        if ears:
            head = sum(ears) / len(ears)
            result["neck"] = 180.0 - angle(hips, shoulders, head)
    return result
