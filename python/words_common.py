import numpy as np

FRAMES = 30
FEATURES_PER_FRAME = 132   # 2 hands x (63 shape + 3 wrist position)


def frame_features(hands):
    """hands = result.hand_landmarks (a list of hands, 21 points each)."""
    feats = np.zeros(FEATURES_PER_FRAME)
    for i, hand in enumerate(sorted(hands, key=lambda h: h[0].x)[:2]):
        pts = np.array([[p.x, p.y, p.z] for p in hand])
        wrist = pts[0].copy()
        rel = pts - wrist
        biggest = np.max(np.abs(rel))
        if biggest > 0:
            rel = rel / biggest
        feats[i * 66:(i + 1) * 66] = np.concatenate([rel.flatten(), wrist])
    return feats