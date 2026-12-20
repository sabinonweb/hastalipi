"""Turn 21 hand landmarks into 42 numbers that do not depend on where the hand is or how big it is."""
import numpy as np

WRIST, MIDDLE_KNUCKLE = 0, 9


def normalise(pose, left_hand=False):
    """Move the wrist to (0, 0) and make the wrist-to-middle-knuckle distance 1.

    Rotation is kept on purpose: some letters differ mainly in the direction the hand points.
    All signers in NSL23 use the right hand, so a left hand is mirrored first.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (21, 2) or not np.isfinite(pose).all():
        raise ValueError("expected 21 finite (x, y) landmarks")
    pose = pose - pose[WRIST]
    size = np.linalg.norm(pose[MIDDLE_KNUCKLE])
    if size < 1e-9:
        raise ValueError("the wrist and the middle knuckle are at the same point")
    pose = pose / size
    if left_hand:
        pose = pose * [-1, 1]
    return pose.reshape(42)


def normalise_all(poses):
    return np.stack([normalise(p) for p in poses])
