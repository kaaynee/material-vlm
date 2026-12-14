"""Link the same defect across frames of a video, so it counts once.

Consecutive frames are registered with a homography (ORB features + RANSAC),
which models camera motion exactly for a planar surface such as a wall and
approximately otherwise. A defect's boxes are warped into the next frames and
linked to defects of the same type they overlap. Linked defects form a track.
"""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .pipeline import _downscale, load_image

SEVERITY_RANK = {"unknown": 0, "low": 1, "medium": 2, "high": 3}


def estimate_homography(a: np.ndarray, b: np.ndarray, min_inliers: int = 15) -> np.ndarray | None:
    """Homography mapping pixels of grayscale image ``a`` onto ``b``, or None if
    the frames cannot be registered."""
    orb = cv2.ORB_create(4000)
    keys_a, desc_a = orb.detectAndCompute(a, None)
    keys_b, desc_b = orb.detectAndCompute(b, None)
    if desc_a is None or desc_b is None or len(keys_a) < min_inliers or len(keys_b) < min_inliers:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([keys_a[m.queryIdx].pt for m in good])
    dst = np.float32([keys_b[m.trainIdx].pt for m in good])
    homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if homography is None or inliers is None or int(inliers.sum()) < min_inliers:
        return None
    return homography


def warp_box(box: list[float], homography: np.ndarray) -> list[float]:
    x1, y1, x2, y2 = box
    corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    return [*warped.min(axis=0).tolist(), *warped.max(axis=0).tolist()]


def box_iou(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def containment(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def _frame(path: str, max_side: int) -> tuple[np.ndarray, float]:
    """Grayscale frame downscaled for matching, and the downscale factor."""
    full = load_image(path)
    small = _downscale(full, max_side)
    return cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY), small.width / full.width


def link_defects(results: list[dict], max_gap: int = 2, min_iou: float = 0.2, max_side: int = 1024) -> list[dict]:
    """Group defects of per-image results into tracks and set ``track_id`` on
    every defect. Results are taken in order (frames sorted by time).

    A defect is linked to a defect of the same type up to ``max_gap`` frames
    later if one of its boxes, warped into that frame, overlaps one of the
    other's boxes with IoU >= ``min_iou``, or one box lies mostly (70%) inside
    the other: the same crack is often boxed whole in one frame and in parts
    in the next.
    """
    frames = [
        (r, record) for r, record in enumerate(results)
        if record.get("analysis") is not None and len(record["images"]) == 1
    ]
    defects = {
        (r, i, j): d
        for r, record in frames
        for i, m in enumerate(record["analysis"]["materials"])
        for j, d in enumerate(m["defects"])
    }
    by_frame: dict[int, list[tuple]] = {r: [] for r, _ in frames}
    for key in defects:
        by_frame[key[0]].append(key)
    parent = {key: key for key in defects}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    # Homography between consecutive frames, in full-resolution pixels.
    steps: list[np.ndarray | None] = []
    previous = _frame(frames[0][1]["images"][0], max_side) if frames else None
    for _, record in frames[1:]:
        current = _frame(record["images"][0], max_side)
        homography = estimate_homography(previous[0], current[0])
        if homography is not None:
            to_small = np.diag([previous[1], previous[1], 1.0])
            from_small = np.diag([1 / current[1], 1 / current[1], 1.0])
            homography = from_small @ homography @ to_small
        steps.append(homography)
        previous = current

    for a in range(len(frames)):
        homography = np.eye(3)
        for b in range(a + 1, min(a + 1 + max_gap, len(frames))):
            if steps[b - 1] is None:
                break
            homography = steps[b - 1] @ homography
            for key_a in by_frame[frames[a][0]]:
                da = defects[key_a]
                if not da["boxes"]:
                    continue
                warped = [warp_box(box, homography) for box in da["boxes"]]
                for key_b in by_frame[frames[b][0]]:
                    db = defects[key_b]
                    if db["type"] != da["type"]:
                        continue
                    if any(box_iou(w, box) >= min_iou or containment(w, box) >= 0.7
                           for w in warped for box in db["boxes"]):
                        parent[find(key_b)] = find(key_a)

    groups: dict[tuple, list[tuple]] = {}
    for key in defects:
        groups.setdefault(find(key), []).append(key)
    tracks = []
    for members in sorted(groups.values(), key=lambda ms: min(ms)):
        members.sort()
        track_id = len(tracks)
        materials = Counter()
        for r, i, j in members:
            defects[(r, i, j)]["track_id"] = track_id
            materials[results[r]["analysis"]["materials"][i]["name"].strip().lower()] += 1
        members_defects = [defects[key] for key in members]
        tracks.append(
            {
                "id": track_id,
                "type": members_defects[0]["type"],
                "material": materials.most_common(1)[0][0],
                "frames": len({r for r, _, _ in members}),
                "images": sorted({results[r]["images"][0] for r, _, _ in members}),
                "max_severity": max(
                    (d["severity"] for d in members_defects), key=SEVERITY_RANK.__getitem__
                ),
                "sources": sorted({d.get("source", "vlm") for d in members_defects}),
                "members": [list(key) for key in members],
            }
        )
    return tracks
