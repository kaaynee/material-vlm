"""Score runs of material-vlm against labelled images.

``material-vlm-eval --gt labels.json outputs/a.json outputs/b.json --out eval/``

Labels are COCO instance annotations, as exported by CVAT, Label Studio or
Roboflow (polygons, RLE masks or plain boxes):

- Defect categories: ``supercategory: "defect"``, or a name that is a defect
  type (crack, corrosion, biological_decay, other) or a common alias (rust,
  moss, algae, ...). Optional attribute ``severity``.
- Every other category is a material class (brick, mortar, concrete, ...).
  Optional attribute ``condition`` (good, fair, poor).

Attributes are read from the annotation's ``attributes`` dict (CVAT) or from
top-level keys. Images are matched to results by file name.

``--class-map`` (YAML) maps labelled class names to defect types, or to
``ignore`` to drop them, e.g. ``Net-Crack: crack`` or ``graffiti: ignore``.
Images that are not independent (views of one scene, tiles of one photo) share
a group: the image's ``group`` field, else the first match of ``--group-regex``
in the file name, else the image itself. Confidence intervals of the headline
metrics come from a bootstrap over groups.

Reported per run:

- defects, per type and overall:
  - instance: predicted boxes matched one-to-one to labelled boxes of the
    same type by IoU (``--iou``), giving precision, recall and F1; also
    ignoring the type (``any_type``), and precision per source (vlm, zoom,
    sam3).
  - pixel: predicted vs labelled masks, strict IoU and precision/recall with
    a tolerance of ``--tolerance`` pixels (usual for thin cracks).
  - presence: whether an image contains the type at all.
- recall per labelled class (before mapping to defect types), e.g. how many
  "Net-Crack" labels were found as cracks.
- headline metrics with 95% bootstrap intervals, and per-image counts for the
  paired comparisons of ``material-vlm-bench agreement``.
- verification: rejected candidates that were real defects (overlap a label)
  vs. false positives.
- materials: per class, whether it was found in an image and the mask IoU.
  Predicted materials match a class if a keyword of the class (by default the
  class name; ``--material-map`` to extend) occurs in their name or category.
- condition: per image and material class, the worst labelled condition vs.
  the worst predicted one (final, the model's own, and from defects).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .schema import CONDITIONS, DEFECT_TYPES, normalize_defect_type

DEFECT_ALIASES = {
    "crack", "cracks", "fracture", "fissure", "corrosion", "corroded", "rust", "moss", "algae",
    "lichen", "mold", "mould", "fungi", "fungus", "rot", "biological", "biological_growth",
    "vegetation", "other", "other_defect", "spalling", "efflorescence", "delamination",
}
CONDITION_RANK = {"good": 0, "fair": 1, "poor": 2}


# --- labels ------------------------------------------------------------------------


def rle_counts_from_string(text: str) -> list[int]:
    """Decode the compressed COCO RLE string (as in pycocotools' rleFrString)."""
    counts: list[int] = []
    pos = 0
    while pos < len(text):
        value, shift, more = 0, 0, True
        while more:
            c = ord(text[pos]) - 48
            value |= (c & 0x1F) << (5 * shift)
            more = bool(c & 0x20)
            pos += 1
            shift += 1
            if not more and c & 0x10:
                value |= -1 << (5 * shift)
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def decode_segmentation(segmentation, bbox, height: int, width: int) -> np.ndarray:
    """Boolean mask from COCO polygons, RLE (compressed or not) or the box."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if isinstance(segmentation, dict) and "counts" in segmentation:
        counts = segmentation["counts"]
        if isinstance(counts, str):
            counts = rle_counts_from_string(counts)
        h, w = segmentation.get("size", [height, width])
        flat = np.zeros(h * w, dtype=np.uint8)
        pos, value = 0, 0
        for run in counts:
            flat[pos : pos + run] = value
            pos += run
            value = 1 - value
        mask = flat.reshape((w, h)).T
        if (h, w) != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    elif isinstance(segmentation, list) and segmentation:
        polygons = [np.round(np.array(p, dtype=float).reshape(-1, 2)).astype(np.int32)
                    for p in segmentation if len(p) >= 6]
        cv2.fillPoly(mask, polygons, 1)
    elif bbox:
        x, y, w, h = bbox
        mask[int(y) : int(np.ceil(y + h)), int(x) : int(np.ceil(x + w))] = 1
    return mask.astype(bool)


def _mask_box(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _category_kind(category: dict) -> str:
    supercategory = str(category.get("supercategory") or "").strip().lower()
    if supercategory in ("defect", "defects", "damage"):
        return "defect"
    if supercategory in ("material", "materials"):
        return "material"
    name = str(category["name"]).strip().lower().replace(" ", "_")
    return "defect" if name in DEFECT_TYPES or name in DEFECT_ALIASES else "material"


def _attribute(annotation: dict, name: str) -> str | None:
    value = (annotation.get("attributes") or {}).get(name, annotation.get(name))
    return None if value in (None, "") else str(value).strip().lower()


def _key(file_name: str) -> str:
    return Path(file_name).name.lower()


def _group(image: dict, group_regex: str | None) -> str:
    for field in ("group", "scene", "scene_id", "parent_image_id"):
        if image.get(field) not in (None, ""):
            return str(image[field])
    if group_regex:
        found = re.search(group_regex, Path(image["file_name"]).name)
        if found:
            return found.group(1) if found.groups() else found.group(0)
    return _key(image["file_name"])


def load_class_map(path: str | Path | None) -> dict[str, str]:
    """Labelled class name (any case) -> defect type or "ignore"."""
    if not path:
        return {}
    raw = yaml.safe_load(Path(path).read_text()) or {}
    out = {}
    for name, target in raw.items():
        target = str(target).strip().lower()
        if target != "ignore" and target not in DEFECT_TYPES:
            raise ValueError(f"class map: {name} -> {target}: use one of {', '.join(DEFECT_TYPES)} or ignore")
        out[str(name).strip().lower()] = target
    return out


def load_labels(path: str | Path, class_map: dict[str, str] | None = None,
                group_regex: str | None = None) -> dict[str, dict]:
    """Labelled images by file name: ``width``, ``height``, ``group``,
    ``defects`` (type, label_class, severity, mask, box) and ``materials``
    (class, condition, mask, box)."""
    coco = json.loads(Path(path).read_text())
    categories = {c["id"]: c for c in coco.get("categories", [])}
    class_map = class_map or {}
    images = {}
    by_id = {}
    for image in coco["images"]:
        entry = {"file_name": image["file_name"], "width": int(image["width"]),
                 "height": int(image["height"]), "group": _group(image, group_regex),
                 "defects": [], "materials": []}
        images[_key(image["file_name"])] = entry
        by_id[image["id"]] = entry
    for annotation in coco.get("annotations", []):
        image = by_id.get(annotation["image_id"])
        category = categories.get(annotation["category_id"])
        if image is None or category is None:
            continue
        mask = decode_segmentation(annotation.get("segmentation"), annotation.get("bbox"),
                                   image["height"], image["width"])
        box = _mask_box(mask)
        if box is None:
            continue
        name = str(category["name"]).strip().lower()
        mapped = class_map.get(name)
        if mapped == "ignore":
            continue
        if mapped or _category_kind(category) == "defect":
            image["defects"].append({"type": mapped or normalize_defect_type(name), "label_class": name,
                                     "mask": mask, "box": box, "severity": _attribute(annotation, "severity")})
        else:
            condition = _attribute(annotation, "condition")
            image["materials"].append({"class": name, "mask": mask, "box": box,
                                       "condition": condition if condition in CONDITION_RANK else None})
    return images


# --- predictions -------------------------------------------------------------------


def _resolve(path: str, run_path: Path) -> Path | None:
    for candidate in (Path(path), run_path.parent / path, *(p / path for p in run_path.parents)):
        if candidate.exists():
            return candidate
    return None


def _scaled_box(box, sx, sy):
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def _box_fill(shape, boxes) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        mask[max(int(y1), 0) : int(np.ceil(y2)), max(int(x1), 0) : int(np.ceil(x2))] = True
    return mask


class Prediction:
    """One result record, with boxes and masks scaled to the labelled image size."""

    def __init__(self, record: dict, run_path: Path, width: int, height: int):
        self.shape = (height, width)
        self.run_path = run_path
        self.analysis = record["analysis"]
        sx = sy = 1.0
        original = self._original_size(record)
        if original is not None and original != (width, height):
            sx, sy = width / original[0], height / original[1]
        self.sx, self.sy = sx, sy

    def _original_size(self, record) -> tuple[int, int] | None:
        """Size the pipeline worked at: from a saved mask, else the image file."""
        for m in (record["analysis"] or {}).get("materials", []):
            for region in [m, *m["defects"]]:
                path = region.get("mask") and _resolve(region["mask"], self.run_path)
                if path:
                    with Image.open(path) as im:
                        return im.size
        path = _resolve(record["images"][0], self.run_path)
        if path:
            from .pipeline import load_image

            return load_image(path).size
        return None

    def boxes(self, region: dict) -> list[list[float]]:
        return [_scaled_box(b, self.sx, self.sy) for b in region.get("boxes", [])]

    def mask(self, region: dict) -> np.ndarray:
        """The region's saved mask, else its boxes filled in."""
        path = region.get("mask") and _resolve(region["mask"], self.run_path)
        if path:
            with Image.open(path) as im:
                mask = np.asarray(im.convert("L")) > 127
            if mask.shape != self.shape:
                mask = cv2.resize(mask.astype(np.uint8), self.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            return mask
        return _box_fill(self.shape, self.boxes(region))


# --- matching ----------------------------------------------------------------------


def box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(preds: list[list[float]], labels: list[list[float]], threshold: float) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by IoU, highest first."""
    pairs = sorted(
        ((box_iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(labels)),
        reverse=True,
    )
    used_p, used_g, matched = set(), set(), []
    for iou, i, j in pairs:
        if iou < threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched.append((i, j))
    return matched


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": _round(precision), "recall": _round(recall), "f1": _round(f1)}


def _round(value):
    return None if value is None else round(float(value), 4)


def _material_matches(material: dict, keywords: list[str]) -> bool:
    text = f"{material.get('name', '')} {material.get('category', '')}".lower()
    return any(k in text for k in keywords)


# --- scoring -----------------------------------------------------------------------


def evaluate_run(
    run_path: str | Path,
    labels: dict[str, dict],
    iou: float = 0.3,
    tolerance: int = 5,
    material_map: dict[str, list[str]] | None = None,
) -> dict:
    run_path = Path(run_path)
    run = json.loads(run_path.read_text())
    records = {}
    for record in run["results"]:
        if len(record["images"]) == 1:
            records[_key(record["images"][0])] = record

    types = list(DEFECT_TYPES)
    inst = {t: Counter() for t in [*types, "any_type"]}
    by_source = {}
    pixel = {t: Counter() for t in types}
    presence = {t: Counter() for t in types}
    rejected = Counter()
    classes = sorted({m["class"] for image in labels.values() for m in image["materials"]})
    keywords = {c: [k.lower() for k in (material_map or {}).get(c, [c])] for c in classes}
    mat_presence = {c: Counter() for c in classes}
    mat_pixel = {c: Counter() for c in classes}
    conditions = {kind: Counter() for kind in ("condition", "condition_vlm", "condition_from_defects")}
    confusion = Counter()
    unmatched_names = Counter()
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8) if tolerance > 0 else None
    missing, unparsed, seconds = 0, 0, []
    per_image = []
    by_label_class = {}

    for key, label in labels.items():
        record = records.get(key)
        if record is None:
            missing += 1
        elif record["analysis"] is None:
            unparsed += 1
        if record is not None and record.get("vlm_seconds") is not None:
            seconds.append(record["vlm_seconds"] + record.get("verify_seconds", 0) + record.get("agent_seconds", 0))
        analysis = record["analysis"] if record is not None else None
        pred = Prediction(record, run_path, label["width"], label["height"]) if analysis else None
        materials = analysis["materials"] if analysis else []
        shape = (label["height"], label["width"])

        # Defects: instances, pixels, presence.
        all_pred, all_gt = [], []
        row = {"image": key, "group": label["group"], "inst": {}, "presence": {}, "pixel": Counter()}
        for t in types:
            pred_boxes, pred_sources, pred_masks = [], [], []
            for m in materials:
                for d in m["defects"]:
                    if d["type"] != t:
                        continue
                    for box in pred.boxes(d):
                        pred_boxes.append(box)
                        pred_sources.append(d.get("source", "vlm"))
                    pred_masks.append(pred.mask(d))
            gt = [d for d in label["defects"] if d["type"] == t]
            gt_boxes = [d["box"] for d in gt]
            matched = match(pred_boxes, gt_boxes, iou)
            hit = {i for i, _ in matched}
            inst[t].update(tp=len(matched), fp=len(pred_boxes) - len(matched), fn=len(gt_boxes) - len(matched))
            row["inst"][t] = [len(matched), len(pred_boxes) - len(matched), len(gt_boxes) - len(matched)]
            found_gt = {j for _, j in matched}
            for j, d in enumerate(gt):
                by_label_class.setdefault(d["label_class"], Counter())["found" if j in found_gt else "missed"] += 1
            for i, source in enumerate(pred_sources):
                by_source.setdefault(source, Counter())["tp" if i in hit else "fp"] += 1
            all_pred += pred_boxes
            all_gt += gt_boxes

            pm = np.logical_or.reduce(pred_masks) if pred_masks else np.zeros(shape, bool)
            gm = np.logical_or.reduce([d["mask"] for d in gt]) if gt else np.zeros(shape, bool)
            pixel[t].update(inter=int((pm & gm).sum()), union=int((pm | gm).sum()),
                            pred=int(pm.sum()), gt=int(gm.sum()))
            if kernel is not None:
                near = dict(
                    pred_near_gt=int((pm & cv2.dilate(gm.astype(np.uint8), kernel).astype(bool)).sum()),
                    gt_near_pred=int((gm & cv2.dilate(pm.astype(np.uint8), kernel).astype(bool)).sum()),
                )
                pixel[t].update(near)
                row["pixel"].update(near, pred=int(pm.sum()), gt=int(gm.sum()))
            has_pred, has_gt = bool(pred_boxes) or bool(pm.any()), bool(gt)
            outcome = "tp" if has_pred and has_gt else "fp" if has_pred else "fn" if has_gt else "tn"
            presence[t][outcome] += 1
            row["presence"][t] = outcome

        matched = match(all_pred, all_gt, iou)
        inst["any_type"].update(tp=len(matched), fp=len(all_pred) - len(matched), fn=len(all_gt) - len(matched))
        row["inst"]["any_type"] = [len(matched), len(all_pred) - len(matched), len(all_gt) - len(matched)]
        row["pixel"] = dict(row["pixel"])
        per_image.append(row)

        for d in record.get("rejected_defects", []) if analysis else []:
            real = any(box_iou(b, g["box"]) >= iou for b in pred.boxes(d) for g in label["defects"])
            rejected["real_defect" if real else "false_positive"] += 1

        # Materials and condition, per labelled class.
        matched_any = [False] * len(materials)
        for c in classes:
            gt = [m for m in label["materials"] if m["class"] == c]
            found = [k for k, m in enumerate(materials) if _material_matches(m, keywords[c])]
            for k in found:
                matched_any[k] = True
            mat_presence[c]["tp" if gt and found else "fp" if found else "fn" if gt else "tn"] += 1
            if gt:
                gm = np.logical_or.reduce([m["mask"] for m in gt])
                pm = (np.logical_or.reduce([pred.mask(materials[k]) for k in found])
                      if found else np.zeros(shape, bool))
                mat_pixel[c].update(inter=int((pm & gm).sum()), union=int((pm | gm).sum()))
            labelled = [m["condition"] for m in gt if m["condition"]]
            if not labelled:
                continue
            truth = max(labelled, key=CONDITION_RANK.__getitem__)
            for kind, counter in conditions.items():
                values = [materials[k].get(kind) for k in found]
                values = [v for v in values if v in CONDITION_RANK]
                if not found:
                    counter["missed"] += 1
                elif not values:
                    counter["unknown"] += 1
                else:
                    guess = max(values, key=CONDITION_RANK.__getitem__)
                    counter["correct" if guess == truth else "wrong"] += 1
                    if kind == "condition":
                        confusion[f"{truth}->{guess}"] += 1
        for k, m in enumerate(materials):
            if not matched_any[k]:
                unmatched_names[m["name"].strip().lower()] += 1

    def pixel_scores(c: Counter) -> dict:
        out = {"iou": _round(c["inter"] / c["union"]) if c["union"] else None}
        if kernel is not None:
            out["precision_tol"] = _round(c["pred_near_gt"] / c["pred"]) if c["pred"] else None
            out["recall_tol"] = _round(c["gt_near_pred"] / c["gt"]) if c["gt"] else None
        return out

    total = Counter()
    for t in types:
        total.update(inst[t])
    gt_types = [t for t in types if inst[t]["tp"] + inst[t]["fn"]]
    return {
        "run": run_path.stem,
        "model": run.get("model_id"),
        "labelled_images": len(labels),
        "groups": len({r["group"] for r in per_image}),
        "headline": headline(per_image, gt_types),
        "headline_ci95": bootstrap(per_image, gt_types),
        "missing_images": missing,
        "unparsed_images": unparsed,
        "seconds_per_image": round(sum(seconds) / len(seconds), 1) if seconds else None,
        "settings": {"iou": iou, "tolerance_px": tolerance},
        "defects": {
            "instance": {**{t: _prf(**{k: inst[t][k] for k in ("tp", "fp", "fn")}) for t in [*types, "any_type"]},
                         "all": _prf(total["tp"], total["fp"], total["fn"])},
            "precision_by_source": {s: _round(c["tp"] / (c["tp"] + c["fp"])) for s, c in sorted(by_source.items())},
            "pixel": {t: pixel_scores(pixel[t]) for t in types},
            "presence": {t: _prf(presence[t]["tp"], presence[t]["fp"], presence[t]["fn"]) for t in types},
            "recall_by_label_class": {
                c: {"recall": _round(n["found"] / (n["found"] + n["missed"])), "labels": n["found"] + n["missed"]}
                for c, n in sorted(by_label_class.items())
            },
        },
        "verification": dict(rejected) if any(r.get("rejected_defects") is not None for r in records.values()) else None,
        "materials": {
            c: {**_prf(mat_presence[c]["tp"], mat_presence[c]["fp"], mat_presence[c]["fn"]),
                "mask_iou": _round(mat_pixel[c]["inter"] / mat_pixel[c]["union"]) if mat_pixel[c]["union"] else None}
            for c in classes
        },
        "unmatched_material_names": dict(unmatched_names.most_common(20)),
        "condition": {
            kind: {
                "accuracy": _round(c["correct"] / (c["correct"] + c["wrong"])) if c["correct"] + c["wrong"] else None,
                **{k: c[k] for k in ("correct", "wrong", "unknown", "missed")},
            }
            for kind, c in conditions.items()
        },
        "condition_confusion": dict(sorted(confusion.items())),
        "per_image": per_image,
    }


# --- headline metrics and bootstrap -------------------------------------------------

HEADLINE = ("f1", "precision", "recall", "f1_any_type", "macro_f1", "presence_macro_f1", "pixel_f1_tol")


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None


def headline(rows: list[dict], gt_types: list[str]) -> dict:
    """Headline defect metrics from per-image counts: typed instance F1,
    precision and recall, F1 ignoring the type, F1 averaged over the defect
    types that are labelled, the same for presence per image, F1 of pixels
    within the tolerance, and recall per type."""
    inst = {t: [0, 0, 0] for t in [*DEFECT_TYPES, "any_type"]}
    pres = {t: Counter() for t in DEFECT_TYPES}
    pix = Counter()
    for r in rows:
        for t, counts in r["inst"].items():
            for k in range(3):
                inst[t][k] += counts[k]
        for t, outcome in r["presence"].items():
            pres[t][outcome] += 1
        pix.update(r.get("pixel", {}))
    tp, fp, fn = (sum(inst[t][k] for t in DEFECT_TYPES) for k in range(3))
    p_tol = pix["pred_near_gt"] / pix["pred"] if pix["pred"] else None
    r_tol = pix["gt_near_pred"] / pix["gt"] if pix["gt"] else None
    out = {
        "f1": _f1(tp, fp, fn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1_any_type": _f1(*inst["any_type"]),
        "macro_f1": _mean([_f1(*inst[t]) for t in gt_types]),
        "presence_macro_f1": _mean([_f1(pres[t]["tp"], pres[t]["fp"], pres[t]["fn"]) for t in gt_types]),
        "pixel_f1_tol": 2 * p_tol * r_tol / (p_tol + r_tol) if p_tol and r_tol else (0.0 if p_tol is not None and r_tol is not None else None),
    }
    for t in gt_types:
        out[f"recall_{t}"] = inst[t][0] / (inst[t][0] + inst[t][2]) if inst[t][0] + inst[t][2] else None
    return {k: _round(v) for k, v in out.items()}


def resample_groups(rows: list[dict], n: int = 1000, seed: int = 0):
    """Yield ``n`` bootstrap samples of ``rows``, drawing whole groups."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    names = sorted(groups)
    rng = random.Random(seed)
    for _ in range(n):
        yield [r for g in rng.choices(names, k=len(names)) for r in groups[g]]


def percentile_interval(values: list[float]) -> list[float] | None:
    values = sorted(v for v in values if v is not None)
    if len(values) < 20:
        return None
    return [round(values[int(0.025 * (len(values) - 1))], 4), round(values[int(0.975 * (len(values) - 1))], 4)]


def bootstrap(rows: list[dict], gt_types: list[str], n: int = 1000, seed: int = 0) -> dict:
    """95% intervals of the headline metrics, resampling groups of images."""
    if not rows:
        return {}
    samples = [headline(sample, gt_types) for sample in resample_groups(rows, n, seed)]
    return {k: percentile_interval([s.get(k) for s in samples]) for k in headline(rows, gt_types)}


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)


def print_table(scores: list[dict]) -> None:
    rows = [
        ("defect F1 (instance)", lambda s: s["defects"]["instance"]["all"]["f1"]),
        ("  95% interval", lambda s: _interval(s.get("headline_ci95", {}).get("f1"))),
        ("  macro F1 (labelled types)", lambda s: s.get("headline", {}).get("macro_f1")),
        ("  precision", lambda s: s["defects"]["instance"]["all"]["precision"]),
        ("  recall", lambda s: s["defects"]["instance"]["all"]["recall"]),
        ("  F1 ignoring type", lambda s: s["defects"]["instance"]["any_type"]["f1"]),
        *[(f"  F1 {t}", (lambda t: lambda s: s["defects"]["instance"][t]["f1"])(t)) for t in DEFECT_TYPES],
        *[(f"  presence F1 {t}", (lambda t: lambda s: s["defects"]["presence"][t]["f1"])(t)) for t in DEFECT_TYPES],
        ("crack pixel P (tol)", lambda s: s["defects"]["pixel"]["crack"].get("precision_tol")),
        ("crack pixel R (tol)", lambda s: s["defects"]["pixel"]["crack"].get("recall_tol")),
        ("rejected: real defects", lambda s: (s["verification"] or {}).get("real_defect") if s["verification"] is not None else None),
        ("rejected: false pos.", lambda s: (s["verification"] or {}).get("false_positive") if s["verification"] is not None else None),
        ("material presence F1", lambda s: _mean([m["f1"] for m in s["materials"].values()])),
        ("material mask IoU", lambda s: _mean([m["mask_iou"] for m in s["materials"].values()])),
        ("condition accuracy", lambda s: s["condition"]["condition"]["accuracy"]),
        ("  model's own", lambda s: s["condition"]["condition_vlm"]["accuracy"]),
        ("  from defects", lambda s: s["condition"]["condition_from_defects"]["accuracy"]),
        ("seconds per image", lambda s: s["seconds_per_image"]),
        ("missing / unparsed", lambda s: f"{s['missing_images']}/{s['unparsed_images']}"),
    ]
    width = max(14, *(len(s["run"]) for s in scores))
    label = max(len(name) for name, _ in rows) + 2
    print(f"{'':<{label}}" + "".join(f"{s['run'][:width]:>{width + 2}}" for s in scores))
    for name, get in rows:
        print(f"{name:<{label}}" + "".join(f"{_fmt(get(s)):>{width + 2}}" for s in scores))


def _interval(ci):
    return None if not ci else f"{ci[0]:.2f}-{ci[1]:.2f}"


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="material-vlm-eval", description="Score runs against labelled images.")
    parser.add_argument("runs", nargs="+", help="output JSON files of material-vlm")
    parser.add_argument("--gt", required=True, help="labels as COCO JSON")
    parser.add_argument("--out", default=None, help="directory for <run>.json scores and summary.json")
    parser.add_argument("--iou", type=float, default=0.3, help="box IoU for a match (default 0.3)")
    parser.add_argument("--tolerance", type=int, default=5, help="pixel tolerance for mask precision/recall")
    parser.add_argument("--material-map", default=None,
                        help="YAML mapping labelled material classes to keywords, e.g. brick: [brick, masonry]")
    parser.add_argument("--class-map", default=None,
                        help="YAML mapping labelled class names to defect types or ignore, e.g. Net-Crack: crack")
    parser.add_argument("--group-regex", default=None,
                        help="regex on file names giving the group (scene) of an image, if labels have no group field")
    args = parser.parse_args(argv)

    labels = load_labels(args.gt, load_class_map(args.class_map), args.group_regex)
    material_map = yaml.safe_load(Path(args.material_map).read_text()) if args.material_map else None
    scores = [evaluate_run(run, labels, args.iou, args.tolerance, material_map) for run in args.runs]
    print_table(scores)
    for s in scores:
        if s["missing_images"]:
            print(f"{s['run']}: {s['missing_images']} labelled image(s) not in the run (scored as missed)", file=sys.stderr)
        if s["unmatched_material_names"] and s["materials"]:  # only if materials are labelled
            names = ", ".join(list(s["unmatched_material_names"])[:8])
            print(f"{s['run']}: predicted materials matching no labelled class: {names} "
                  "(extend with --material-map)", file=sys.stderr)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for s in scores:
            (out / f"{s['run']}.json").write_text(json.dumps(s, indent=2) + "\n")
        (out / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
        print(f"Wrote scores to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
