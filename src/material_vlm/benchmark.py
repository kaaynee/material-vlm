"""Benchmark datasets and the synthetic-to-real agreement study.

``material-vlm-bench <command>``:

- ``fetch-cif``: sample tiles with labels from the CiF dataset ("Cracks in the
  Foundation", arXiv 2605.18413, huggingface.co/datasets/ibm-research/cif-dataset)
  into ``<out>/images`` and ``<out>/labels.json``.
- ``prepare``: bring a labelled dataset (COCO JSON, e.g. the synthetic renders)
  into the same layout, optionally cut into tiles like CiF, with a group
  (scene) per image.
- ``stats``: compare datasets: images, scenes, classes, defect sizes.
- ``agreement``: given the scores of the same pipeline steps on two datasets,
  check whether the steps change the scores in the same direction on both.

A dataset directory holds ``images/``, ``labels.json`` (COCO with a ``group``
per image) and optionally ``classes.yaml`` (labelled class -> defect type).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .evaluate import (
    HEADLINE,
    decode_segmentation,
    headline,
    load_class_map,
    load_labels,
    percentile_interval,
)
from .schema import DEFECT_TYPES, normalize_defect_type

CIF_REPO = "ibm-research/cif-dataset"
# category_id -> name, from the dataset card.
CIF_CLASSES = {1: "Algae", 2: "Crack", 3: "Net-Crack", 4: "Crack with Precipitation", 5: "Rust", 6: "Spalling"}
# CiF classes in the pipeline's defect types. The pipeline has no spalling,
# net-crack or precipitation type: spalling is reported as "other".
CIF_CLASS_MAP = {
    "algae": "biological_decay",
    "crack": "crack",
    "net-crack": "crack",
    "crack with precipitation": "crack",
    "rust": "corrosion",
    "spalling": "other",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --- writing datasets ---------------------------------------------------------------


def rle_encode(mask: np.ndarray) -> dict:
    """Uncompressed COCO RLE (column-major, starting with a run of zeros)."""
    flat = np.asarray(mask, dtype=np.uint8).T.ravel()
    changes = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], changes, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        counts = [0, *counts]
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def _bbox(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def write_dataset(out: Path, images: list[dict], annotations: list[dict], categories: list[dict],
                  class_map: dict[str, str] | None, info: dict) -> None:
    for i, a in enumerate(annotations, 1):
        a.setdefault("id", i)
        a.setdefault("iscrowd", 0)
    coco = {"info": info, "images": images, "annotations": annotations, "categories": categories}
    (out / "labels.json").write_text(json.dumps(coco) + "\n")
    if class_map:
        (out / "classes.yaml").write_text(yaml.safe_dump(class_map, sort_keys=False, allow_unicode=True))


def write_previews(out: Path, n: int = 12, seed: int = 0) -> None:
    """Label outlines on a few images, to check the conversion by eye."""
    labels = load_labels(out / "labels.json", load_class_map(out / "classes.yaml" if (out / "classes.yaml").exists() else None))
    keys = sorted(labels)
    random.Random(seed).shuffle(keys)
    preview = out / "preview"
    preview.mkdir(exist_ok=True)
    colors = {"crack": (255, 0, 255), "corrosion": (255, 140, 0), "biological_decay": (0, 200, 0), "other": (0, 160, 255)}
    for key in keys[:n]:
        label = labels[key]
        image = np.asarray(Image.open(out / "images" / label["file_name"]).convert("RGB")).copy()
        for d in label["defects"]:
            contours, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, colors.get(d["type"], (255, 255, 0)), 2)
        Image.fromarray(image).save(preview / f"{Path(key).stem}.jpg", quality=85)


# --- fetch-cif -----------------------------------------------------------------------


def select_tiles(rows: list[dict], n: int, seed: int = 0, per_parent: int = 2,
                 empty_fraction: float | None = None) -> list[dict]:
    """Up to ``n`` tiles, as balanced over the classes as the data allows:
    classes are filled rarest first to ``n / classes`` tiles each, then the
    rest at random. At most ``per_parent`` tiles of one original photo, so
    the sample covers many photos. Tiles without labels are added in their
    share of the split, or ``empty_fraction``."""
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    empty = [r for r in rows if not r["classes"]]
    labelled = [r for r in rows if r["classes"]]
    share = len(empty) / len(rows) if empty_fraction is None and rows else (empty_fraction or 0.0)
    n_empty = min(len(empty), round(n * share))
    n_labelled = n - n_empty

    counts = Counter(c for r in labelled for c in r["classes"])
    per_class = math.ceil(n_labelled / max(len(counts), 1))
    chosen, have, parents = [], Counter(), Counter()

    def take(r):
        chosen.append(r)
        r["chosen"] = True
        parents[r["parent"]] += 1
        have.update(r["classes"])

    for c in sorted(counts, key=counts.get):
        for r in labelled:
            if have[c] >= per_class or len(chosen) >= n_labelled:
                break
            if c in r["classes"] and not r.get("chosen") and parents[r["parent"]] < per_parent:
                take(r)
    for r in labelled:
        if len(chosen) >= n_labelled:
            break
        if not r.get("chosen") and parents[r["parent"]] < per_parent:
            take(r)
    for r in empty[:n_empty]:
        take(r)
    return chosen


def fetch_cif(out: Path, split: str = "test_tiled", n: int = 600, seed: int = 0, per_parent: int = 2,
              empty_fraction: float | None = None, max_files: int | None = None) -> None:
    import pyarrow.parquet as pq

    from huggingface_hub import HfApi, hf_hub_download

    names = sorted(f for f in HfApi().list_repo_files(CIF_REPO, repo_type="dataset")
                   if f.startswith(f"data/{split}-") and f.endswith(".parquet"))[:max_files]
    print(f"Downloading {len(names)} parquet file(s) of {split} (cached in $HF_HOME)", file=sys.stderr)
    files = [Path(hf_hub_download(CIF_REPO, name, repo_type="dataset")) for name in names]
    if not files:
        raise FileNotFoundError(f"no parquet files for split {split} in {root}")
    columns = ["image_id", "file_name", "width", "height", "parent_image_id", "source_collection", "objects"]
    rows = []
    for f_index, f in enumerate(files):
        for r_index, r in enumerate(pq.read_table(f, columns=columns).to_pylist()):
            objects = r["objects"] or {}
            r.update(file=f_index, row=r_index, classes=set(objects.get("category_id") or []),
                     parent=r["parent_image_id"] if r["parent_image_id"] is not None else r["image_id"])
            rows.append(r)
    print(f"{split}: {len(rows)} tiles in {len(files)} file(s), "
          f"{sum(1 for r in rows if not r['classes'])} without labels", file=sys.stderr)
    chosen = select_tiles(rows, n, seed, per_parent, empty_fraction)

    (out / "images").mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    by_file = defaultdict(list)
    for r in chosen:
        by_file[r["file"]].append(r)
    for f_index, selected in sorted(by_file.items()):
        table = pq.read_table(files[f_index], columns=["image"])
        for r in selected:
            data = table.column("image")[r["row"]].as_py()
            name = f"{r['image_id']}_{Path(r['file_name']).name}"
            if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                name += ".jpg"
            if data.get("bytes"):
                (out / "images" / name).write_bytes(data["bytes"])
            else:
                raise ValueError(f"image {r['image_id']} has no embedded bytes")
            images.append({"id": r["image_id"], "file_name": name, "width": r["width"], "height": r["height"],
                           "group": f"cif-{r['parent']}", "source_collection": r["source_collection"]})
            o = r["objects"]
            for k in range(len(o["category_id"])):
                annotations.append({"image_id": r["image_id"], "category_id": o["category_id"][k],
                                    "bbox": list(o["bbox"][k]), "area": o["area"][k],
                                    "segmentation": [list(p) for p in o["segmentation"][k]],
                                    "iscrowd": o["iscrowd"][k]})
    categories = [{"id": i, "name": name, "supercategory": "defect"} for i, name in CIF_CLASSES.items()]
    write_dataset(out, images, annotations, categories, CIF_CLASS_MAP,
                  {"source": CIF_REPO, "split": split, "n": n, "seed": seed, "per_parent": per_parent,
                   "license": "CDLA-Permissive-2.0"})
    write_previews(out)
    print(f"Wrote {len(images)} tiles with {len(annotations)} labels to {out}", file=sys.stderr)


# --- prepare --------------------------------------------------------------------------


def _find_image(file_name: str, image_dirs: list[Path]) -> Path:
    for d in image_dirs:
        for candidate in (d / file_name, d / Path(file_name).name):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"image of the labels not found: {file_name} (searched {', '.join(map(str, image_dirs))})")


def tile_starts(size: int, tile: int, stride: int) -> list[int]:
    """Tile origins covering ``size``, the last one flush with the edge."""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


def _scene(image: dict, group_regex: str | None) -> str:
    """Group of an image: its group field or the regex, else the directory of
    its file name (scene_01/view_003.png), else the file name."""
    from .evaluate import _group

    group = _group(image, group_regex)
    parent = Path(image["file_name"]).parent
    if group == Path(image["file_name"]).name.lower() and str(parent) not in ("", "."):
        return str(parent).replace("/", "__")
    return group


def prepare(labels_path: Path, image_dirs: list[Path], out: Path, tile: int | None = None,
            stride: int | None = None, min_area: int = 500, min_fraction: float = 0.05,
            empty_fraction: float | None = 0.0, class_map_path: Path | None = None,
            group_regex: str | None = None, seed: int = 0) -> None:
    """Copy (or tile) a COCO dataset into ``out`` with a group per image.

    Tiling follows CiF: ``tile`` x ``tile`` crops with ``stride``; a label is
    kept in a tile if at least ``min_area`` px and ``min_fraction`` of it lie
    inside. ``empty_fraction`` sets the share of images without labels
    (None keeps all of them)."""
    coco = json.loads(labels_path.read_text())
    class_map = load_class_map(class_map_path)
    by_image = defaultdict(list)
    for a in coco.get("annotations", []):
        by_image[a["image_id"]].append(a)
    stride = stride or (tile * 3 // 4 if tile else None)

    # Pass 1: plan the output images and their labels.
    planned = []  # (entry, annotations, source path, crop box or None)
    for image in coco["images"]:
        source = _find_image(image["file_name"], image_dirs)
        group = _scene(image, group_regex)
        h, w = int(image["height"]), int(image["width"])
        masks = [(a, decode_segmentation(a.get("segmentation"), a.get("bbox"), h, w)) for a in by_image[image["id"]]]
        masks = [(a, m) for a, m in masks if m.any()]
        base = str(Path(image["file_name"]).with_suffix("")).replace("/", "__")
        windows = ([(0, 0, h, w)] if not tile else
                   [(y, x, min(tile, h - y), min(tile, w - x))
                    for y in tile_starts(h, tile, stride) for x in tile_starts(w, tile, stride)])
        for y, x, th, tw in windows:
            anns = []
            for a, m in masks:
                part = m[y : y + th, x : x + tw]
                area = int(part.sum())
                if tile and (area < min_area or area < min_fraction * m.sum()):
                    continue
                if area:
                    anns.append({"category_id": a["category_id"], "segmentation": rle_encode(part),
                                 "bbox": _bbox(part), "area": float(area), "attributes": a.get("attributes", {})})
            name = f"{base}_{y}_{x}.png" if tile else base + Path(image["file_name"]).suffix
            entry = {"file_name": name, "width": tw, "height": th, "group": group}
            if tile:
                entry.update(tile_row=y, tile_col=x, file_name_original=image["file_name"])
            planned.append((entry, anns, source, (x, y, x + tw, y + th) if tile else None))

    labelled = [p for p in planned if p[1]]
    empty = [p for p in planned if not p[1]]
    if empty_fraction is not None:
        keep = len(empty) if empty_fraction >= 1 else round(len(labelled) * empty_fraction / (1 - empty_fraction))
        random.Random(seed).shuffle(empty)
        empty = empty[:keep]
    kept = sorted(labelled + empty, key=lambda p: p[0]["file_name"])
    names = Counter(p[0]["file_name"] for p in kept)
    if max(names.values(), default=1) > 1:
        raise ValueError(f"file names are not unique: {[n for n, c in names.items() if c > 1][:5]}")

    # Pass 2: write the images, one source image at a time.
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    by_source = defaultdict(list)
    for p in kept:
        by_source[p[2]].append(p)
    for source, items in by_source.items():
        pixels = None
        for entry, anns, _, crop in items:
            if crop is None:
                shutil.copy2(source, out / "images" / entry["file_name"])
            else:
                if pixels is None:
                    pixels = Image.open(source).convert("RGB")
                pixels.crop(crop).save(out / "images" / entry["file_name"])
    for i, (entry, anns, _, _) in enumerate(kept, 1):
        images.append({"id": i, **entry})
        annotations.extend({"image_id": i, **a} for a in anns)
    write_dataset(out, images, annotations, coco.get("categories", []), class_map,
                  {"source": str(labels_path), "tile": tile, "stride": stride, "min_area": min_area,
                   "min_fraction": min_fraction, "empty_fraction": empty_fraction})
    write_previews(out)
    print(f"Wrote {len(images)} images ({len(empty)} without labels, from "
          f"{len({e['group'] for e in images})} groups) with {len(annotations)} labels to {out}", file=sys.stderr)


# --- stats ----------------------------------------------------------------------------


def dataset_stats(path: Path) -> dict:
    """Images, groups, label counts per class and type, and defect sizes."""
    labels_path = path / "labels.json" if path.is_dir() else path
    classes = labels_path.parent / "classes.yaml"
    labels = load_labels(labels_path, load_class_map(classes if classes.exists() else None))
    per_type, per_class, rel_area, elongation = Counter(), Counter(), defaultdict(list), defaultdict(list)
    sides, n_defects = [], []
    for label in labels.values():
        sides.append(max(label["width"], label["height"]))
        n_defects.append(len(label["defects"]))
        for d in label["defects"]:
            per_type[d["type"]] += 1
            per_class[d["label_class"]] += 1
            rel_area[d["type"]].append(d["mask"].sum() / (label["width"] * label["height"]))
            x1, y1, x2, y2 = d["box"]
            elongation[d["type"]].append(max(x2 - x1, y2 - y1) / max(min(x2 - x1, y2 - y1), 1))
    total = sum(per_type.values()) or 1
    return {
        "images": len(labels),
        "groups": len({l["group"] for l in labels.values()}),
        "images_without_defects": sum(1 for n in n_defects if n == 0),
        "median_image_side": int(np.median(sides)) if sides else None,
        "defects_per_image": round(float(np.mean(n_defects)), 2) if n_defects else None,
        "defects_by_type": {t: per_type[t] for t in DEFECT_TYPES},
        "share_by_type": {t: round(per_type[t] / total, 3) for t in DEFECT_TYPES},
        "labels_by_class": dict(per_class.most_common()),
        "median_area_percent_by_type": {t: round(100 * float(np.median(v)), 3) for t, v in rel_area.items()},
        "median_elongation_by_type": {t: round(float(np.median(v)), 1) for t, v in elongation.items()},
    }


def print_stats(names: list[str], stats: list[dict]) -> None:
    rows = [("images", lambda s: s["images"]), ("groups (scenes / photos)", lambda s: s["groups"]),
            ("images without defects", lambda s: s["images_without_defects"]),
            ("median image side (px)", lambda s: s["median_image_side"]),
            ("defects per image", lambda s: s["defects_per_image"])]
    for t in DEFECT_TYPES:
        rows.append((f"{t}: labels", (lambda t: lambda s: s["defects_by_type"][t])(t)))
        rows.append((f"  share", (lambda t: lambda s: s["share_by_type"][t])(t)))
        rows.append((f"  median area (% image)", (lambda t: lambda s: s["median_area_percent_by_type"].get(t))(t)))
        rows.append((f"  median elongation", (lambda t: lambda s: s["median_elongation_by_type"].get(t))(t)))
    width = max(12, *(len(n) for n in names))
    print(f"{'':<26}" + "".join(f"{n:>{width + 2}}" for n in names))
    for name, get in rows:
        print(f"{name:<26}" + "".join(f"{'-' if get(s) is None else get(s):>{width + 2}}" for s in stats))


# --- agreement ------------------------------------------------------------------------


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if not sa or not sb:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a: list[float], b: list[float]) -> float | None:
    return pearson(_ranks(a), _ranks(b))


def kendall(a: list[float], b: list[float]) -> float | None:
    """Kendall's tau-b."""
    concordant = discordant = ties_a = ties_b = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                ties_a += 1
            elif db == 0:
                ties_b += 1
            elif (da > 0) == (db > 0):
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    return (concordant - discordant) / denominator if denominator else None


def _load_scores(eval_dir: Path, steps: list[str] | None) -> dict[str, dict]:
    scores = {}
    for f in sorted(eval_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        s = json.loads(f.read_text())
        if "per_image" in s:
            scores[s["run"]] = s
    if steps:
        missing = [s for s in steps if s not in scores]
        if missing:
            raise FileNotFoundError(f"{eval_dir}: no scores for step(s) {', '.join(missing)}")
        scores = {s: scores[s] for s in steps}
    if len(scores) < 2:
        raise ValueError(f"{eval_dir}: need the scores of at least two steps (material-vlm-eval --out)")
    return scores


def _gt_types(score: dict) -> list[str]:
    inst = score["defects"]["instance"]
    return [t for t in DEFECT_TYPES if inst[t]["tp"] + inst[t]["fn"]]


def paired_deltas(a: dict, b: dict, gt_types: list[str], n: int = 1000, seed: int = 0) -> dict:
    """95% intervals of headline(b) - headline(a) on the same images, drawing
    the same groups for both."""
    rows_a = {r["image"]: r for r in a["per_image"]}
    rows_b = {r["image"]: r for r in b["per_image"]}
    keys = sorted(set(rows_a) & set(rows_b))
    groups = defaultdict(list)
    for k in keys:
        groups[rows_a[k]["group"]].append(k)
    names = sorted(groups)
    rng = random.Random(seed)
    deltas = defaultdict(list)
    for _ in range(n):
        sample = [k for g in rng.choices(names, k=len(names)) for k in groups[g]]
        ha = headline([rows_a[k] for k in sample], gt_types)
        hb = headline([rows_b[k] for k in sample], gt_types)
        for metric in hb:
            if ha.get(metric) is not None and hb[metric] is not None:
                deltas[metric].append(hb[metric] - ha[metric])
    full_a = headline([rows_a[k] for k in keys], gt_types)
    full_b = headline([rows_b[k] for k in keys], gt_types)
    return {
        metric: {
            "delta": None if full_a.get(metric) is None or full_b[metric] is None else round(full_b[metric] - full_a[metric], 4),
            "ci95": percentile_interval(deltas[metric]),
        }
        for metric in full_b
    }


def _direction(d: dict) -> str:
    ci = d["ci95"]
    if d["delta"] is None or ci is None:
        return "?"
    return "up" if ci[0] > 0 else "down" if ci[1] < 0 else "flat"


def agreement(dirs: list[Path], names: list[str], steps: list[str] | None = None,
              metrics: tuple[str, ...] = HEADLINE, n: int = 1000, seed: int = 0) -> dict:
    """Compare how pipeline steps behave on two datasets.

    For each metric: its value per step on both datasets (with 95% intervals),
    the change of every step against the previous one (paired bootstrap), and
    whether the changes agree: both significantly in the same direction
    (agree), in opposite directions (contradict), or not both significant
    (inconclusive). Across steps: rank correlations of the values and the
    correlation of the changes, and the offset between the datasets."""
    scores = [_load_scores(d, steps) for d in dirs]
    common = [s for s in scores[0] if s in scores[1]]
    if len(common) < 2:
        raise ValueError("the two evaluation directories share fewer than two steps")
    types = [_gt_types(next(iter(sc.values()))) for sc in scores]
    shared_types = [t for t in DEFECT_TYPES if t in types[0] and t in types[1]]
    metrics = tuple(metrics) + tuple(f"recall_{t}" for t in shared_types)

    report = {"datasets": names, "steps": common, "shared_types": shared_types, "metrics": {}}
    for metric in metrics:
        values = [[sc[s]["headline"].get(metric) for s in common] for sc in scores]
        cis = [[sc[s]["headline_ci95"].get(metric) for s in common] for sc in scores]
        changes = []
        for prev, step in zip(common, common[1:]):
            d = [paired_deltas(sc[prev], sc[step], ty, n, seed)[metric] for sc, ty in zip(scores, types)]
            dirs_ = [_direction(x) for x in d]
            if "?" in dirs_:
                verdict = "?"
            elif dirs_[0] == dirs_[1] != "flat":
                verdict = "agree"
            elif {"up", "down"} == set(dirs_):
                verdict = "contradict"
            else:
                verdict = "inconclusive"
            same_sign = (None if d[0]["delta"] is None or d[1]["delta"] is None
                         else (d[0]["delta"] > 0) == (d[1]["delta"] > 0))
            changes.append({"step": step, "from": prev, "a": d[0], "b": d[1], "verdict": verdict, "same_sign": same_sign})
        ok = [i for i in range(len(common)) if values[0][i] is not None and values[1][i] is not None]
        va, vb = [values[0][i] for i in ok], [values[1][i] for i in ok]
        da = [c["a"]["delta"] for c in changes if c["a"]["delta"] is not None and c["b"]["delta"] is not None]
        db = [c["b"]["delta"] for c in changes if c["a"]["delta"] is not None and c["b"]["delta"] is not None]
        offsets = [y - x for x, y in zip(va, vb)]
        report["metrics"][metric] = {
            "values": {names[0]: values[0], names[1]: values[1]},
            "ci95": {names[0]: cis[0], names[1]: cis[1]},
            "changes": changes,
            "spearman_steps": _r(spearman(va, vb)),
            "kendall_steps": _r(kendall(va, vb)),
            "pearson_changes": _r(pearson(da, db)),
            "same_sign_changes": f"{sum(1 for c in changes if c['same_sign'])}/{sum(1 for c in changes if c['same_sign'] is not None)}",
            "verdicts": dict(Counter(c["verdict"] for c in changes)),
            "offset_mean": _r(float(np.mean(offsets)) if offsets else None),
            "offset_sd": _r(float(np.std(offsets)) if len(offsets) > 1 else None),
        }
    report["profile"] = _class_profiles(scores, names, common, shared_types)
    return report


def _class_profiles(scores, names, steps, types) -> dict:
    """Per step: correlation of the per-type recalls of the two datasets
    (do the same defect types come out easy and hard?)."""
    out = {}
    for s in steps:
        ra = [scores[0][s]["headline"].get(f"recall_{t}") for t in types]
        rb = [scores[1][s]["headline"].get(f"recall_{t}") for t in types]
        ok = [i for i in range(len(types)) if ra[i] is not None and rb[i] is not None]
        out[s] = {"recall": {names[0]: ra, names[1]: rb},
                  "spearman": _r(spearman([ra[i] for i in ok], [rb[i] for i in ok])) if len(ok) >= 3 else None}
    return out


def _r(value):
    return None if value is None else round(value, 3)


def _fmt(value, ci=None) -> str:
    if value is None:
        return "-"
    text = f"{value:.3f}"
    return f"{text} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else text


def agreement_markdown(report: dict) -> str:
    a, b = report["datasets"]
    lines = [f"# Agreement of pipeline steps: {a} vs {b}", "",
             f"Steps: {' → '.join(report['steps'])}. Defect types labelled in both: {', '.join(report['shared_types'])}.",
             "Intervals are 95% bootstrap intervals over groups (scenes / photos); changes are paired "
             "(the same images before and after a step).", "",
             "## Summary", "",
             "| metric | Spearman (steps) | Kendall | Pearson (changes) | same sign | agree / contradict / inconclusive | offset b−a (sd) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for metric, m in report["metrics"].items():
        v = m["verdicts"]
        lines.append(f"| {metric} | {_fmt(m['spearman_steps'])} | {_fmt(m['kendall_steps'])} | {_fmt(m['pearson_changes'])} "
                     f"| {m['same_sign_changes']} | {v.get('agree', 0)} / {v.get('contradict', 0)} / "
                     f"{v.get('inconclusive', 0) + v.get('?', 0)} | {_fmt(m['offset_mean'])} ({_fmt(m['offset_sd'])}) |")
    for metric, m in report["metrics"].items():
        lines += ["", f"## {metric}", "", f"| step | {a} | {b} | change {a} | change {b} | verdict |",
                  "| --- | --- | --- | --- | --- | --- |"]
        changes = {c["step"]: c for c in m["changes"]}
        for i, step in enumerate(report["steps"]):
            c = changes.get(step)
            lines.append(
                f"| {step} | {_fmt(m['values'][a][i], m['ci95'][a][i])} | {_fmt(m['values'][b][i], m['ci95'][b][i])} | "
                + (f"{_fmt(c['a']['delta'], c['a']['ci95'])} | {_fmt(c['b']['delta'], c['b']['ci95'])} | {c['verdict']} |"
                   if c else "| | |"))
    lines += ["", "## Per-type recall profile", "", f"| step | types | {a} | {b} | Spearman |", "| --- | --- | --- | --- | --- |"]
    for step, p in report["profile"].items():
        lines.append(f"| {step} | {', '.join(report['shared_types'])} | "
                     f"{', '.join(_fmt(x) for x in p['recall'][a])} | {', '.join(_fmt(x) for x in p['recall'][b])} | {_fmt(p['spearman'])} |")
    lines += ["", "Reading: the synthetic benchmark transfers if the steps that change the scores significantly do so "
              "in the same direction on both datasets (agree, no contradict) and the steps rank alike (Spearman "
              "near 1). A constant offset is expected and harmless; a changing offset means the datasets "
              "respond differently. With few steps the correlations are weak evidence on their own."]
    return "\n".join(lines) + "\n"


# --- cli ------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="material-vlm-bench", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-cif", help="sample labelled tiles from the CiF dataset")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", default="test_tiled", help="test_tiled (default), val_tiled, test_full, ...")
    p.add_argument("-n", type=int, default=600, help="number of tiles (default 600)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-parent", type=int, default=2, help="at most this many tiles of one photo (default 2)")
    p.add_argument("--empty-fraction", type=float, default=None,
                   help="share of tiles without labels (default: their share in the split)")
    p.add_argument("--max-files", type=int, default=None, help="read only the first parquet files (for a quick test)")

    p = sub.add_parser("prepare", help="bring a COCO dataset (e.g. synthetic renders) into the benchmark layout")
    p.add_argument("--labels", required=True, type=Path, help="COCO JSON")
    p.add_argument("--images", required=True, type=Path, nargs="+", help="directories with the images")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tile", type=int, default=None, help="cut into tiles of this size, like CiF (1024)")
    p.add_argument("--stride", type=int, default=None, help="tile stride (default 3/4 of the tile: 768 for 1024)")
    p.add_argument("--min-area", type=int, default=500, help="smallest label part kept in a tile (px, default 500)")
    p.add_argument("--min-fraction", type=float, default=0.05, help="smallest share of a label kept in a tile")
    p.add_argument("--empty-fraction", type=float, default=0.0,
                   help="share of images without labels (default 0, as in CiF; -1 keeps all)")
    p.add_argument("--class-map", type=Path, default=None, help="YAML: labelled class -> defect type or ignore")
    p.add_argument("--group-regex", default=None, help="regex on file names giving the scene, e.g. '^(scene_\\d+)'")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("stats", help="compare datasets")
    p.add_argument("datasets", nargs="+", type=Path, help="dataset directories or label files")
    p.add_argument("--names", nargs="+", default=None)

    p = sub.add_parser("agreement", help="do the pipeline steps behave alike on two datasets?")
    p.add_argument("evals", nargs=2, type=Path, help="two material-vlm-eval --out directories")
    p.add_argument("--names", nargs=2, default=None)
    p.add_argument("--steps", nargs="+", default=None, help="run names in order (default: alphabetical)")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", type=Path, default=None, help="directory for agreement.md and agreement.json")

    args = parser.parse_args(argv)
    if args.command == "fetch-cif":
        fetch_cif(args.out, args.split, args.n, args.seed, args.per_parent, args.empty_fraction, args.max_files)
    elif args.command == "prepare":
        prepare(args.labels, args.images, args.out, args.tile, args.stride, args.min_area, args.min_fraction,
                None if args.empty_fraction < 0 else args.empty_fraction, args.class_map, args.group_regex, args.seed)
    elif args.command == "stats":
        names = args.names or [d.name if d.is_dir() else d.stem for d in args.datasets]
        stats = [dataset_stats(d) for d in args.datasets]
        print_stats(names, stats)
    else:
        names = args.names or [d.name for d in args.evals]
        report = agreement(args.evals, names, args.steps, n=args.bootstrap)
        text = agreement_markdown(report)
        print(text)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "agreement.md").write_text(text)
            (args.out / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"Wrote {args.out}/agreement.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
