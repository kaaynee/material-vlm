"""Benchmark datasets, grouped bootstrap and the agreement study."""

import json
import random

import numpy as np
import pytest
from PIL import Image

from material_vlm.benchmark import (
    agreement,
    agreement_markdown,
    dataset_stats,
    kendall,
    prepare,
    rle_encode,
    select_tiles,
    spearman,
    tile_starts,
)
from material_vlm.evaluate import decode_segmentation, evaluate_run, load_class_map, load_labels


def test_rle_round_trip():
    rng = np.random.default_rng(0)
    for mask in (rng.random((37, 51)) > 0.6, np.ones((4, 5), bool), np.zeros((3, 3), bool)):
        rle = rle_encode(mask)
        assert (decode_segmentation(rle, None, *mask.shape) == mask).all()


def test_tile_starts_cover_the_image():
    assert tile_starts(1000, 1024, 768) == [0]
    assert tile_starts(2048, 1024, 768) == [0, 768, 1024]
    assert tile_starts(1792, 1024, 768) == [0, 768]


def _scene_dataset(root, scenes=2, views=2, size=(2048, 1536)):
    """Multi-view renders: scene_k/view_j.png, a crack polygon and a rust box per view."""
    images, annotations = [], []
    for k in range(scenes):
        for j in range(views):
            name = f"scene_{k}/view_{j}.png"
            (root / f"scene_{k}").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", size, (120 + 10 * j, 120, 120)).save(root / name)
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": name, "width": size[0], "height": size[1]})
            x = 100 + 50 * j
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                "segmentation": [[x, 100, x + 12, 100, x + 12, 900, x, 900]], "bbox": [x, 100, 12, 800]})
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 2,
                                "segmentation": [], "bbox": [1500, 1200, 200, 150]})
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 3,
                                "segmentation": [], "bbox": [1000, 1000, 10, 10]})  # 100 px: dropped in tiles
    categories = [{"id": 1, "name": "Hairline crack"}, {"id": 2, "name": "rust"}, {"id": 3, "name": "Graffiti"}]
    labels = root / "coco.json"
    labels.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    classes = root / "classes.yaml"
    classes.write_text("Hairline crack: crack\nrust: corrosion\nGraffiti: ignore\n")
    return labels, classes


def test_prepare_tiles_like_cif(tmp_path):
    labels, classes = _scene_dataset(tmp_path / "renders")
    out = tmp_path / "synth"
    prepare(labels, [tmp_path / "renders"], out, tile=1024, class_map_path=classes)
    coco = json.loads((out / "labels.json").read_text())
    # 2048x1536 -> 3 x 2 tiles per view; only tiles with labels are kept.
    names = {i["file_name"] for i in coco["images"]}
    assert "scene_0__view_0_0_0.png" in names and len(names) == len(coco["images"])
    assert {i["group"] for i in coco["images"]} == {"scene_0", "scene_1"}
    assert all((out / "images" / n).exists() for n in names)
    assert (out / "classes.yaml").exists() and list((out / "preview").glob("*.jpg"))

    loaded = load_labels(out / "labels.json", load_class_map(out / "classes.yaml"))
    tile = loaded["scene_0__view_0_0_0.png"]
    assert [d["type"] for d in tile["defects"]] == ["crack"]       # rust lies in another tile, graffiti ignored
    assert tile["defects"][0]["box"] == [100.0, 100.0, 113.0, 901.0]
    rust_tiles = [k for k, v in loaded.items() if any(d["type"] == "corrosion" for d in v["defects"])]
    # x 1500-1700 lies in the overlapping tiles starting at x 768 and 1024
    assert sorted({k.rsplit("view_", 1)[1][2:] for k in rust_tiles}) == ["512_1024.png", "512_768.png"]

    stats = dataset_stats(out)
    assert stats["groups"] == 2 and stats["defects_by_type"]["crack"] == 8 and stats["images_without_defects"] == 0


def test_prepare_without_tiles_keeps_whole_views(tmp_path):
    labels, classes = _scene_dataset(tmp_path / "renders", scenes=1, views=3, size=(320, 240))
    prepare(labels, [tmp_path / "renders"], tmp_path / "out", class_map_path=classes)
    coco = json.loads((tmp_path / "out" / "labels.json").read_text())
    assert sorted(i["file_name"] for i in coco["images"]) == ["scene_0__view_0.png", "scene_0__view_1.png", "scene_0__view_2.png"]
    assert {i["group"] for i in coco["images"]} == {"scene_0"}


def test_select_tiles_balances_classes_and_parents():
    rng = random.Random(1)
    rows = [{"classes": {2}, "parent": rng.randrange(50)} for _ in range(400)]
    rows += [{"classes": {5}, "parent": 100 + i} for i in range(15)]
    rows += [{"classes": set(), "parent": 200 + i} for i in range(85)]
    chosen = select_tiles(rows, 60, per_parent=2)
    assert len(chosen) == 60
    assert sum(1 for r in chosen if 5 in r["classes"]) == 15       # the rare class is taken whole
    assert sum(1 for r in chosen if not r["classes"]) == 10        # 85/500 of 60
    parents = [r["parent"] for r in chosen if r["classes"] == {2}]
    assert max(parents.count(p) for p in parents) <= 2


def test_rank_correlations():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert kendall([1, 2, 3], [1, 3, 2]) == pytest.approx(1 / 3)


# --- grouped evaluation and agreement --------------------------------------------------

def _labelled_dataset(root, n_groups=12, views=3):
    """Images with one crack and one rust label each, grouped by scene."""
    (root / "images").mkdir(parents=True)
    images, annotations = [], []
    for g in range(n_groups):
        for v in range(views):
            name = f"g{g}_v{v}.png"
            Image.new("RGB", (100, 100)).save(root / "images" / name)
            i = len(images) + 1
            images.append({"id": i, "file_name": name, "width": 100, "height": 100, "group": f"s{g}"})
            annotations.append({"id": 2 * i, "image_id": i, "category_id": 1, "bbox": [10, 10, 10, 60], "segmentation": []})
            annotations.append({"id": 2 * i + 1, "image_id": i, "category_id": 2, "bbox": [60, 60, 30, 30], "segmentation": []})
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "Net-Crack", "supercategory": "defect"}, {"id": 2, "name": "Rust"}]}
    (root / "labels.json").write_text(json.dumps(coco))
    return images


def _run(root, name, images, p_crack, p_rust, false_pos, seed):
    """A fake run finding each crack / rust label with the given probability."""
    rng = random.Random(seed)
    results = []
    for image in images:
        defects = []
        if rng.random() < p_crack:
            defects.append({"type": "crack", "severity": "low", "boxes": [[10, 12, 20, 70]]})
        if rng.random() < p_rust:
            defects.append({"type": "corrosion", "severity": "low", "boxes": [[60, 60, 88, 90]]})
        if rng.random() < false_pos:
            defects.append({"type": "crack", "severity": "low", "boxes": [[40, 0, 50, 10]]})
        results.append({"images": [str(root / "images" / image["file_name"])], "vlm_seconds": 1.0,
                        "analysis": {"materials": [{"name": "concrete", "defects": defects}]}})
    path = root / "runs" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"model_id": "fake", "results": results}))
    return path


def test_grouped_evaluation(tmp_path):
    images = _labelled_dataset(tmp_path)
    labels = load_labels(tmp_path / "labels.json")
    score = evaluate_run(_run(tmp_path, "a", images, 0.5, 1.0, 0.0, 0), labels)
    assert score["groups"] == 12 and len(score["per_image"]) == 36
    assert score["headline"]["recall_corrosion"] == 1.0
    low, high = score["headline_ci95"]["recall_crack"]
    assert low < score["headline"]["recall_crack"] < high
    assert score["defects"]["recall_by_label_class"]["net-crack"]["labels"] == 36


def _eval_dir(root, name, steps):
    images = _labelled_dataset(root)
    labels = load_labels(root / "labels.json")
    out = root / "eval"
    out.mkdir()
    for step, (p_crack, p_rust, fp) in steps.items():
        s = evaluate_run(_run(root, step, images, p_crack, p_rust, fp, seed=hash((name, step)) % 1000), labels)
        (out / f"{step}.json").write_text(json.dumps(s))
    return out


def test_agreement_detects_consistent_and_contradicting_steps(tmp_path):
    # Step 1 helps on both datasets; step 2 adds false positives on "real" only.
    real = _eval_dir(tmp_path / "real", "real", {"s0": (0.2, 0.3, 0.0), "s1": (0.9, 0.9, 0.0), "s2": (0.9, 0.9, 0.9)})
    synth = _eval_dir(tmp_path / "synth", "synth", {"s0": (0.3, 0.4, 0.0), "s1": (1.0, 1.0, 0.0), "s2": (1.0, 1.0, 0.0)})
    report = agreement([real, synth], ["real", "synth"], n=300)
    precision = report["metrics"]["precision"]
    f1 = report["metrics"]["f1"]
    assert report["shared_types"] == ["crack", "corrosion"]
    assert [c["verdict"] for c in f1["changes"]] == ["agree", "inconclusive"]
    assert precision["changes"][1]["a"]["ci95"][1] < 0 and precision["changes"][1]["b"]["delta"] == 0
    assert f1["offset_mean"] > 0
    text = agreement_markdown(report)
    assert "| f1 |" in text and "s0 → s1 → s2" in text
