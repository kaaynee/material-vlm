"""Tests for the later pipeline stages: vLLM client, mask assignment, condition
check, SAM 3 materials, tracking, report and evaluation."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from PIL import Image

from material_vlm.evaluate import decode_segmentation, evaluate_run, load_labels, rle_counts_from_string
from material_vlm.model import OpenAIVLM, generate_many
from material_vlm.pipeline import analyze, assign_defects_by_mask, check_conditions, segment_regions
from material_vlm.report import write_report
from material_vlm.tracking import link_defects


def _mask(shape, box):
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return mask


# --- vLLM client -------------------------------------------------------------------


@pytest.fixture
def fake_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            reply = json.dumps({"choices": [{"message": {"content": f" answer {len(requests)} "}}]})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(reply.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()


def test_openai_client_sends_images_and_bypasses_proxy(fake_server, monkeypatch):
    url, requests = fake_server
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # would fail if used
    vlm = OpenAIVLM("some/model", url, concurrency=4, processor=None)
    image = Image.new("RGB", (40, 20))
    text, sizes = vlm.generate([image, image], "prompt", system_prompt="sys", max_new_tokens=99, thinking=True)
    assert text.startswith("answer") and sizes == [(40, 20), (40, 20)]
    body = requests[0]
    assert body["model"] == "some/model" and body["max_tokens"] == 99
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    content = body["messages"][1]["content"]
    assert [c["type"] for c in content] == ["image_url", "image_url", "text"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")

    outputs = generate_many(vlm, [{"images": [image], "prompt": f"p{i}"} for i in range(6)])
    assert len(outputs) == 6 and len(requests) == 7


def test_generate_many_falls_back_to_generate():
    class Plain:
        def generate(self, images, prompt, **kwargs):
            return prompt.upper(), []

    assert [t for t, _ in generate_many(Plain(), [{"images": [], "prompt": "a"}, {"images": [], "prompt": "b"}])] == ["A", "B"]


# --- per-image result --------------------------------------------------------------


def test_defects_move_to_the_material_their_mask_lies_on():
    shape = (100, 200)
    wall = {"name": "brick wall", "boxes": [[0, 0, 200, 100]], "defects": [
        {"type": "corrosion", "boxes": [[150, 40, 170, 60]]},  # on the door
        {"type": "crack", "boxes": [[20, 20, 30, 80]]},        # on the wall
    ]}
    door = {"name": "steel door", "boxes": [[120, 0, 200, 100]], "defects": []}
    materials = [wall, door]
    masks = {
        ("material", 0): _mask(shape, (0, 0, 120, 100)),
        ("material", 1): _mask(shape, (120, 0, 200, 100)),
        ("defect", 0, 0): _mask(shape, (150, 40, 170, 60)),
        ("defect", 0, 1): _mask(shape, (20, 20, 30, 80)),
    }
    masks = assign_defects_by_mask(materials, masks, shape)
    assert [d["type"] for d in wall["defects"]] == ["crack"]
    assert [(d["type"], d["moved_from"]) for d in door["defects"]] == [("corrosion", "brick wall")]
    assert masks[("defect", 0, 0)][50, 25] and masks[("defect", 1, 0)][50, 160]
    assert ("defect", 0, 1) not in masks


@pytest.mark.parametrize("policy, expected", [
    ("vlm", ["poor", "good", "fair", "unknown"]),
    ("checked", ["fair", "poor", "fair", "unknown"]),
    ("defects", ["fair", "poor", "good", "unknown"]),
])
def test_condition_policies(policy, expected):
    materials = [
        {"name": "a", "condition": "poor", "defects": [{"severity": "low"}]},   # poor without evidence
        {"name": "b", "condition": "good", "defects": [{"severity": "high"}]},  # good despite a severe defect
        {"name": "c", "condition": "fair", "defects": []},
        {"name": "d", "condition": "unknown", "defects": []},
    ]
    check_conditions(materials, policy)
    assert [m["condition"] for m in materials] == expected
    assert [m["condition_check"] for m in materials] == ["vlm_worse", "vlm_better", "vlm_worse", "unknown"]
    assert [m["condition_vlm"] for m in materials] == ["poor", "good", "fair", "unknown"]
    check_conditions(materials, policy)  # idempotent: the model's answer is kept
    assert [m["condition"] for m in materials] == expected


class ConceptSAM3:
    def __init__(self, boxes):
        self.boxes = boxes  # concept -> boxes
        self.calls = []

    def detect_concept(self, image, concept):
        self.calls.append(concept)
        return [{"mask": _mask((image.height, image.width), b), "box": list(b), "score": 0.7, "concept": concept}
                for b in self.boxes.get(concept, [])]

    def detect(self, image, defect_type):
        return []


def test_sam3_material_masks_by_name_then_category():
    from tests.test_pipeline import FakeSegmenter

    image = Image.new("RGB", (100, 100))
    materials = [
        {"name": "Clay brick", "category": "masonry", "boxes": [[0, 0, 60, 100]], "defects": []},
        {"name": "zinc sheet", "category": "metal", "boxes": [[60, 0, 100, 100]], "defects": []},
        {"name": "glass", "category": "glass", "boxes": [[0, 0, 10, 10]], "defects": []},
    ]
    sam3 = ConceptSAM3({"clay brick": [(0, 0, 55, 100)], "metal": [(65, 0, 100, 100)], "glass": [(50, 50, 99, 99)]})
    masks = segment_regions(materials, image, FakeSegmenter(), material_segmenter=sam3)
    assert [m["mask_source"] for m in materials] == ["sam3", "sam3", "sam2"]  # glass: SAM 3 found it elsewhere
    assert materials[1]["mask_concept"] == "metal"
    assert masks[("material", 0)].sum() == 55 * 100
    assert sam3.calls.count("glass") == 1  # name and category are the same concept


# --- tracking ----------------------------------------------------------------------


def test_tracking_links_a_defect_across_shifted_frames(tmp_path):
    rng = np.random.default_rng(0)
    scene = (rng.random((360, 520)) * 255).astype(np.uint8)
    scene = np.kron(scene[::4, ::4], np.ones((4, 4), dtype=np.uint8))  # blocky texture with corners
    paths = []
    for k, (dx, dy) in enumerate([(0, 0), (30, 12), (60, 24)]):
        frame = scene[dy:dy + 300, dx:dx + 440]
        path = tmp_path / f"frame_{k}.png"
        Image.fromarray(frame).convert("RGB").save(path)
        paths.append(str(path))
    # The same crack at scene position (200, 100)-(230, 180) in every frame; a
    # corrosion spot only in frame 0, and a crack in frame 2 somewhere else.
    def record(path, defects):
        return {"images": [path], "analysis": {"materials": [{"name": "Brick", "condition": "fair", "defects": defects}]}}

    def crack(dx, dy):
        return {"type": "crack", "severity": "low", "boxes": [[200 - dx, 100 - dy, 230 - dx, 180 - dy]]}

    results = [
        record(paths[0], [crack(0, 0), {"type": "corrosion", "severity": "high", "boxes": [[20, 20, 40, 40]]}]),
        {"images": [paths[1]], "analysis": None},  # unparsed frame is skipped
        record(paths[2], [{**crack(60, 24), "severity": "medium"},
                          {"type": "crack", "severity": "low", "boxes": [[380, 250, 420, 290]]}]),
    ]
    tracks = link_defects(results, max_gap=2)
    by_frames = sorted((t["frames"], t["type"], t["max_severity"]) for t in tracks)
    assert by_frames == [(1, "corrosion", "high"), (1, "crack", "low"), (2, "crack", "medium")]
    first, second = results[0]["analysis"]["materials"][0]["defects"][0], results[2]["analysis"]["materials"][0]["defects"][0]
    assert first["track_id"] == second["track_id"]

    from material_vlm.pipeline import overview

    (brick,) = overview(results, tracks)
    assert brick["defects"] == {"crack": 3, "corrosion": 1}
    assert brick["unique_defects"] == {"crack": 2, "corrosion": 1}


# --- full run, report --------------------------------------------------------------


def test_full_run_writes_report(tmp_path):
    from tests.test_pipeline import THREE_DEFECTS, FakeSegmenter, VerifyVLM

    path = tmp_path / "wall.png"
    Image.new("RGB", (200, 100)).save(path)
    verdicts = [json.dumps({"label": "crack", "severity": "high"}), json.dumps({"label": "joint"}),
                json.dumps({"label": "moss", "severity": "low"})]
    results = analyze(VerifyVLM(json.dumps(THREE_DEFECTS), verdicts), [path], "prompt",
                      segmenter=FakeSegmenter(), verify=True, assign_by_mask=True,
                      condition_policy="checked", artifacts_dir=tmp_path / "run")
    brick = results[0]["analysis"]["materials"][0]
    assert brick["condition_vlm"] == "poor" and brick["condition"] == "poor"  # a high-severity crack remains
    assert brick["condition_check"] == "consistent"
    payload = {"model_id": "m", "config": {"verify": True}, "overview": [], "results": results}
    report = write_report(payload, tmp_path / "run" / "report.html")
    text = report.read_text()
    assert "joint_or_edge" in text and "overlays/0000_wall_defects.jpg" in text
    assert "<script" not in text


# --- evaluation --------------------------------------------------------------------


def test_rle_decoding_matches_pycocotools():
    mask_util = pytest.importorskip("pycocotools.mask")
    rng = np.random.default_rng(1)
    mask = np.asfortranarray((rng.random((37, 53)) > 0.6).astype(np.uint8))
    rle = mask_util.encode(mask)
    compressed = {"size": rle["size"], "counts": rle["counts"].decode()}
    assert (decode_segmentation(compressed, None, 37, 53) == mask.astype(bool)).all()
    counts = rle_counts_from_string(compressed["counts"])
    assert (decode_segmentation({"size": [37, 53], "counts": counts}, None, 37, 53) == mask.astype(bool)).all()


def test_polygon_and_box_segmentations():
    square = decode_segmentation([[10, 10, 30, 10, 30, 20, 10, 20]], None, 40, 40)
    assert square[15, 20] and not square[25, 20]
    assert decode_segmentation(None, [5, 5, 10, 4], 40, 40).sum() == 40


def test_evaluate_run(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "site/frame_a.jpg", "width": 100, "height": 100},
                   {"id": 2, "file_name": "frame_b.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "crack"}, {"id": 2, "name": "rust"},
                       {"id": 3, "name": "brick", "supercategory": "material"}, {"id": 4, "name": "steel"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "segmentation": [[10, 10, 20, 10, 20, 60, 10, 60]],
             "attributes": {"severity": "medium"}},
            {"image_id": 1, "category_id": 2, "bbox": [60, 60, 20, 20]},
            {"image_id": 1, "category_id": 3, "bbox": [0, 0, 50, 100], "attributes": {"condition": "fair"}},
            {"image_id": 1, "category_id": 4, "bbox": [50, 0, 50, 100], "attributes": {"condition": "poor"}},
            {"image_id": 2, "category_id": 3, "bbox": [0, 0, 100, 100], "attributes": {"condition": "good"}},
        ],
    }
    gt = tmp_path / "labels.json"
    gt.write_text(json.dumps(coco))
    labels = load_labels(gt)
    assert [d["type"] for d in labels["frame_a.jpg"]["defects"]] == ["crack", "corrosion"]

    run = {"model_id": "m", "results": [
        {"images": ["data/frame_a.jpg"], "vlm_seconds": 2.0, "analysis": {"materials": [
            {"name": "clay brick", "category": "masonry", "boxes": [[0, 0, 50, 100]], "condition": "fair",
             "condition_vlm": "poor", "condition_from_defects": "fair",
             "defects": [{"type": "crack", "severity": "low", "source": "vlm", "boxes": [[9, 11, 21, 58]]},
                         {"type": "crack", "severity": "low", "source": "zoom", "boxes": [[30, 80, 40, 90]]}]},
            {"name": "galvanized steel", "category": "metal", "boxes": [[50, 0, 100, 100]], "condition": "good",
             "defects": []},
            {"name": "timber", "category": "wood", "boxes": [[0, 0, 5, 5]], "condition": "good", "defects": []},
        ]}, "rejected_defects": [{"type": "corrosion", "boxes": [[61, 59, 79, 81]], "verification": {"label": "nothing"}}]},
        {"images": ["frame_b.jpg"], "analysis": None, "parse_error": "x"},
    ]}
    pred = tmp_path / "run.json"
    pred.write_text(json.dumps(run))
    scores = evaluate_run(pred, labels, iou=0.3)

    inst = scores["defects"]["instance"]
    assert (inst["crack"]["tp"], inst["crack"]["fp"], inst["crack"]["fn"]) == (1, 1, 0)
    assert (inst["corrosion"]["tp"], inst["corrosion"]["fn"]) == (0, 1)
    assert inst["all"]["precision"] == 0.5 and inst["all"]["recall"] == 0.5
    assert scores["defects"]["precision_by_source"] == {"vlm": 1.0, "zoom": 0.0}
    assert scores["defects"]["presence"]["crack"]["f1"] == 1.0
    assert scores["defects"]["pixel"]["crack"]["recall_tol"] == 1.0
    assert scores["verification"] == {"real_defect": 1}  # the rust was real
    assert scores["materials"]["brick"]["tp"] == 1 and scores["materials"]["brick"]["fn"] == 1  # frame_b unparsed
    assert scores["materials"]["brick"]["mask_iou"] == 0.3333  # 50x100 predicted vs 50x100 + 100x100 labelled
    assert scores["unmatched_material_names"] == {"timber": 1}
    cond = scores["condition"]
    assert cond["condition"]["correct"] == 1 and cond["condition"]["wrong"] == 1 and cond["condition"]["missed"] == 1
    assert cond["condition_vlm"]["correct"] == 0
    assert scores["condition_confusion"] == {"fair->fair": 1, "poor->good": 1}
    assert scores["unparsed_images"] == 1 and scores["seconds_per_image"] == 2.0


# --- design B: defect agent --------------------------------------------------------

from material_vlm.agent import parse_tool_call  # noqa: E402


class ScriptedAgentVLM:
    """First pass from ``answer``; the agent's replies come from ``script`` in order."""

    def __init__(self, answer, script):
        self.answer = answer
        self.script = list(script)
        self.image_counts = []

    def generate(self, images, prompt, **kwargs):
        return self.answer, [im.size for im in images]

    def chat(self, messages, **kwargs):
        self.image_counts.append(sum(
            1 for m in messages if isinstance(m["content"], list) for c in m["content"] if c["type"] == "image"))
        return self.script.pop(0)


def _call(name, **parameters):
    return f'Let me check. <tool>{json.dumps({"name": name, "parameters": parameters})}</tool> trailing text'


def test_parse_tool_call_variants():
    assert parse_tool_call(_call("zoom", box=[1, 2, 3, 4])) == {"name": "zoom", "parameters": {"box": [1, 2, 3, 4]}}
    assert parse_tool_call('<think>hmm {"x": 1}</think>{"name": "Finish"}') == {"name": "finish", "parameters": {}}
    assert parse_tool_call("I am done.") is None


def test_defect_agent_runs_tools_and_applies_decisions(tmp_path):
    from tests.test_pipeline import THREE_DEFECTS, FakeSegmenter

    path = tmp_path / "wall.png"
    Image.new("RGB", (200, 100), "gray").save(path)
    script = [
        _call("examine", ids=["C1", "c2"]),
        "Not sure yet.",                                    # no tool call: costs a step
        _call("drop", id="C2", label="mortar joint", reason="straight horizontal line"),
        _call("keep", id="C1", type="crack", severity="high", material="M1"),
        _call("segment", phrase="rust"),
        _call("keep", id="S1", type="rust", severity="medium"),
        _call("add", box=[25, 600, 250, 900], type="spalling", severity="low"),
        _call("drop", id="S1", label="nothing"),          # instances cannot be dropped
        _call("finish"),
    ]
    vlm = ScriptedAgentVLM(json.dumps(THREE_DEFECTS), script)
    sam3 = ConceptSAM3({"rust": [(60, 60, 80, 80)]})
    record = analyze(vlm, [path], "prompt", segmenter=FakeSegmenter(), defect_segmenter=sam3,
                     discover=True, defect_agent=True, agent_max_images=6, artifacts_dir=tmp_path / "run")[0]

    assert vlm.script == [] and record["agent_steps"] == 9
    assert vlm.image_counts[1] == 6  # photo + overview + 4 close-ups from examine
    assert max(vlm.image_counts) <= 6
    assert "No tool call" in record["agent_trace"][1]["result"]
    assert "candidate id" in record["agent_trace"][7]["result"]  # instances cannot be dropped

    defects = record["analysis"]["materials"][0]["defects"]
    summary = [(d["type"], d["severity"], d.get("source", "vlm"), d["verified"]) for d in defects]
    assert summary == [
        ("crack", "high", "vlm", True),                    # C1 kept
        ("biological_decay", "low", "vlm", None),         # C3 undecided
        ("other", "unknown", "vlm", None),                # no boxes: never a candidate
        ("corrosion", "medium", "agent_sam3", True),      # S1 kept with its SAM 3 mask
        ("other", "low", "agent", True),                  # added box
    ]
    assert defects[3]["mask_source"] == "sam3" and defects[3]["area_fraction"] == 400 / 20000
    assert defects[4]["boxes"] == [[5.0, 60.0, 50.0, 90.0]]
    (dropped,) = record["rejected_defects"]
    assert (dropped["verification"]["label"], dropped["verification"]["original_type"]) == ("joint_or_edge", "crack")
    assert "rejected" in record["overlays"]


def test_agent_instance_gives_its_mask_to_a_kept_candidate(tmp_path):
    from tests.test_pipeline import FakeSegmenter

    path = tmp_path / "wall.png"
    Image.new("RGB", (200, 100)).save(path)
    answer = {"materials": [{"name": "brick", "boxes": [[0, 0, 200, 100]], "condition": "fair",
                             "defects": [{"type": "crack", "severity": "low", "boxes": [[10, 10, 20, 50]]}]}]}
    script = [_call("segment", phrase="crack"), _call("keep", id="C1", type="crack", severity="low"),
              _call("keep", id="S1", type="crack", severity="low")]  # steps run out: no finish needed
    sam3 = ConceptSAM3({"crack": [(11, 12, 19, 48)]})
    record = analyze(ScriptedAgentVLM(json.dumps(answer), script), [path], "prompt", segmenter=FakeSegmenter(),
                     defect_segmenter=sam3, defect_agent=True, agent_max_steps=3)[0]
    (crack,) = record["analysis"]["materials"][0]["defects"]
    assert crack["mask_source"] == "sam3" and crack["area_fraction"] == 8 * 36 / 20000


def test_verify_and_agent_are_exclusive(tmp_path):
    with pytest.raises(ValueError):
        analyze(None, [tmp_path / "x.png"], "prompt", verify=True, defect_agent=True)
