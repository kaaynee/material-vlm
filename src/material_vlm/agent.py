"""Design B: a tool-calling agent that decides the defects of an image.

Instead of the fixed verification of every candidate (design A), the VLM runs
a loop: it sees the image with the first pass's candidates numbered on it and
calls one tool per step until it finishes or runs out of steps, much like
Meta's SAM 3 Agent:

- ``segment``: SAM 3 with a short phrase; instances come back numbered (S1, ...)
- ``zoom``: a full-resolution close-up of a region
- ``examine``: candidates or instances as close-ups, plain and outlined
- ``keep`` / ``add``: record a defect (a candidate, an instance, or a new box)
- ``drop``: reject a candidate as a look-alike
- ``finish``

Boxes in the conversation are [x1, y1, x2, y2] normalized to 0-1000 of the
full image, the format of Qwen3-VL and Qwen3.5.
"""

from __future__ import annotations

import re

from PIL import Image

from .pipeline import _box_overlap, _contains, _downscale, verification_views
from .schema import SEVERITIES, VERIFY_DEFECT_TYPES, extract_json, normalize_defect_type, normalize_verify_label
from .visualize import DEFECT_COLORS, draw_overlay

AGENT_SYSTEM_PROMPT = """You are an expert in material condition assessment. You decide which defects are
really visible in an image: cracks, corrosion, biological_decay (moss, algae, lichen,
mold, fungi, rot) and other defects (spalling, efflorescence, missing material, ...).

A first automated pass proposed candidates C1, C2, ... They can be wrong: mortar
joints, edges, shadows, stains, dirt and paint often look like defects. They can also
be incomplete. Check them and look for what was missed, using the tools below.

Boxes are [x1, y1, x2, y2] normalized to 0-1000 of the full image.

Tools:
{tools}
Rules:
- Each reply: at most two short sentences of reasoning, then exactly one tool call:
  <tool>{{"name": "<tool>", "parameters": {{...}}}}</tool>
- Look closely (examine or zoom) before keeping or dropping anything that is not obvious.
- Decide every candidate with keep or drop before you finish.
- You have {steps} steps; candidates left undecided are kept as unverified."""

TOOLS = {
    "segment": '- segment {"phrase": "<short noun phrase, e.g. crack, rust, moss, algae>"}: SAM 3 finds all\n'
               '  instances in the image; they come back numbered S1, S2, ... on the image.',
    "zoom": '- zoom {"box": [x1, y1, x2, y2]}: a close-up of a region at full resolution.',
    "examine": '- examine {"ids": ["C1", "S2"]}: up to two candidates or instances as close-ups, each plain\n'
               '  and with the region outlined in magenta.',
    "keep": '- keep {"id": "C1", "type": "<crack|corrosion|biological_decay|other>", "severity": "<low|medium|high>",\n'
            '  "material": "M1"}: record a candidate or instance as a real defect (with the corrected type).',
    "add": '- add {"box": [x1, y1, x2, y2], "type": "...", "severity": "...", "material": "M1"}: record a\n'
           '  defect that no candidate or instance covers.',
    "drop": '- drop {"id": "C2", "label": "<joint_or_edge|surface_mark|nothing>", "reason": "..."}: the\n'
            '  candidate is not a defect.',
    "finish": '- finish {}: you are done.',
}

TOOL_PATTERN = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)
MAX_INSTANCES = 12


def parse_tool_call(text: str) -> dict | None:
    """The tool call in a reply as ``{"name", "parameters"}``, or None."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    match = TOOL_PATTERN.search(text)
    try:
        call = extract_json(match.group(1) if match else text)
    except ValueError:
        return None
    if not isinstance(call.get("name"), str):
        return None
    parameters = call.get("parameters", call.get("arguments", {}))
    return {"name": call["name"].strip().lower(), "parameters": parameters if isinstance(parameters, dict) else {}}


def to_norm(box: list[float], size: tuple[int, int]) -> list[int]:
    w, h = size
    return [round(box[0] * 1000 / w), round(box[1] * 1000 / h), round(box[2] * 1000 / w), round(box[3] * 1000 / h)]


def to_pixels(box, size: tuple[int, int]) -> list[float] | None:
    """A normalized box in pixels, or None if it is not a valid box."""
    if not (isinstance(box, list) and len(box) == 4):
        return None
    try:
        x1, y1, x2, y2 = (min(max(float(v), 0.0), 1000.0) for v in box)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    w, h = size
    if (x2 - x1) * w / 1000 < 2 or (y2 - y1) * h / 1000 < 2:
        return None
    return [round(x1 * w / 1000, 1), round(y1 * h / 1000, 1), round(x2 * w / 1000, 1), round(y2 * h / 1000, 1)]


class DefectAgent:
    """Runs the tool loop for one image. Regions are candidates (C), SAM 3
    instances (S) and added boxes (A); decisions map region ids to keep/drop."""

    def __init__(self, vlm, image: Image.Image, materials: list[dict], sam3=None, max_steps: int = 20,
                 max_images: int = 8, view_side: int = 1024, gen: dict | None = None):
        self.vlm, self.image, self.materials, self.sam3 = vlm, image, materials, sam3
        self.max_steps, self.max_images, self.view_side = max_steps, max_images, view_side
        self.gen = gen or {}
        self.regions: dict[str, dict] = {}
        self.decisions: dict[str, dict] = {}
        self.trace: list[dict] = []
        for i, m in enumerate(materials):
            for d in m["defects"]:
                if d["boxes"]:
                    self.regions[f"C{len(self.regions) + 1}"] = {
                        "boxes": d["boxes"], "mask": None, "type": d["type"], "material": i, "defect": d,
                    }
        self.n_instances = 0
        self.n_added = 0

    # --- tools ---------------------------------------------------------------

    def _view(self, image):
        return _downscale(image, self.view_side)

    def _material(self, value, box: list[float]) -> int | None:
        """A material index from "M2", else the smallest material containing the box center."""
        if isinstance(value, str) and re.fullmatch(r"[mM]\d+", value.strip()):
            index = int(value.strip()[1:]) - 1
            if 0 <= index < len(self.materials):
                return index
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        containing = [(min((b[2] - b[0]) * (b[3] - b[1]) for b in m["boxes"] if _contains(b, cx, cy)), i)
                      for i, m in enumerate(self.materials) if any(_contains(b, cx, cy) for b in m["boxes"])]
        return min(containing)[1] if containing else None

    def tool_segment(self, phrase="", **_):
        if self.sam3 is None:
            return "segment is not available in this run.", []
        phrase = str(phrase).strip()
        if not phrase:
            return 'segment needs a "phrase".', []
        detections = sorted(self.sam3.detect_concept(self.image, phrase), key=lambda d: -d["score"])[:MAX_INSTANCES]
        if not detections:
            return f"segment('{phrase}'): no instances found.", []
        items, lines = [], []
        for det in detections:
            self.n_instances += 1
            rid = f"S{self.n_instances}"
            self.regions[rid] = {"boxes": [det["box"]], "mask": det["mask"], "score": det["score"],
                                 "type": None, "phrase": phrase, "material": None}
            items.append({"boxes": [det["box"]], "mask": det["mask"], "color": (255, 0, 255), "label": rid})
            lines.append(f"{rid} box {to_norm(det['box'], self.image.size)} score {det['score']:.2f}")
        text = f"segment('{phrase}'): {len(detections)} instance(s), shown on the image:\n" + "\n".join(lines)
        return text, [self._view(draw_overlay(self.image, items))]

    def tool_zoom(self, box=None, **_):
        pixels = to_pixels(box, self.image.size)
        if pixels is None:
            return 'zoom needs a "box" [x1, y1, x2, y2] in 0-1000.', []
        crop = self.image.crop(tuple(round(v) for v in pixels))
        return f"Close-up of {to_norm(pixels, self.image.size)}:", [self._view(crop)]

    def tool_examine(self, ids=None, **_):
        ids = [ids] if isinstance(ids, str) else ids if isinstance(ids, list) else []
        ids = [str(i).strip().upper() for i in ids][:2]
        unknown = [i for i in ids if i not in self.regions]
        if not ids or unknown:
            return f"examine needs known ids (unknown: {unknown or 'none given'}).", []
        images, lines = [], []
        for rid in ids:
            region = self.regions[rid]
            images += list(verification_views(self.image, region["mask"], region["boxes"], 0.5, self.view_side))
            lines.append(f"{rid}: plain close-up, then the same with {rid} outlined")
        return "\n".join(lines), images

    @staticmethod
    def _defect_fields(params: dict) -> tuple[str, str]:
        """Defect type and severity of a keep or add call."""
        label = normalize_verify_label(params.get("type", ""))
        defect_type = VERIFY_DEFECT_TYPES.get(label) or normalize_defect_type(params.get("type", ""))
        severity = str(params.get("severity", "")).strip().lower()
        return defect_type, severity if severity in SEVERITIES else "unknown"

    def tool_keep(self, **params):
        rid = str(params.get("id", "")).strip().upper()
        if rid not in self.regions:
            return f"keep needs a known id, not '{rid}'.", []
        region = self.regions[rid]
        defect_type, severity = self._defect_fields(params)
        material = self._material(params.get("material"), region["boxes"][0])
        if material is None:
            material = region["material"]
        if material is None:
            return f"{rid} lies on no known material: name one, e.g. \"material\": \"M1\".", []
        self.decisions[rid] = {"action": "keep", "type": defect_type, "severity": severity, "material": material,
                               "reason": str(params.get("reason", ""))}
        return f"Kept {rid} as {defect_type} ({severity}) on M{material + 1}.", []

    def tool_add(self, **params):
        pixels = to_pixels(params.get("box"), self.image.size)
        if pixels is None:
            return 'add needs a "box" [x1, y1, x2, y2] in 0-1000.', []
        material = self._material(params.get("material"), pixels)
        if material is None:
            return 'The box lies on no known material: name one, e.g. "material": "M1".', []
        self.n_added += 1
        rid = f"A{self.n_added}"
        self.regions[rid] = {"boxes": [pixels], "mask": None, "type": None, "material": material}
        defect_type, severity = self._defect_fields(params)
        self.decisions[rid] = {"action": "keep", "type": defect_type, "severity": severity, "material": material,
                               "reason": str(params.get("reason", ""))}
        return f"Added {rid} as {defect_type} ({severity}) on M{material + 1}.", []

    def tool_drop(self, **params):
        rid = str(params.get("id", "")).strip().upper()
        if not rid.startswith("C") or rid not in self.regions:
            return f"drop needs a candidate id (C1, C2, ...), not '{rid}'; instances you do not keep are ignored.", []
        label = normalize_verify_label(params.get("label", "nothing"))
        if label in VERIFY_DEFECT_TYPES:
            return "drop is for regions that are not defects; to change the type use keep.", []
        if label == "unclear":
            label = "nothing"
        self.decisions[rid] = {"action": "drop", "label": label, "reason": str(params.get("reason", ""))}
        return f"Dropped {rid} ({label}).", []

    # --- loop ----------------------------------------------------------------

    def _first_message(self) -> dict:
        items = [
            {"boxes": r["boxes"], "mask": None, "color": DEFECT_COLORS[r["type"]], "label": rid}
            for rid, r in self.regions.items() if rid.startswith("C")
        ]
        materials = "\n".join(
            f"M{i + 1}: {m['name']} ({m.get('category', 'unknown')}), boxes "
            + ", ".join(str(to_norm(b, self.image.size)) for b in m["boxes"])
            for i, m in enumerate(self.materials)
        ) or "none"
        candidates = "\n".join(
            f"{rid}: {r['type']} ({r['defect']['severity']}) on M{r['material'] + 1}, box "
            f"{to_norm(r['boxes'][0], self.image.size)}: {r['defect'].get('description', '')}"
            for rid, r in self.regions.items()
        ) or "none"
        text = (f"The first image is the photo, the second shows the candidates.\n\nMaterials:\n{materials}\n\n"
                f"Candidates:\n{candidates}")
        return {"role": "user", "content": [
            {"type": "image", "image": self._view(self.image)},
            {"type": "image", "image": self._view(draw_overlay(self.image, items))},
            {"type": "text", "text": text},
        ]}

    def _prune(self, messages: list[dict]) -> None:
        """Drop the oldest tool-result images until at most ``max_images`` remain;
        the photo and candidate overview in the first message stay."""
        def images():
            return [(k, n) for k, msg in enumerate(messages) if isinstance(msg["content"], list)
                    for n, item in enumerate(msg["content"]) if item["type"] == "image"]
        found = images()
        while len(found) > self.max_images:
            k, n = next((k, n) for k, n in found if k > 1)
            messages[k]["content"][n] = {"type": "text", "text": "[earlier image removed]"}
            found = images()

    def run(self) -> None:
        tools = [name for name in TOOLS if name != "segment" or self.sam3 is not None]
        system = AGENT_SYSTEM_PROMPT.format(tools="\n".join(TOOLS[t] for t in tools), steps=self.max_steps)
        messages = [{"role": "system", "content": system}, self._first_message()]
        handlers = {name: getattr(self, f"tool_{name}") for name in tools if name != "finish"}
        for step in range(self.max_steps):
            reply = self.vlm.chat(messages, **self.gen)
            call = parse_tool_call(reply)
            if call is None:
                result, images = 'No tool call found. Reply with one <tool>{"name": ..., "parameters": {...}}</tool>.', []
            elif call["name"] == "finish":
                self.trace.append({"step": step + 1, "call": call, "result": "finished"})
                return
            elif call["name"] in handlers:
                try:
                    result, images = handlers[call["name"]](**call["parameters"])
                except TypeError:
                    result, images = f"Invalid parameters for {call['name']}.", []
            else:
                result, images = f"Unknown tool '{call['name']}'. Tools: {', '.join(tools)}.", []
            self.trace.append({"step": step + 1, "call": call or reply[:300], "result": result})
            remaining = self.max_steps - step - 1
            # Anything after the tool call is dropped from the history.
            if "</tool>" in reply:
                reply = reply.split("</tool>")[0] + "</tool>"
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": [
                *({"type": "image", "image": im} for im in images),
                {"type": "text", "text": f"{result}\n({remaining} step(s) left)"},
            ]})
            self._prune(messages)

    # --- result --------------------------------------------------------------

    def apply(self) -> tuple[dict, list[dict]]:
        """Apply the decisions to the materials in place.

        Kept candidates take the agent's type, severity and material; dropped
        ones are returned as rejected (with a ``verification`` like design A's);
        undecided ones stay with ``verified: None``. Kept instances and added
        boxes become new defects; a kept instance that overlaps a kept
        candidate of the same type gives that candidate its mask instead.
        Returns fixed masks ``{("defect", i, j): (mask, score)}`` and the
        rejected defects.
        """
        kept: list[list[tuple[dict, tuple | None]]] = [[] for _ in self.materials]
        rejected = []
        for i, m in enumerate(self.materials):
            for d in m["defects"]:
                d.setdefault("verified", None)
                d.setdefault("verification", None)
        for rid, region in self.regions.items():
            if not rid.startswith("C"):
                continue
            d, decision = region["defect"], self.decisions.get(rid)
            d["agent_id"] = rid
            if decision is None:
                continue
            original = d["type"]
            if decision["action"] == "drop":
                d["verified"] = False
                d["verification"] = {"label": decision["label"], "severity": "unknown",
                                     "reason": decision["reason"], "original_type": original}
                continue
            d["verified"] = True
            d["verification"] = {"label": decision["type"], "severity": decision["severity"],
                                 "reason": decision["reason"], "original_type": original}
            d["type"] = decision["type"]
            if decision["severity"] != "unknown":
                d["severity"] = decision["severity"]
            if decision["material"] != region["material"]:
                d["moved_from"] = self.materials[region["material"]]["name"]

        for i, m in enumerate(self.materials):
            for d in m["defects"]:
                if d["verified"] is False:
                    rejected.append({**d, "material": m["name"]})
                    continue
                region = self.regions.get(d.get("agent_id", ""))
                target = self.decisions[d["agent_id"]]["material"] if region and d["verified"] else i
                kept[target].append((d, None))

        for rid, region in self.regions.items():
            decision = self.decisions.get(rid)
            if rid.startswith("C") or decision is None or decision["action"] != "keep":
                continue
            entries = kept[decision["material"]]
            if region["mask"] is not None:
                twin = next((k for k, (d, mask) in enumerate(entries) if mask is None and d["type"] == decision["type"]
                             and d.get("verified") and any(_box_overlap(region["boxes"][0], b) >= 0.5 for b in d["boxes"])),
                            None)
                if twin is not None:
                    entries[twin] = (entries[twin][0], (region["mask"], region["score"]))
                    continue
            defect = {
                "type": decision["type"], "severity": decision["severity"],
                "description": f"found by the agent with SAM 3 ('{region['phrase']}')" if region["mask"] is not None
                else "added by the agent",
                "boxes": region["boxes"], "source": "agent_sam3" if region["mask"] is not None else "agent",
                "verified": True, "verification": None, "agent_id": rid,
            }
            entries.append((defect, (region["mask"], region["score"]) if region["mask"] is not None else None))

        fixed = {}
        for i, (m, entries) in enumerate(zip(self.materials, kept)):
            m["defects"] = [d for d, _ in entries]
            for j, (_, mask) in enumerate(entries):
                if mask is not None:
                    fixed[("defect", i, j)] = mask
        return fixed, rejected


def run_defect_agent(vlm, image, materials, sam3=None, max_steps=20, max_images=8, gen=None):
    """Run the agent on one image; returns (fixed masks, rejected defects, trace)."""
    agent = DefectAgent(vlm, image, materials, sam3, max_steps, max_images, gen=gen)
    agent.run()
    fixed, rejected = agent.apply()
    return fixed, rejected, agent.trace

