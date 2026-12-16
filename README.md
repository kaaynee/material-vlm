# material-vlm

Recognition pipeline that takes a prompt and a set of images and uses a
vision-language model (VLM) to report which materials are visible and what
condition they are in.

The model runs locally through Hugging Face `transformers` or a vLLM server
(default: `Qwen/Qwen2.5-VL-7B-Instruct`), so it can run on an Euler GPU node
without any external API. Per image it produces a JSON analysis, pixel masks
for every material and defect (via SAM 2 / SAM 3) and overlay images showing
where everything was detected; per run an HTML report. `material-vlm-eval`
scores runs against labelled images.

```
video -> frames -> scene pass (VLM) -> material masks -> defect candidates -> verification
      -> per-image result -> defects linked across frames -> JSON, overlays, report
                                                 evaluation against labels: material-vlm-eval
```

## Layout

```
configs/default.yaml      model, prompt file and generation settings (baseline)
configs/enhanced.yaml     quick wins: enhanced prompt, zoom pass, SAM 3 defects
configs/verify.yaml       verification of defect candidates
configs/full.yaml         every stage switched on (design A)
configs/agent.yaml        design B: a tool-calling agent instead of verification
configs/ladder/           design A built up stage by stage, for the benchmark study
configs/models/           one file per model
prompts/                  task prompts
src/material_vlm/
  cli.py                  command line entry point
  pipeline.py             image loading, prompt + images -> analysis, all per-image stages
  frames.py               frame extraction from videos
  agent.py                design B: tool-calling defect agent
  tracking.py             linking the same defect across frames
  report.py               HTML report of a run
  evaluate.py             scoring runs against labelled images
  benchmark.py            benchmark datasets (CiF, synthetic renders), agreement study
  compare.py              side-by-side comparison of runs
  model.py                VLM backends: Hugging Face in-process, vLLM server
  schema.py               output schema, system prompts, JSON parsing
  segmentation.py         SAM 2 masks from boxes, SAM 3 from text, box coordinates
  visualize.py            overlay images
scripts/euler/
  env.sh                  modules, venv location, HF cache location
  setup_env.sh            one-time environment setup
  setup_vllm.sh           optional: separate environment with vLLM
  analyze.sbatch          Slurm job
  analyze_vllm.sbatch     Slurm job that serves the VLM with vLLM
  compare.sh              one job per model in configs/models/
  download.sbatch         fetch model weights on a CPU node
  fetch_cif.sbatch        sample the CiF benchmark set on a CPU node
  ladder.sh               design-A ladder on benchmark datasets, one job per model
  ladder.sbatch           the ladder job (vLLM served once for all runs)
  vllm_server.sh          starting vLLM inside a job (used by the vLLM jobs)
  resources.sh            GPUs and memory per model
tests/                    tests that run without a GPU or model download
```

## Setup on Euler

```bash
ssh <nethz>@euler.ethz.ch
git clone <repo-url> material-vlm && cd material-vlm
bash scripts/euler/setup_env.sh
```

This loads the modules in `scripts/euler/env.sh`, creates `.venv` in the
repository and installs the package. The Hugging Face cache is placed in
`$SCRATCH/hf_cache`; override `HF_HOME` or `VENV_DIR` before running the
script to change the locations.

## Running

### Images from a video

Extract one frame per second (the sharpest frame of each second is kept):

```bash
material-vlm-frames data/videos/site.mp4 --out data/frames/site --every 1.0
```

`--max-frames` limits the count and `--no-sharpest` keeps the first frame of
each interval instead. This runs on CPU, so a login node or your laptop is fine.

### Analysis

Put images in `data/` (ignored by git) and submit from the repository root:

```bash
sbatch scripts/euler/analyze.sbatch --images data/images --output outputs/run.json
```

Arguments after the script name are passed to `material-vlm`, on top of
`configs/default.yaml`:

```bash
# custom prompt
sbatch scripts/euler/analyze.sbatch --images data/images --output outputs/facade.json \
    --prompt "Focus on the facade cladding and describe any weathering."

# several views of the same object in one request
sbatch scripts/euler/analyze.sbatch --images data/object_01 --joint --output outputs/object_01.json
```

Logs go to `logs/`. The first run downloads the model weights (about 17 GB
for the default model).

For interactive debugging:

```bash
srun --gpus=1 --gres=gpumem:24g --cpus-per-task=4 --mem-per-cpu=8G --time=01:00:00 --pty bash
source scripts/euler/env.sh && source "$VENV_DIR/bin/activate"
material-vlm --config configs/default.yaml --images data/images/example.jpg
```

### Comparing models

Per-model settings live in `configs/models/` and are layered on top of
`configs/default.yaml` with a second `--config`. `scripts/euler/compare.sh`
submits one job per model, requesting the GPUs each one needs:

| Set | Config | Parameters | GPUs |
| --- | --- | --- | --- |
| `small` | `qwen2.5-vl-7b` | 8B | 1 x 24 GB |
| | `qwen3-vl-8b` | 9B | 1 x 24 GB |
| | `qwen3.5-9b` | 10B | 1 x 32 GB |
| `large` | `qwen2.5-vl-72b` | 73B | 2 x 80 GB |
| | `qwen3-vl-32b` | 33B | 1 x 80 GB |
| | `qwen3.5-27b` | 28B | 1 x 80 GB |
| `moe` | `qwen3-vl-30b-a3b` | 31B (3B active) | 1 x 80 GB |
| | `qwen3.5-35b-a3b` | 36B (3B active) | 2 x 80 GB |
| | `qwen3.5-122b-a10b` | 125B (10B active) | 4 x 80 GB |

Qwen2.5-VL boxes are in pixels of the resized model input; Qwen3-VL and
Qwen3.5 use 0-1000 normalized coordinates. The configs set this.

Download the weights first on a CPU node (the large set is about 300 GB in
`$SCRATCH/hf_cache`), then submit and compare:

```bash
sbatch scripts/euler/download.sbatch qwen2.5-vl-72b qwen3-vl-32b qwen3.5-27b
bash scripts/euler/compare.sh data/frames/site site large
material-vlm-compare outputs/site/*.json --out outputs/site/comparison
```

`compare.sh` also takes a quoted list of configs instead of a set name, and
passes any further arguments to `material-vlm`. The comparison writes one
side-by-side image per input image and a `summary.json` with parse rate,
materials per image, defect counts, mean mask score and seconds per image.

If you set up the environment before Qwen3.5 support was added, run
`pip install -e ".[dev,qwen35]"` for its fast kernels.

Qwen3.5 reasons in a `<think>` block by default. This is turned off in its
configs so the models are compared on equal terms; `--thinking --max-new-tokens 8192`
turns it on (much slower, may improve condition assessment).

### Quick wins: enhanced settings

`configs/enhanced.yaml` turns on improvements that need no training. Layer it
after the model config:

```bash
sbatch --gpus=1 --gres=gpumem:80g --time=08:00:00 scripts/euler/analyze.sbatch \
    --config configs/models/qwen3-vl-32b.yaml --config configs/enhanced.yaml \
    --images data/frames/site --output outputs/site_enhanced/qwen3-vl-32b.json

# or for a whole model set
bash scripts/euler/compare.sh data/frames/site site_enhanced large --config configs/enhanced.yaml
```

| Setting | Effect | Cost |
| --- | --- | --- |
| `prompt_file: prompts/enhanced.txt` | Defines the condition scale, each defect type and common confusions (joints vs. cracks, dirt vs. algae) | none |
| `max_image_side: 1792` | Full-image pass at higher resolution | slower, more GPU memory |
| `zoom_tiles: 2` | Searches 2 x 2 overlapping full-resolution crops for small defects; new ones are merged in, duplicates dropped | 5 VLM calls per image instead of 1 |
| `defect_segmenter: sam3` | Masks for cracks, rust and biological growth from text-prompted SAM 3 instead of a box, where SAM 3 agrees with the VLM's box | ~1 s per image |
| `sam3_discover: true` | Adds SAM 3 detections the VLM missed, if they lie on a detected material | none extra |

Every defect records where it came from in `source` (`vlm`, `zoom` or `sam3`)
and how its mask was made in `mask_source` (`sam3` or `sam2`); the defect
overlay labels zoom and SAM 3 findings. That makes it easy to check whether
each addition helps or only adds false positives. Time limits need to be raised
accordingly, since the zoom pass makes each image about five times slower.

SAM 3 (`facebook/sam3`) is gated. Request access on its Hugging Face page, then
on Euler run `hf auth login` once (or set `HF_TOKEN`) before downloading.

The output JSON also contains an `overview`: every material seen across the
images, in how many images it appeared, its condition counts, worst condition
and defect counts. This is useful for frames of a video.

### Verification of defect candidates

`configs/verify.yaml` adds a verification step after segmentation. Every defect
candidate, whether it comes from the VLM, the zoom pass or SAM 3, is shown to the
VLM again as a close-up crop. The model gets two images, the plain crop and the
same crop with the region outlined, and classifies the region without being told
the original guess. The answer is either a defect type (`crack`, `corrosion`,
`biological_decay`, `other_defect`) or a look-alike (`joint_or_edge`,
`surface_mark` for shadow, dirt, stains or paint, or `nothing`).

- **Accepted:** the candidate stays, with the verifier's type and severity.
- **Rejected:** a look-alike is moved to `rejected_defects` and drawn in gray in
  the `*_rejected.jpg` overlay.
- **Unverified:** a candidate without boxes, beyond `verify_max_per_image`, or
  with an unusable answer is kept with `verified: null`.

Layer it last. To measure its effect, run it next to the same settings without
it, on the same images:

```bash
bash scripts/euler/compare.sh data/frames/site site_enhanced large --config configs/enhanced.yaml
bash scripts/euler/compare.sh data/frames/site site_verified large \
    --config configs/enhanced.yaml --config configs/verify.yaml
material-vlm-compare outputs/site_enhanced/qwen3-vl-32b.json outputs/site_verified/qwen3-vl-32b.json \
    --out outputs/site_verified/vs_enhanced
```

The comparison adds a row with the rejected defects, and `summary.json` counts
rejections as `<original type>-><label>`. Verification adds one short VLM call
per candidate (typically 5-30 per image with the enhanced settings), so raise
time limits with `TIME_LIMIT=12:00:00 bash scripts/euler/compare.sh ...`.

### The whole pipeline

`configs/full.yaml` switches on every stage, including the enhanced settings and
verification:

```bash
sbatch --gpus=1 --gres=gpumem:80g --time=12:00:00 scripts/euler/analyze.sbatch \
    --config configs/models/qwen3-vl-32b.yaml --config configs/full.yaml \
    --images data/frames/site --output outputs/site_full/qwen3-vl-32b.json
# or one job per model
TIME_LIMIT=12:00:00 bash scripts/euler/compare.sh data/frames/site site_full large --config configs/full.yaml
```

| Stage | What happens | Setting |
| --- | --- | --- |
| 0 Frames | sharpest frame per interval | `material-vlm-frames` |
| 1 Scene pass | VLM: materials, boxes, condition, first defects | `prompt_file`, `max_image_side` |
| 2 Material masks | SAM 2 from the VLM's boxes, or SAM 3 from the material name | `material_segmenter: sam2 \| sam3` |
| 3 Defect candidates | VLM boxes, 2 x 2 zoom crops, SAM 3 text prompts | `zoom_tiles`, `defect_segmenter`, `sam3_discover` |
| 4 Verification | every candidate checked on a crop, look-alikes dropped | `verify` |
| 5 Per-image result | defects moved to the material their mask lies on; condition checked against the defects | `assign_by_mask`, `condition_policy` |
| 6 Across frames | the same defect in consecutive frames linked, counted once | `track` |
| 7 Output | JSON, masks, overlays, `report.html` | `report` |

**Stage 5.** The box rules that assign defects while merging only see boxes.
With `assign_by_mask`, a defect moves to another material if at least half of its
mask lies on that material's mask (`moved_from` records the original). Every
material also gets `condition_vlm` (the model's answer), `condition_from_defects`
(none: good; only low/medium/unknown severity: fair; any high: poor, following
the scale in `prompts/enhanced.txt`) and `condition_check`. `condition_policy`
sets the final `condition`: `vlm` (default), `checked` ("poor" needs a defect of
at least medium severity, and a defect worse than the model's answer raises it)
or `defects`.

**Stage 6.** Consecutive frames are registered with a homography (ORB features
and RANSAC), which is exact for flat surfaces such as walls and approximate
otherwise. A defect's boxes are warped into the next frames (up to
`track_max_gap`) and linked to defects of the same type they overlap
(`track_min_iou`). The output gets `tracks` (one entry per unique defect with
its frames, material, worst severity and sources), every defect a `track_id`,
and the overview `unique_defects` next to the per-frame `defects` sightings.
Frames are taken in file-name order, which is time order for
`material-vlm-frames`. Frames that cannot be registered, e.g. after a cut,
start new tracks.

**Stage 7.** `report.html` next to the overlays lists the materials with their
worst condition and defect counts, the tracked defects, and every image with its
overlays and findings. `material-vlm-report outputs/run.json` rebuilds it.

### Design B: defect agent

`configs/agent.yaml` replaces the fixed verification (design A) with an agent:
per image, the VLM sees the photo with the first pass's candidates numbered on it
(C1, C2, ...) and calls one tool per step, like Meta's SAM 3 Agent:

| Tool | What it does |
| --- | --- |
| `segment {"phrase"}` | SAM 3 finds all instances of a phrase ("crack", "rust", "moss"); they come back numbered S1, S2, ... on the image |
| `zoom {"box"}` | full-resolution close-up of a region |
| `examine {"ids"}` | up to two candidates or instances as close-ups, plain and outlined |
| `keep {"id", "type", "severity", "material"}` | record a candidate or instance as a defect, with the corrected type |
| `add {"box", "type", "severity", "material"}` | record a defect nothing else covers |
| `drop {"id", "label", "reason"}` | reject a candidate as `joint_or_edge`, `surface_mark` or `nothing` |
| `finish {}` | done; undecided candidates stay with `verified: null` |

Everything else is identical to `configs/full.yaml`, so the two designs compare
directly. Layer it last:

```bash
# design A and design B on the same frames, then score both
BACKEND=vllm TIME_LIMIT=12:00:00 bash scripts/euler/compare.sh data/frames/site site_A "qwen3-vl-32b" \
    --config configs/full.yaml
BACKEND=vllm TIME_LIMIT=12:00:00 bash scripts/euler/compare.sh data/frames/site site_B "qwen3-vl-32b" \
    --config configs/full.yaml --config configs/agent.yaml
material-vlm-eval --gt data/labels/site.json outputs/site_A/qwen3-vl-32b.json \
    outputs/site_B/qwen3-vl-32b.json --out outputs/eval_A_vs_B
```

- Boxes in the conversation are normalized to 0-1000, the format of Qwen3-VL and
  Qwen3.5; tool use needs a large model (Qwen3-VL-32B or Qwen3.5-27B).
- The `segment` tool needs SAM 3; without it the agent works with zoom and examine.
- Each image takes up to `agent_max_steps` (20) calls that cannot be batched, since
  each depends on the previous one, so expect it to be slower than design A.
- Dropped candidates appear in `rejected_defects` and the `rejected` overlay as in
  design A, so `material-vlm-eval` scores both the same way. Defects found by the
  agent have `source: agent_sam3` (with their SAM 3 mask) or `agent`.
- Each result has `agent_trace` (every tool call and its result), `agent_steps`
  and `agent_seconds`, for checking what the agent did.

### Serving with vLLM

The zoom pass and verification make many short, independent VLM calls. Served
by vLLM, they are sent together and batched on the GPU, which is several times
faster than one `generate` call after another. Set up a separate environment
once (vLLM pins its own torch version), then use `analyze_vllm.sbatch` like
`analyze.sbatch`, or `BACKEND=vllm` for `compare.sh`:

```bash
bash scripts/euler/setup_vllm.sh
sbatch --gpus=1 --gres=gpumem:80g --time=08:00:00 scripts/euler/analyze_vllm.sbatch \
    --config configs/models/qwen3-vl-32b.yaml --config configs/full.yaml \
    --images data/frames/site --output outputs/site_full/qwen3-vl-32b.json
BACKEND=vllm TIME_LIMIT=08:00:00 bash scripts/euler/compare.sh data/frames/site site_full large \
    --config configs/full.yaml
```

The job starts `vllm serve` on its GPUs (tensor parallel across all of them),
waits until the model is loaded and runs the pipeline against it; SAM 2/3 run in
the pipeline process on the same GPUs. The server log goes to
`logs/vllm-<job id>.log`. If the server runs out of memory, lower
`VLLM_MAX_MODEL_LEN` (default 32768) or `VLLM_GPU_UTIL` (default 0.80), or
request a second GPU. Any OpenAI-compatible server works with
`--backend vllm --vllm-url http://host:port/v1`.

### Options

| Option | Meaning |
| --- | --- |
| `--images` | image files and/or directories (searched recursively) |
| `--prompt` / `--prompt-file` | task prompt, overrides `prompt_file` in the config |
| `--output` | JSON output file; prints to stdout if omitted |
| `--config` | YAML config file |
| `--model-id` | any model supported by `AutoModelForImageTextToText` |
| `--joint` / `--no-joint` | one request for all images / one request per image |
| `--max-image-side`, `--max-new-tokens`, `--temperature` | generation settings |
| `--segment` / `--no-segment` | masks with SAM 2 / boxes only |
| `--segmenter-id` | SAM 2 checkpoint (default `facebook/sam2.1-hiera-large`) |
| `--box-coords` | `input_pixels` (Qwen2.5-VL) or `normalized_1000` (Qwen3-VL, Qwen3.5) |
| `--thinking` / `--no-thinking` | Qwen3/3.5 reasoning before the answer |
| `--config` | repeatable; later files override earlier ones |
| `--zoom-tiles N` | also search N x N crops for defects (0 = off) |
| `--defect-segmenter sam3` | text-prompted SAM 3 defect masks |
| `--sam3-discover` | add SAM 3 detections the VLM missed |
| `--verify` | check every defect candidate on a close-up crop and drop look-alikes |
| `--material-segmenter sam3` | material masks from the material name with SAM 3 |
| `--assign-by-mask` | move defects to the material their mask lies on |
| `--condition-policy` | `vlm`, `checked` or `defects` (see stage 5) |
| `--track` | link the same defect across frames |
| `--defect-agent` | design B: a tool-calling agent decides the defects (with `--no-verify`) |
| `--report` / `--no-report` | HTML report next to the overlays (default on) |
| `--backend vllm`, `--vllm-url` | call a vLLM server instead of loading the model |

## Evaluation

`material-vlm-eval` scores one or more runs against labelled images, so runs of
different models or settings can be compared on the same numbers:

```bash
material-vlm-eval --gt data/labels/masonry.json \
    outputs/site/qwen3-vl-32b.json outputs/site_full/qwen3-vl-32b.json --out outputs/eval
```

**Label format.** COCO instance annotations, as exported by CVAT ("COCO 1.0"),
Label Studio or Roboflow. Polygons, masks (RLE) and plain boxes all work.

- One label per defect type: `crack`, `corrosion`, `biological_decay`, `other`
  (or with supercategory `defect`; aliases such as `rust`, `moss` or `spalling`
  are understood). Optional attribute `severity` (low, medium, high).
- One label per material class, e.g. `brick`, `mortar`, `concrete`, `steel`,
  `wood`. Optional attribute `condition` (good, fair, poor).
- Images are matched to results by file name, so label the extracted frames
  themselves. Labelled images missing from a run count as missed.

In CVAT, attributes are defined per label and exported in each annotation's
`attributes`, which is where they are read from.

**Metrics.** Printed as a table with one column per run; `--out` writes the full
scores per run.

| Group | Metric |
| --- | --- |
| Defects, instance | predicted boxes matched one-to-one to labelled boxes of the same type at IoU >= `--iou` (default 0.3): precision, recall, F1 per type and overall; the same ignoring the type; precision per source (vlm, zoom, sam3) |
| Defects, pixel | mask IoU per type, and precision/recall within `--tolerance` pixels (default 5), the usual measure for thin cracks |
| Defects, presence | per image: does it contain the type at all |
| Verification | rejected candidates that were real defects vs. false positives |
| Materials | per class: found in the image (precision/recall), mask IoU |
| Condition | per image and material class, worst labelled vs. worst predicted condition: accuracy of the final condition, the model's own and the one from defects; confusion matrix |

Predicted materials have free-form names, so a labelled class matches every
predicted material whose name or category contains the class name ("brick"
matches "clay brick masonry"). Names that match no class are listed after the
table; map them with `--material-map`:

```yaml
# material_map.yaml: labelled class -> keywords
brick: [brick, masonry]
steel: [steel, metal, iron]
wood: [wood, timber]
```

**Classes, groups and intervals.**

- `--class-map classes.yaml` maps labelled class names to defect types, or to
  `ignore`, e.g. `Net-Crack: crack`, `Spalling: other`.
- Images that are not independent (views of one scene, tiles of one photo)
  belong to one group: the image's `group` field in the labels, else
  `--group-regex` on the file name.
- The scores contain headline metrics with 95% bootstrap intervals over groups,
  recall per labelled class (before mapping), and per-image counts for paired
  comparisons.

## Benchmark study: does the synthetic benchmark transfer?

The question is whether results on the synthetic renders predict results on
real images. Equal scores on both are not enough, and not necessary: a constant
offset is fine if the benchmark still leads to the right decisions. So the test
is whether **the same changes to the pipeline move the scores the same way on
both datasets**. The changes are the design-A stages, added one at a time
(`configs/ladder/`):

| Step | Adds |
| --- | --- |
| `a0_base` | plain pipeline: default prompt, SAM 2 masks from the VLM's boxes |
| `a1_prompt` | enhanced prompt |
| `a2_zoom` | zoom pass |
| `a3_sam3_masks` | SAM 3 defect masks |
| `a4_sam3_discover` | SAM 3 discovery of missed defects |
| `a5_verify` | verification of every candidate (design A) |

The real dataset is CiF ("Cracks in the Foundation", arXiv 2605.18413): 1024 px
tiles of concrete bridge surfaces with polygon labels for Algae, Crack,
Net-Crack, Crack with Precipitation, Rust and Spalling. In the pipeline's types
these become biological_decay, crack (three classes), corrosion and other. CiF
has no material or condition labels, so the study compares defects only.

**1. Datasets** (each: `images/`, `labels.json`, `classes.yaml`, `preview/` with label outlines to check):

```bash
pip install -e ".[bench]"
# CiF: 600 test tiles, classes as balanced as possible, at most 2 tiles per photo
sbatch scripts/euler/fetch_cif.sbatch            # -> data/benchmarks/cif

# synthetic renders: COCO labels, cut into 1024 px tiles like CiF
material-vlm-bench prepare --labels renders/labels.json --images renders/ \
    --out data/benchmarks/synth --tile 1024 --class-map renders/classes.yaml
material-vlm-bench stats data/benchmarks/cif data/benchmarks/synth
```

- **Scenes.** Views of one scene go into one group: a `group` field per image,
  the directory (`scene_03/view_007.png`), or `--group-regex`.
- **Classes.** `classes.yaml` maps your class names to crack, corrosion,
  biological_decay, other or ignore.
- **Tiling.** `--tile` keeps a label in a tile if at least 500 px and 5% of it
  lie inside, as CiF does. Tiles without labels are dropped, as in CiF
  (`--empty-fraction` to keep some).
- **Without tiling**, the renders keep their full size; then the image size
  differs from CiF, which is a confounder of its own.

**2. Ladder** on both datasets, one job per model:

```bash
bash scripts/euler/ladder.sh qwen3-vl-8b cif=data/benchmarks/cif synth=data/benchmarks/synth
STEPS="a0_base a1_prompt a2_zoom" bash scripts/euler/ladder.sh ...   # without SAM 3
```

- Finished runs are skipped, so a job that ran out of time can be resubmitted.
- A failing step (e.g. no access to SAM 3) does not stop the others.

**3. Results** in `outputs/ladder/<model>/`:

- `<dataset>/eval/` holds the scores per step (`material-vlm-eval`).
- `stats.txt` compares the datasets: class shares, defect sizes, scenes.
- `agreement.md` is the agreement report
  (`material-vlm-bench agreement <eval a> <eval b> --names cif synth --out ...`).

For each metric (instance F1, precision, recall, F1 ignoring the type, macro
F1, presence F1, pixel F1 with tolerance, recall per type) the report gives:

- the value per step on both datasets, with intervals;
- the change of every step, paired on the same images, with an interval;
- a verdict per change:
  - **agree**: both significant in the same direction;
  - **contradict**: significant in opposite directions;
  - **inconclusive**: otherwise.
- Spearman and Kendall correlation of the step values, the Pearson correlation
  of the changes, and the offset between the datasets (mean and spread);
- whether the same defect types are easy and hard on both datasets.

The synthetic benchmark transfers if changes agree and none contradict.
Running the ladder with two or three models adds evidence: the models should
rank the same way on both datasets.

Intervals shrink with the number of *groups* (scenes, photos), not images, so
many scenes with a few views each beat a few scenes with many views.

## Output

For `--output outputs/run.json` the pipeline writes:

```
outputs/run.json                         analysis of all images
outputs/run/overlays/0000_wall_materials.jpg   materials, colored per material, labeled with condition
outputs/run/overlays/0000_wall_defects.jpg     defects, colored by type
outputs/run/masks/0000_wall/material_00_clay-brick.png
outputs/run/masks/0000_wall/defect_00_00_crack.png
```

Masks are binary PNGs (0/255) at the original image resolution. The JSON
looks like this (one entry in `results` per image):

```json
{
  "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
  "prompt": "...",
  "results": [
    {
      "images": ["data/images/wall.jpg"],
      "analysis": {
        "summary": "A brick wall next to a steel plate.",
        "materials": [
          {
            "name": "clay brick",
            "category": "masonry",
            "boxes": [[40.0, 60.0, 700.0, 740.0]],
            "confidence": 0.9,
            "condition": "fair",
            "evidence": "red rectangular units with mortar joints",
            "defects": [
              {
                "type": "crack",
                "severity": "medium",
                "description": "diagonal crack through several bricks",
                "boxes": [[190.0, 110.0, 270.0, 460.0]],
                "mask": "outputs/run/masks/0000_wall/defect_00_00_crack.png",
                "mask_score": 0.84,
                "area_fraction": 0.0035
              }
            ],
            "mask": "outputs/run/masks/0000_wall/material_00_clay-brick.png",
            "mask_score": 0.97,
            "area_fraction": 0.3723
          }
        ]
      },
      "overlays": {
        "materials": "outputs/run/overlays/0000_wall_materials.jpg",
        "defects": "outputs/run/overlays/0000_wall_defects.jpg"
      },
      "parse_error": null,
      "raw_output": "..."
    }
  ]
}
```

- `condition`: `good`, `fair`, `poor` or `unknown`.
- Defect `type`: `crack`, `corrosion`, `biological_decay` (mold, moss, algae,
  lichen, fungi, rot) or `other`; `severity`: `low`, `medium`, `high` or `unknown`.
- `boxes`: `[x1, y1, x2, y2]` in pixels of the original image.
- `mask_score`: SAM 2's predicted mask quality (0-1); `area_fraction`: share
  of the image covered by the mask.
- With verification, each defect has `verified` (`true`, or `null` if it was not
  checked) and `verification` (`label`, `severity`, `reason`, `original_type`).
  Each result then also has `rejected_defects`, `verify_seconds`,
  `verification_raw_outputs` and a `rejected` overlay.
- Every material has `condition_vlm`, `condition_from_defects` and
  `condition_check` (stage 5); defects moved by `assign_by_mask` have `moved_from`.
- With tracking, the output has `tracks`, each defect a `track_id`, and the
  overview `unique_defects`.
- With the defect agent, each result has `agent_trace`, `agent_steps`,
  `agent_seconds` and `rejected_defects`.
- `outputs/run/report.html` is the HTML report (unless `--no-report`).

If the model output cannot be parsed, `analysis` is `null`, `parse_error`
explains why and `raw_output` still holds the model's text.

### How localization works

The VLM outputs a bounding box per material region and per defect area
(Qwen2.5-VL is trained for this kind of grounding). The boxes are converted
from the model's internal image size to the original image and passed to
SAM 2 as prompts, which returns a pixel mask per box. Masks of the same
material or defect are merged.

- Box accuracy is the limiting factor: SAM 2 segments whatever is most
  prominent in the box, so a loose box around a crack can yield a mask of the
  surrounding surface. Check `mask_score` and the overlays.
- Boxes and masks are only produced per image. With `--joint` they are left
  empty, since they cannot be attributed to a single image.
- `--no-segment` skips SAM 2 and draws boxes only. For a VLM that uses 0-1000
  normalized coordinates (e.g. Qwen3-VL), set `--box-coords normalized_1000`.

The output structure is defined in `src/material_vlm/schema.py` (the system
prompt and the pydantic models); change both together to add fields.

## Tests

```bash
pytest
```

The tests use a fake model, so they need neither a GPU nor model weights.
