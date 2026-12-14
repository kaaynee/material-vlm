"""A self-contained HTML report of one run: overview, tracked defects and every
image with its overlays.

Written automatically next to the masks and overlays; to rebuild it from a
result file: ``material-vlm-report outputs/run.json``.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

STYLE = """
:root { color-scheme: light dark; --bg: #f7f6f2; --fg: #1b2430; --muted: #5a6472; --line: #d9d5cc;
  --card: #fdfcf9; --good: #2e7d4f; --fair: #a86b00; --poor: #b3261e; }
@media (prefers-color-scheme: dark) { :root { --bg: #161b22; --fg: #e6e9ee; --muted: #9aa5b4;
  --line: #2f3742; --card: #1d232c; --good: #5cc28a; --fair: #e0a63a; --poor: #f07b72; } }
body { margin: 0; padding: 24px 16px; background: var(--bg); color: var(--fg);
  font: 15px/1.5 system-ui, sans-serif; }
main { max-width: 1200px; margin: 0 auto; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 20px; margin: 32px 0 8px; }
.muted { color: var(--muted); }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; background: var(--card); }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; }
.good { color: var(--good); font-weight: 600; } .fair { color: var(--fair); font-weight: 600; }
.poor { color: var(--poor); font-weight: 600; } .unknown { color: var(--muted); }
.image { background: var(--card); border: 1px solid var(--line); border-radius: 8px;
  padding: 12px 16px; margin: 16px 0; }
.overlays { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; }
.overlays img { width: 100%; border-radius: 4px; }
ul { margin: 4px 0; padding-left: 20px; }
"""


def _cond(value: str) -> str:
    return f'<span class="{html.escape(value)}">{html.escape(value)}</span>'


def _counts(counts: dict) -> str:
    return ", ".join(f"{html.escape(k)} {v}" for k, v in sorted(counts.items())) or "–"


def _src(path: str, base: Path) -> str:
    return html.escape(os.path.relpath(Path(path).resolve(), base.resolve()))


def render_report(payload: dict, report_dir: Path) -> str:
    """HTML for a result payload; image paths are made relative to ``report_dir``."""
    results = payload["results"]
    config = payload.get("config", {})
    parsed = sum(r["analysis"] is not None for r in results)
    steps = [
        name for name, on in [
            ("zoom pass", config.get("zoom_tiles", 0) > 1),
            ("SAM 3 defects", config.get("defect_segmenter") == "sam3"),
            ("SAM 3 materials", config.get("material_segmenter") == "sam3"),
            ("mask assignment", config.get("assign_by_mask")),
            ("verification", config.get("verify")),
            ("defect agent", config.get("defect_agent")),
            ("tracking", config.get("track")),
        ] if on
    ]
    out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Material report</title><style>{STYLE}</style></head><body><main>",
        "<h1>Material and condition report</h1>",
        f"<p class='muted'>{html.escape(payload.get('model_id', ''))} · {len(results)} image(s), "
        f"{parsed} parsed · condition policy: {html.escape(str(config.get('condition_policy', 'vlm')))}"
        f" · steps: {html.escape(', '.join(steps) or 'baseline')}</p>",
        "<h2>Materials</h2><div class='table-wrap'><table><tr><th>Material</th><th>Images</th>"
        "<th>Worst condition</th><th>Conditions</th><th>Defect sightings</th>",
    ]
    tracks = payload.get("tracks")
    if tracks is not None:
        out.append("<th>Unique defects</th>")
    out.append("</tr>")
    for entry in payload.get("overview", []):
        out.append(
            f"<tr><td>{html.escape(entry['name'])}</td><td>{entry['images']}</td>"
            f"<td>{_cond(entry['worst_condition'])}</td>"
            f"<td>{_counts({k: v for k, v in entry['conditions'].items() if v})}</td>"
            f"<td>{_counts(entry['defects'])}</td>"
        )
        if tracks is not None:
            out.append(f"<td>{_counts(entry.get('unique_defects', {}))}</td>")
        out.append("</tr>")
    out.append("</table></div>")

    if tracks:
        out.append(
            "<h2>Defects across frames</h2><p class='muted'>Each row is one defect, linked across "
            "the frames it appears in.</p><div class='table-wrap'><table><tr><th>#</th><th>Type</th>"
            "<th>Material</th><th>Frames</th><th>Max severity</th><th>Found by</th><th>First seen</th></tr>"
        )
        for t in sorted(tracks, key=lambda t: (-t["frames"], t["id"])):
            out.append(
                f"<tr><td>{t['id']}</td><td>{html.escape(t['type'])}</td><td>{html.escape(t['material'])}</td>"
                f"<td>{t['frames']}</td><td>{html.escape(t['max_severity'])}</td>"
                f"<td>{html.escape(', '.join(t['sources']))}</td>"
                f"<td>{html.escape(Path(t['images'][0]).name)}</td></tr>"
            )
        out.append("</table></div>")

    out.append("<h2>Images</h2>")
    for record in results:
        names = ", ".join(Path(p).name for p in record["images"])
        out.append(f"<section class='image'><h3>{html.escape(names)}</h3>")
        analysis = record["analysis"]
        if analysis is None:
            out.append(f"<p class='poor'>Could not parse the model output: {html.escape(str(record['parse_error']))}</p>")
            out.append("</section>")
            continue
        out.append(f"<p>{html.escape(analysis.get('summary', ''))}</p><ul>")
        for m in analysis["materials"]:
            defects = ", ".join(
                f"{d['type']} ({d['severity']}"
                + ("" if d.get("source", "vlm") == "vlm" else f", {d['source']}")
                + (f", track {d['track_id']}" if "track_id" in d else "")
                + ")"
                for d in m["defects"]
            )
            check = m.get("condition_check")
            note = f" <span class='muted'>(model: {html.escape(m['condition_vlm'])})</span>" if (
                m.get("condition_vlm") and m["condition_vlm"] != m["condition"]) else ""
            out.append(
                f"<li><b>{html.escape(m['name'])}</b>: {_cond(m['condition'])}{note}"
                + (f" <span class='muted'>· {html.escape(check)}</span>" if check and check != "consistent" else "")
                + (f" — {html.escape(defects)}" if defects else "")
                + "</li>"
            )
        out.append("</ul>")
        rejected = record.get("rejected_defects")
        if rejected:
            out.append(
                "<p class='muted'>Rejected by verification: "
                + html.escape(", ".join(f"{d['type']} → {d['verification']['label']}" for d in rejected))
                + "</p>"
            )
        overlays = [(kind, path) for kind, path in record.get("overlays", {}).items() if path]
        if overlays:
            out.append("<div class='overlays'>")
            for kind, path in overlays:
                out.append(f"<a href='{_src(path, report_dir)}'><img loading='lazy' "
                           f"src='{_src(path, report_dir)}' alt='{html.escape(kind)} overlay'></a>")
            out.append("</div>")
        out.append("</section>")
    out.append("</main></body></html>")
    return "\n".join(out)


def write_report(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(payload, path.parent))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="material-vlm-report", description="Write an HTML report of a run.")
    parser.add_argument("result", help="output JSON of material-vlm")
    parser.add_argument("--out", default=None, help="report file (default: <result without .json>/report.html)")
    args = parser.parse_args(argv)
    result = Path(args.result)
    out = Path(args.out) if args.out else result.with_suffix("") / "report.html"
    write_report(json.loads(result.read_text()), out)
    print(f"Wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
