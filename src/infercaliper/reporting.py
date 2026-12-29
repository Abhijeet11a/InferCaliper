"""Dependency-free research reports over the portable projection of a journal run."""

import json
from collections import Counter
from html import escape

from .measurements import Record
from .search import FLAGS

_STYLE = """
*{box-sizing:border-box}
body{margin:0 auto;padding:4vw;max-width:1100px;color:#142837;background:white;
 font:16px/1.55 system-ui,sans-serif;overflow-wrap:anywhere}
h1,h2,figure{break-after:avoid}h1{font-size:2rem;line-height:1.15}
h2{margin:2rem 0 .75rem;border-top:2px solid;padding-top:.6rem;font-size:1.25rem}
header,figcaption{font-weight:650;color:#006251}
header{letter-spacing:.12em;text-transform:uppercase;font-size:.85rem}
section{overflow:auto}section:focus-visible{outline:2px solid #006251}
table{border-collapse:collapse;font-size:.875rem;width:100%;font-variant-numeric:tabular-nums}
td,th{min-width:5em;padding:.45rem;text-align:left;vertical-align:top;border-bottom:1px solid #cedadb}
th{background:#eef5f3}tr,figure{break-inside:avoid}
article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:1rem}
figure{margin:0}svg{width:100%;font:14px system-ui;fill:currentColor}
section[aria-label="Findings"] table,section[aria-label="Reproducibility"] table{table-layout:fixed}
section:is([aria-label="Findings"],[aria-label="Reproducibility"]) tr>:first-child{width:24%}
@media(max-width:600px){
 section:is([aria-label="Findings"],[aria-label="Reproducibility"]) tr>:first-child{width:34%}
 section:not([aria-label="Findings"],[aria-label="Reproducibility"]) table{min-width:42rem}
 h1{font-size:1.65rem}
}
@media print{body{padding:0}section{overflow:visible}td,th{min-width:0;font-size:8pt}}
"""

Point = tuple[float, float]


def _figure(title: str, x_label: str, y_label: str, points: list[Point]) -> str:
    """Zero-based scatter plot with data pairs available without a pointer."""
    if not points:
        return ""
    x_max = max(x for x, y in points)
    y_max = max(y for x, y in points)
    caption = escape(title)
    dots = "".join(
        f'<circle cx="{60 + 330 * x / (x_max or 1):.2f}" cy="{190 - 150 * y / (y_max or 1):.2f}" r="3.5">'
        f"<title>{x:g}, {y:g}</title></circle>"
        for x, y in points
    )
    pairs = " · ".join(f"({x:g}, {y:g})" for x, y in points)
    return f"""<figure><figcaption>{caption}</figcaption>
<svg viewBox="-22 0 482 244" role="img" aria-label="{caption}">
<text x="60" y="18">{y_label}</text>
<path d="M60 40H390 M60 115H390" stroke="#cedadb" stroke-dasharray="4 4"/>
<path d="M60 40V190H390" fill="none" stroke="currentColor"/>
<text x="55" y="45" text-anchor="end">{y_max:.3g}</text>
<text x="55" y="205" text-anchor="end">0</text>
<text x="390" y="210" text-anchor="middle">{x_max:.3g}</text>
<text x="225" y="232" text-anchor="middle">{x_label}</text>
<g fill="#006251" fill-opacity=".75">{dots}</g></svg>
<details><summary>Data pairs ({len(points)})</summary>{x_label}, {y_label} · {pairs}</details></figure>"""


def _plots(data: Record, summary: Record, trials: list[Record]) -> str:
    figures = []
    for kind in ("decode", "prefill"):
        rows = [
            r
            for r in data["attempts"]
            if r["status"] == "ok"
            and r["phase"] == "measurement"
            and r["kind"] == kind
            and r.get("tokens_per_second") is not None
        ]
        for label, key, factor in [
            (
                "System RAM unavailable (GiB)",
                "observed_peak_system_ram_unavailable_bytes",
                1 / 2**30,
            ),
            ("Step time (ms)", "backend_seconds", 1000),
            ("Requested GPU layers", "n_gpu_layers", 1),
        ]:
            points = []
            for row in rows:
                value = (row.get("settings") or {}).get(key, row.get(key))
                if value is not None:
                    points.append((value * factor, row["tokens_per_second"]))
            figures.append(
                _figure(
                    f"{kind.title()} throughput · {label}", label, "Tokens/s", points
                )
            )
    objective = data["compatibility"].get("optimization", {}).get("objective")
    for arm, history in summary.get("search", {}).items():
        best = None
        points = []
        for n, trial in enumerate(history, 1):
            if trial.get("score") is not None:
                best = trial["score"] if best is None else max(best, trial["score"])
            if best is not None:
                points.append((n, abs(best)))
        unit = {"time": "Seconds", "ram": "Bytes"}.get(objective, "Tokens/s")
        figures.append(
            _figure(f"Best screening {objective} · {arm}", "Trial", unit, points)
        )
    frontier = [
        (r["decode"] * 1000, r["prefill"] * 1000)
        for r in summary.get("confirmation", [])
        if r["index"] in summary.get("pareto", [])
    ]
    figures.append(
        _figure(
            "Pareto finalists · time projection",
            "Decode (ms)",
            "Prefill (ms)",
            frontier,
        )
    )
    for key, label in [
        ("gpu_utilization_pct", "GPU use (%)"),
        ("system_ram_unavailable_bytes", "System RAM unavailable (GiB)"),
    ]:
        points = [
            (i, r["peaks"][key] / (2**30 if key.startswith("system") else 1))
            for i, r in enumerate(trials, 1)
            if r.get("peaks", {}).get(key) is not None
        ]
        figures.append(
            _figure("Observed peaks · " + label, "Evaluation", label, points)
        )
    failures = 0
    points = []
    for i, row in enumerate(data["attempts"], 1):
        failures += row["status"] in ("failed", "infeasible", "interrupted")
        points.append((i, failures))
    if failures:
        figures.append(
            _figure(
                "Failed, infeasible or interrupted attempts",
                "Attempt",
                "Cumulative count",
                points,
            )
        )
    return "".join(figures)


def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.7g}"
    if isinstance(value, list) and all(isinstance(n, float) for n in value):
        return "[" + ", ".join(f"{n:.7g}" for n in value) + "]"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return str(value)


def render(data: Record, fmt: str) -> str:
    """Render offline tables in either format, adding accessible SVG in HTML."""
    html = fmt == "html"
    spec = data["compatibility"]
    summary = data.get("summary") or {}
    plan = spec.get("optimization", {})
    output: list[str] = []

    def heading(title: str) -> None:
        output.append(f"<h2>{title}</h2>" if html else "\n## " + title + "\n")

    def table(title: str, columns: list[str], rows: list[list[object]]) -> None:
        if not rows:
            return
        heading(title)
        if html:
            output.append(
                f'<section tabindex="0" aria-label="{title}"><table><thead><tr>'
                + "".join(f'<th scope="col">{col}</th>' for col in columns)
                + "</tr></thead><tbody>"
            )
            for row in rows:
                output.append(
                    "<tr>"
                    + "".join(f"<td>{escape(_cell(v))}</td>" for v in row)
                    + "</tr>"
                )
            output.append("</tbody></table></section>")
        else:
            output.append("| " + " | ".join(columns) + " |")
            output.append("|" + "---|" * len(columns))
            for row in rows:
                cells = []
                for value in row:
                    cell = (
                        escape(_cell(value))
                        .replace("\\", "&#92;")
                        .replace("|", "&#124;")
                    )
                    for char in "[]*_~`":
                        cell = cell.replace(char, f"&#{ord(char)};")
                    cells.append(" ".join(cell.splitlines()))
                output.append("| " + " | ".join(cells) + " |")
            output.append("")

    if html:
        output.append(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            f"<title>InferCaliper research report</title><style>{_STYLE}</style></head><body>"
            "<header>InferCaliper / Research</header><main><h1>Inference experiment</h1>"
        )
    else:
        output.append("# InferCaliper · Inference experiment")
    table(
        "Findings",
        ["Measure", "Result"],
        [
            ["Run", data["id"]],
            ["Created", data.get("created")],
            ["Status", data["status"]],
            ["Objective", plan.get("objective", "Synthetic throughput")],
            ["Verdict", summary.get("verdict", summary.get("stability"))],
            ["Improvement (%)", summary.get("improvement_pct")],
            ["Elapsed seconds", summary.get("elapsed_seconds")],
            [
                "Recommendation",
                data.get("selected_configuration")
                or summary.get("reason")
                or "No alternative selected",
            ],
            ["Attempt counts", dict(Counter(a["status"] for a in data["attempts"]))],
            ["Observed system peaks", summary.get("observed_system_peaks")],
        ],
    )
    trials = [
        r
        for r in [
            summary.get("baseline"),
            *[r for history in summary.get("search", {}).values() for r in history],
            summary.get("confirmation_baseline"),
            *summary.get("confirmation", []),
            summary.get("stopped_trial"),
        ]
        if isinstance(r, dict)
    ]
    table(
        "Tested configurations",
        ["Evaluation", "Arm", "Index", "Overrides", "Classification", "Reason"],
        [
            [
                i,
                r.get("arm"),
                r.get("index"),
                r.get("settings"),
                r.get("classification"),
                r.get("reason"),
            ]
            for i, r in enumerate(trials, 1)
        ],
    )
    rates: list[list[object]] = []
    for i, r in enumerate(trials or [{"summary": summary}], 1):
        for phase, groups in r.get("summary", {}).get("backend", {}).items():
            for kind, group in groups.items():
                stats = group["tokens_per_second"]
                rates.append(
                    [
                        i,
                        phase,
                        kind,
                        stats["n"],
                        stats["median"],
                        stats["mad"],
                        stats.get("sample_sd"),
                        stats["median_ci95"],
                    ]
                )
    if not rates:
        output.append("No measurements summarized.")
    table(
        "Throughput in tokens/s",
        ["Evaluation", "Phase", "Step", "N", "Median", "MAD", "SD", "95% median CI"],
        rates,
    )
    if plan:
        table(
            "Pareto analysis",
            ["Minimized axes", "Nondominated finalist indices", "Quality"],
            [
                [
                    summary.get("pareto_axes"),
                    summary.get("pareto"),
                    summary.get("quality"),
                ]
            ],
        )
    if html:
        plots = _plots(data, summary, trials)
        if plots:
            heading("Recorded observations")
            output.append(
                "<p>Throughput dots show successful measurement steps across configurations. Evaluation numbers follow table order. Missing observations are omitted.</p><article>"
                + plots
                + "</article>"
            )
    base = (
        summary.get("reported_default") or summary.get("reported_configuration") or {}
    )
    table(
        "Reproducibility",
        ["Field", "Recorded value"],
        [
            ["Baseline", spec.get("baseline")],
            ["Reported settings", {k: v for k, v in base.items() if k in FLAGS}],
            ["Workload", spec.get("workload")],
            ["Search plan", plan or None],
            ["Model", spec.get("model")],
            ["Hardware", spec.get("hardware")],
            [
                "Backend",
                {k: v for k, v in spec.get("backend", {}).items() if k != "flags"},
            ],
            ["Method", spec.get("method_version")],
            ["InferCaliper", spec.get("infercaliper_version")],
            ["Python", spec.get("python")],
            ["OS release", spec.get("os_release")],
        ],
    )
    heading("Interpretation and limits")
    note = (
        "Synthetic llama-bench step times exclude application latency. Sampled system peaks include other processes and can miss spikes. "
        "MAD measures median absolute deviation. A dash indicates unavailable or inapplicable data. "
        "Replaying the configuration cannot guarantee identical performance."
    )
    output.append(f"<p>{note}</p></main></body></html>" if html else note)
    return "\n".join(output) + "\n"
