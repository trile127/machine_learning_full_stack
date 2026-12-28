"""Self-contained comparison report and charts for the Airflow and MLflow artifacts."""

import base64
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

INK = "#14334a"
TEAL = "#087e78"

METRICS = ["accuracy", "precision", "recall", "f1"]
LABELS = ["Accuracy", "Precision", "Recall", "F1"]


def display(name):
    return "Combined" if name == "combined" else name


def pooled(table: pd.DataFrame, level: str) -> pd.DataFrame:
    rows = table.loc[(table.level == level) & (table.test == "combined")]
    return rows.set_index("model").sort_values("f1", ascending=False, kind="stable")


def pooled_plot(rows, path, title):
    fig = Figure(figsize=(12, 1.55 + len(rows) * 0.56), facecolor="white")
    axes = fig.subplots(1, 4, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.75, bottom=0.14, wspace=0.16)
    fig.text(0.017, 0.91, title, size=17, weight="bold", color=INK)
    y = np.arange(len(rows))
    for ax, metric, label in zip(axes, METRICS, LABELS):
        ax.set_title(label, loc="left", fontsize=12, weight="bold", color=INK, pad=9)
        values = rows[metric]
        ax.barh(y, 1, height=0.56, color="#eaf0f3")
        ax.barh(
            y, values, height=0.56, color=[TEAL if v == values.max() else "#637f98" for v in values]
        )
        for i, val in enumerate(values):
            ax.text(1.025, i, f"{val:.1%}", va="center", color=INK, fontsize=10)
        ax.set_xlim(0, 1.38)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="x", labelsize=8, colors="#637f98", length=0)
        ax.set_yticks(y, [display(s) for s in rows.index])
        ax.tick_params(axis="y", colors=INK, length=0, pad=10)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=145)


def split_plot(table, path, title):
    fig = Figure(figsize=(12, 7.8))
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.102, right=0.98, top=0.835, bottom=0.06, wspace=0.32, hspace=0.45)
    fig.text(0.02, 0.94, title, size=17, weight="bold", color=INK)
    fig.text(
        0.02,
        0.897,
        "Rows show training data. Columns show test data. Gold borders mark column leaders.",
        color=INK,
    )
    cmap = LinearSegmentedColormap.from_list("ocean", ["#ecf5f4", "#91cebf", "#087e78", "#13354c"])
    for ax, metric, label in zip(axes.flat, METRICS, LABELS):
        grid = table[table.test != "combined"].pivot(index="model", columns="test", values=metric)
        ax.imshow(grid.values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(grid.columns)), grid.columns)
        ax.set_yticks(range(len(grid)), [display(s) for s in grid.index])
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_title(label, loc="left", fontsize=13, weight="bold", color=INK, pad=9)
        ax.spines[:].set_visible(False)
        for (i, j), val in np.ndenumerate(grid.values):
            if val == grid.iloc[:, j].max():
                ax.add_patch(
                    Rectangle(
                        (j - 0.48, i - 0.475),
                        0.96,
                        0.95,
                        linewidth=2,
                        edgecolor="#ffc45c",
                        facecolor="none",
                    )
                )
            ax.text(
                j,
                i,
                f"{val:.1%}",
                ha="center",
                va="center",
                weight="bold",
                color="white" if val > 0.55 else INK,
            )
    fig.savefig(path, dpi=145)


def paired_interval(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    """Bootstrap the F1 difference, resampling identical engines within each test split."""
    keys = ["dataset", "unit"]
    a, b = [df.set_index(keys).sort_index() for df in (a, b)]
    if not a.index.is_unique or not b.index.is_unique or not a.actual.equals(b.actual):
        raise ValueError("A paired comparison requires identical engines and labels.")
    rng = np.random.default_rng(42)
    # Each engine contributes 2*TP to the numerator and actual+predicted to the denominator.
    y = a.actual.to_numpy(dtype=int)
    pred = np.stack([a.predicted, b.predicted]).astype(int)
    contributions = np.vstack((2 * y * pred, y + pred)).T
    sums = np.zeros((10000, 4), dtype=int)
    for ids in a.groupby(level="dataset").indices.values():
        counts = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=len(sums))
        sums += counts @ contributions[ids]
    scores = sums[:, :2] / np.maximum(1, sums[:, 2:])
    return tuple(np.quantile(scores[:, 0] - scores[:, 1], [0.025, 0.975]))


def image_tag(path):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{path.stem.replace("_", " ")}" src="data:image/png;base64,{encoded}">'


def score_table(rows):
    view = rows[METRICS + ["tp", "fp", "fn", "tn"]].copy()
    view.columns = LABELS + ["Caught", "False alarms", "Missed", "Correct negatives"]
    view.index = view.index.map(display)
    return (
        view.rename_axis("Model")
        .reset_index()
        .to_html(index=False, border=0, float_format="{:.2%}".format)
    )


def comparison_report(table: pd.DataFrame, folder: Path, horizon: int) -> str:
    engines, cycles = [pooled(table, level) for level in ("engine", "cycle")]
    best = engines.index[0]
    top = engines.iloc[0]
    n_positive = int(top.tp + top.fn)
    parts = [
        f"""<style>
    .fw {{font:16px/1.53 system-ui,sans-serif;color:{INK};background:white;margin:auto;max-width:1080px;padding:3%}}
    .fw h1,.fw h2 {{line-height:1.16;letter-spacing:-.03em}} .fw h2 {{margin-top:30px}}
    .fw h1 {{font-size:clamp(26px,4vw,40px);margin:14px 0}} .fw p {{max-width:84ch}}
    .fw small {{font-weight:700;color:{TEAL};letter-spacing:.1em}} .fw img {{width:100%;margin:12px 0;display:block}}
    .fw aside {{padding:14px 20px;background:#eef7f6;border-left:4px solid {TEAL}}}
    .fw table {{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
    .fw td,.fw th {{text-align:right;padding:8px;border-bottom:1px solid #dfe7ea;white-space:nowrap}}
    .fw th {{background:{INK};color:white}} .fw td:first-child,.fw th:first-child {{text-align:left}}
    .fw tbody tr:first-child {{background:#e5f4ef;font-weight:bold}} .fw section {{overflow:auto}}
    @media print {{.fw {{font-size:11pt}} .fw table {{font-size:9pt}} .fw article {{break-before:page}}}}
    </style><div class="fw"><small>FLEETWATCH &nbsp; / &nbsp; C-MAPSS &nbsp; / &nbsp; MODEL REVIEW</small>
    <h1>{display(best)} scores {top.f1:.2%} F1 across {int(top["count"]):,} engines</h1>
    <p>Each model uses the same held-out engines, a {horizon}-cycle failure window and a 0.5 cutoff.
    The main decision is whether to flag an engine at its last observed cycle. We rank by failure-class
    F1, which gives precision and recall equal weight.</p>
    <aside><b>Recommendation for one decision per engine</b><br>Use <b>{display(best)}</b> at this cutoff. It caught {int(top.tp)} of {n_positive} impending failures,
    missed {int(top.fn)} and raised {int(top.fp)} false alarms.</aside>"""
    ]
    if len(engines) > 1:
        other = (
            "combined" if "combined" in engines.index and best != "combined" else engines.index[1]
        )
        ref = engines.loc[other]
        frames = []
        for model in (best, other):
            frame = pd.read_csv(
                folder / model / "predictions.csv.gz",
                usecols=["dataset", "unit", "last_cycle", "actual", "predicted"],
            )
            frames.append(frame[frame.last_cycle])
        lo, hi = paired_interval(*frames)
        uncertainty = (
            "The interval includes zero, so the data do not establish a clear winner."
            if lo <= 0 <= hi
            else "The interval excludes zero for this pair."
        )
        by_split = (
            table[(table.level == "engine") & (table.test != "combined")].groupby("model").f1.mean()
        )
        parts.append(f"""<p>{display(other)} caught {int(ref.tp)} failures and raised {int(ref.fp)} false alarms.
        Giving each test file equal weight, their average F1 scores are {by_split[best]:.2%} and {by_split[other]:.2%}.</p>
        <p>
        The observed F1 difference is {(top.f1 - ref.f1) * 100:+.2f} percentage points. A paired 95% bootstrap
        interval runs from {lo * 100:+.2f} to {hi * 100:+.2f} points. {uncertainty}</p>""")
    for level, rows, unit in [("engine", engines, "engines"), ("cycle", cycles, "cycles")]:
        title = f"All four test sets  /  {int(rows.iloc[0]['count']):,} {unit}"
        bars, grid = folder / f"{level}_metrics.png", folder / f"{level}_by_dataset.png"
        pooled_plot(rows, bars, title)
        split_plot(table[table.level == level], grid, f"Transfer across datasets  /  {unit}")
        if level == "cycle":
            leader = rows.iloc[0]
            parts.append(f"""<article><h2>Every recorded cycle</h2>
            <p>{display(rows.index[0])} has the highest cycle F1 at {leader.f1:.2%}.
            Only {(leader.tp + leader.fn) / leader["count"]:.2%} of cycles are positive. High accuracy
            can hide missed failures. Longer engine histories contribute more observations here.</p>""")
        parts += [
            image_tag(bars),
            "<section>",
            score_table(rows),
            "</section>",
            "<p>Teal marks the best value in each column. Precision is the share of alerts that were correct. Recall is the share of failures detected.</p>",
        ]
        if level == "cycle":
            parts.append("</article>")
        winners = []
        for split, group in table[(table.level == level) & (table.test != "combined")].groupby(
            "test"
        ):
            leaders = group[group.f1 == group.f1.max()]
            winners.append(
                f"<b>{split}</b> &nbsp; {', '.join(leaders.model.map(display))} ({group.f1.max():.2%})"
            )
        parts += [
            "<article><h2>Which model leads on each test file?</h2>",
            image_tag(grid),
            "<p>Highest F1 by test file</p><p>" + "<br>".join(winners) + "</p></article>",
        ]
    parts += [
        """<h2>How to interpret this comparison</h2>
    <p>Each model keeps its original feature selection and scaling. The combined model learned from all
    four training files. No test readings were used for fitting or cutoff tuning. True labels use the
    supplied remaining life and the number of cycles until each engine’s last observation.</p>
    <p>Each pooled score uses all predictions together. FD002 and FD004 contribute more engines than
    FD001 and FD003. A value of zero is used for undefined precision or recall. The engine comparison
    uses 10,000 paired resamples within test files, with seed 42. The interval describes sampling
    uncertainty for fitted models and does not correct for selecting a winner. Validate on new engines
    before deployment.</p></div>"""
    ]
    return "".join(parts)
