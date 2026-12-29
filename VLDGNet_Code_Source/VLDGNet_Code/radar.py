import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch

from analysis import BASELINES, METRICS, TARGETS, class_keys, load_runs, write_csv

METHODS = (*BASELINES, "VLDG-Net")
COLORS = (
    "#27912C",
    "#FF8B12",
    "#B88A23",
    "#00656B",
    "#E3D900",
    "#EE22EB",
    "#00C9D8",
    "#3333F7",
    "#F42929",
    "#5C81D9",
    "#AD22E6",
)
CLASSES = {
    "Houston": (
        "Healthy grass",
        "Stressed grass",
        "Trees",
        "Water",
        "Residential\nbuildings",
        "Non-residential\nbuildings",
        "Road",
    ),
    "Pavia": ("Trees", "Asphalt", "Brick", "Bitumen", "Shadow", "Meadow", "Bare soil"),
    "HyRANK": (
        "Dense urban\nfabric",
        "Mineral extraction\nsites",
        "Non-irrigated\narable land",
        "Fruit trees",
        "Olive groves",
        "Coniferous\nforest",
        "Dense sclerophyllous\nvegetation",
        "Sparse sclerophyllous\nvegetation",
        "Sparse vegetated\nareas",
        "Rocks and sand",
        "Water",
        "Coastal water",
    ),
}
SEEDS = list(range(100, 110))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def means(results, baseline_csv):
    runs = {(scene, m): {} for scene in TARGETS for m in METHODS}

    def add(row, method):
        key, seed = (row["Scene"], method), int(row["Seed"])
        if key not in runs or row.get("Scope", "whole") != "whole":
            return
        if seed in runs[key]:
            raise ValueError(f"Duplicate whole-scene run {key}, seed {seed}")
        runs[key][seed] = row

    if results.is_file():
        for row in read_csv(results):
            if row["Experiment"] == "main" and row["Condition"] == "ABC":
                add(row, METHODS[-1])
    else:
        groups, _ = load_runs(results / "main" if (results / "main").is_dir() else results)
        for scene in TARGETS:
            runs[scene, METHODS[-1]] = groups.get(("main", scene, "ABC", "whole"), {})
    for row in read_csv(baseline_csv):
        if row["Method"] in BASELINES:
            add(row, row["Method"])

    for scene in TARGETS:
        columns = [*class_keys(scene), *METRICS]
        values, pixels = [], set()
        for method in METHODS:
            group = runs[scene, method]
            if sorted(group) != SEEDS:
                raise ValueError(f"Expected seeds 100–109 for {method} on {scene}, got {sorted(group)}")
            pixels.update(int(r["Pixels"]) for r in group.values() if r.get("Pixels"))
            data = np.array([[group[s][c] for c in columns] for s in SEEDS], dtype=float)
            if (
                not np.isfinite(data).all()
                or (data[:, :-1] < 0).any()
                or (data > 100).any()
                or (data[:, -1] < -100).any()
            ):
                raise ValueError(f"Invalid scores for {method} on {scene}")
            if not np.allclose(data[:, :-3].mean(1), data[:, -2], atol=1e-6, rtol=0):
                raise ValueError(f"AA disagrees with class recalls for {method} on {scene}")
            values.append(data.mean(0))
        if len(pixels) > 1:
            raise ValueError(f"Different test pixel counts on {scene}: {pixels}")
        yield scene, np.array(values)


def draw(path, labels, values, lower, upper):
    radii = (values - lower) / (upper - lower)
    angle = np.arange(len(labels)) * (2 * np.pi / len(labels))
    directions = np.column_stack([np.sin(angle), np.cos(angle)])
    center, radius = np.array([378.0, 364.0]), 211
    points = center + radius * radii[:, :, None] * directions
    fig = Figure(figsize=(7.56, 6.68), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 756), ylim=(0, 668), aspect="equal")
    ax.axis("off")
    for j in np.argsort(-radii.mean(1)):
        ax.fill(*points[j].T, color=COLORS[j], ec="none", alpha=0.19 if j == len(BASELINES) else 0.052)
    for f in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.add_patch(
            Circle(
                center,
                radius * f,
                fill=False,
                color="#686675" if f == 1 else "#87858F",
                lw=0.8 if f == 1 else 0.56,
                ls=(0, (3.2, 1.9) if f == 1 else (2.4, 2)),
                alpha=0.95 if f == 1 else 0.9,
                zorder=2,
            )
        )
    for unit in directions:
        ax.plot(
            *np.stack([center, center + (radius + 38) * unit]).T,
            color="#83838E",
            ls=(0, (2.4, 2)),
            lw=0.6,
            alpha=0.9,
        )
    for j, pts in enumerate(points):
        ours = j == len(BASELINES)
        ax.plot(
            *np.vstack([pts, pts[0]]).T,
            color=COLORS[j],
            lw=1.12 if ours else 0.86,
            alpha=1 if ours else 0.98,
            solid_joinstyle="round",
            zorder=3,
        )

    def number(pos, text, size, color="#16131A"):
        ax.text(
            *pos,
            text,
            ha="center",
            va="center",
            fontsize=size,
            color=color,
            zorder=4,
            path_effects=[patheffects.withStroke(linewidth=2.15, foreground=(1, 1, 1, 0.89))],
        )

    for i, (name, unit) in enumerate(zip(labels, directions)):
        dx, dy = unit
        ours, best = values[-1, i], values[:-1, i].max()
        pad = (11 + (15 if upper[i] >= 99.995 else 12) * abs(dx)) * (1 if ours >= best else -1)
        number(center + unit * (radius * radii[-1, i] + pad), f"{ours:.2f}", 10.35, "#7811A7")
        if f"{ours:.2f}" != f"{best:.2f}":
            number(center + unit * (radius * radii[:-1, i].max() - pad), f"{best:.2f}", 9.95)
        pos = center + unit * (radius + 42 + 12 * abs(dx))
        if "sclerophyllous" in name:
            pos[1] += 13
        if name == "Sparse vegetated\nareas":
            pos[1] += 9
        ax.text(
            *pos,
            name,
            fontsize=11.8,
            color="#16131A",
            multialignment="center",
            linespacing=1.02,
            ha="center" if abs(dx) < 0.15 else ("left" if dx > 0 else "right"),
            va="center" if abs(dy) < 0.68 else ("bottom" if dy > 0 else "top"),
        )
    number(center, str(lower), 11)
    handles = [
        Patch(label=m, facecolor=mpl.colors.to_rgba(c, 0.72), edgecolor="#8A8A8A", lw=0.6)
        for m, c in zip(METHODS, COLORS)
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=6,
        fontsize=11.2,
        borderaxespad=0,
        borderpad=0.46,
        handlelength=1.38,
        handleheight=0.79,
        handletextpad=0.44,
        labelspacing=0.42,
        columnspacing=1.18,
        framealpha=1,
        edgecolor="#CECECE",
    )
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(path.with_suffix(".png"), dpi=300)


def main():
    parser = argparse.ArgumentParser(description="Figure 1. Whole-scene recalls, OA, AA and kappa × 100 over ten matched runs.\n\nUse test.py results or analysis.py's runs.csv. The external baseline CSV\nrequires Scene, Method, Seed, Class_1 ... Class_K, OA, AA, Kappa100.\nScope defaults to whole. Pixels, if supplied, must match the main test.\n")
    parser.add_argument(
        "--results", type=Path, default=Path("results"), help="test.py output or runs.csv"
    )
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/radar"))
    parser.add_argument("--font", type=Path, help="Optional Times New Roman TTF")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(str(args.font))
        family = font_manager.FontProperties(fname=str(args.font)).get_name()
    else:
        names = {f.name for f in font_manager.fontManager.ttflist}
        family = "Times New Roman" if "Times New Roman" in names else "STIXGeneral"
    mpl.rcParams.update({"font.family": family, "pdf.fonttype": 42, "text.usetex": False})
    data = list(means(args.results, args.baseline_csv))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (scene, values) in enumerate(data):
        labels = (*CLASSES[scene], "OA", "AA", "Kappa")
        lower, upper = int(values.min() // 10) * 10, values.max(axis=0)
        if (upper <= lower).any():
            lower -= 10
        for i, name in enumerate(labels):
            rows.append(
                dict(
                    Target=TARGETS[scene],
                    Node=i + 1,
                    Label=name.replace("\n", " "),
                    N=len(SEEDS),
                    Lower=lower,
                    Upper=upper[i],
                    **dict(zip(METHODS, values[:, i])),
                )
            )
        draw(args.output / f"radar{index}", labels, values, lower, upper)
        print(f"radar{index}: {TARGETS[scene]}, {len(labels)} axes, {len(METHODS)} methods")
    write_csv(args.output / "figure_points.csv", rows)


if __name__ == "__main__":
    main()
