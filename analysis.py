from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

TARGETS = {"Houston": "Houston 2018", "Pavia": "Pavia Center", "HyRANK": "Loukia"}
N_CLASSES = {"Houston": 7, "Pavia": 7, "HyRANK": 12, "MUUFL": 5}
METRICS = ("OA", "AA", "Kappa100")
ARMS = ("Base", "A", "B", "C", "AB", "AC", "BC", "ABC")
BASELINES = (
    "LDGnet",
    "LLURnet",
    "SDEnet",
    "HyperSIGMA",
    "ADNet",
    "DAMS",
    "DPSKDnet",
    "FDGNet",
    "PMGDG",
    "RCRAnet",
)
COLORS = np.array(
    [
        [0, 0, 0],
        [0, 0, 255],
        [0, 255, 0],
        [0, 255, 255],
        [255, 0, 0],
        [255, 0, 255],
        [255, 255, 0],
        [127, 127, 255],
        [165, 89, 255],
        [191, 127, 191],
        [191, 255, 127],
        [127, 255, 165],
    ],
    dtype=np.uint8,
)


def save_map(path, scene, coords, pred, shape):
    xy, labels = np.asarray(coords), np.asarray(pred).reshape(-1)
    h, w = map(int, shape[:2])
    if (
        xy.shape != (len(labels), 2)
        or xy.dtype.kind not in "iu"
        or labels.dtype.kind not in "iu"
        or (xy < 0).any()
        or (xy >= (h, w)).any()
        or (labels < 0).any()
        or (labels >= N_CLASSES.get(scene, len(COLORS))).any()
    ):
        raise ValueError(f"Invalid coordinates or zero-based class IDs for {scene}")
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[tuple(xy.T)] = COLORS[labels]
    if scene in ("HyRANK", "Loukia", "Dioni"):
        rgb = np.rot90(rgb)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def class_keys(scene):
    return [f"Class_{i + 1}" for i in range(N_CLASSES[scene])]


def load_runs(root):
    groups, files = defaultdict(dict), {}
    for path in sorted(root.rglob("metrics.json")):
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Expected a list of test records in {path}")
        for row in rows:
            scene, scope, seed = row["Scene"], row["Scope"], int(row["Seed"])
            key = (row["Experiment"], scene, row["Condition"], scope)
            if seed in groups[key]:
                raise ValueError(f"Duplicate trial {key}, seed {seed} in {path}")
            if scope not in ("whole", "excluded", "spatial") or int(row["Pixels"]) < 1:
                raise ValueError(f"Invalid scope or pixel count: {path}")
            c = class_keys(scene)
            for metric in [*METRICS, *c]:
                val = row[metric]
                if val is None and scope == "spatial" and metric not in ("OA", "Kappa100"):
                    continue
                if val is None or not (-100 if metric == "Kappa100" else 0) <= val <= 100:
                    raise ValueError(f"Invalid {metric}: {val} in {path}")
            missing = any(row[col] is None for col in c)
            if (
                missing != (row["AA"] is None)
                or not missing
                and abs(row["AA"] - np.mean([row[k] for k in c])) > 1e-6
            ):
                raise ValueError(f"AA disagrees with the class recalls: {path}")
            groups[key][seed] = row
            files[key, seed] = path.parent / (row["Condition"] + ".npz")
    if not groups:
        raise FileNotFoundError(f"No test.py metrics.json found below {root}")
    return groups, files


def summarize(groups, out):
    trials, summary, by_class = [], [], []
    for key, group in groups.items():
        exp, scene, condition, scope = key
        rows = [group[s] for s in sorted(group)]
        trials.extend(rows)
        counts = [row["Pixels"] for row in rows]
        info = dict(
            Experiment=exp,
            Scene=scene,
            Target=rows[0]["Target"],
            Condition=condition,
            Scope=scope,
            N=len(rows),
            Seeds=" ".join(map(str, sorted(group))),
        )
        stats = dict(info, MinPixels=min(counts), MaxPixels=max(counts), MeanPixels=np.mean(counts))
        for col in [*METRICS, *class_keys(scene)]:
            vals = [r[col] for r in rows if r[col] is not None]
            mean = np.mean(vals) if vals else None
            sd = np.std(vals, ddof=1) if len(vals) > 1 else None
            stats[col], stats[col + "_SD"], stats[col + "_N"] = mean, sd, len(vals)
            if col.startswith("Class_"):
                by_class.append(
                    dict(
                        info,
                        Class=int(col[6:]),
                        Defined=len(vals),
                        Recall=mean,
                        Recall_SD=sd,
                        ZeroRuns=vals.count(0),
                    )
                )
        summary.append(stats)
    write_csv(out / "runs.csv", trials)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "classes.csv", by_class)
    paired = []
    for (exp, scene, cond, scope), group in groups.items():
        if cond in ("ABC", "reverse", "selected", "timing") or scene not in TARGETS:
            continue
        ref = groups.get(("main", scene, "ABC", scope))
        if not ref or not group.keys() <= ref.keys():
            continue
        for metric in METRICS:
            ids = [i for i in sorted(group) if None not in (group[i][metric], ref[i][metric])]
            if not ids:
                continue
            values = np.array([group[i][metric] for i in ids])
            full = np.array([ref[i][metric] for i in ids])
            paired.append(
                dict(
                    Experiment=exp,
                    Scene=scene,
                    Condition=cond,
                    Scope=scope,
                    Metric=metric,
                    N=len(ids),
                    Seeds=" ".join(map(str, ids)),
                    Variant=values.mean(),
                    ABC=full.mean(),
                    ABC_minus_variant=(full - values).mean(),
                )
            )
    write_csv(out / "matched_ABC.csv", paired)
    return summary


def paper_tables(summary, out):
    index = {(r["Scene"], r["Condition"]): r for r in summary if r["Scope"] == "whole"}
    comparisons = {
        "tables5-7": ("ABC",),
        "table9": ARMS,
        "table10": ("loss000", "loss100", "loss010", "loss001", "loss110", "loss101", "loss011", "ABC"),
        "table12a": ("visual", "brightness", "zero_text", "ABC"),
        "table12b": ("names", "coarse", "fine", "ABC"),
        "source_validation": ("selected",),
        "prediction_rules": ("ABC", "initial_text", "prototype", "nearest"),
    }
    for name, conditions in comparisons.items():
        ordered = []
        for scene in TARGETS:
            records = [index.get((scene, c)) for c in conditions]
            if not all(records) or len({r["Seeds"] for r in records}) != 1:
                continue
            for r in records:
                row = {k: r[k] for k in ("Target", "Condition", "N", "Seeds")}
                metrics = [*class_keys(scene), *METRICS] if name == "tables5-7" else METRICS
                for m in metrics:
                    row[m], row[m + "_SD"] = r[m], r[m + "_SD"]
                ordered.append(row)
        write_csv(out / (name + ".csv"), ordered)


def paired_stats(delta, n_tests):
    from scipy.stats import t

    n = len(delta)
    diff = np.mean(delta)
    result = {"N": n, "Difference": diff}
    if n < 2:
        return result
    se = delta.std(ddof=1) / np.sqrt(n)
    if se == 0:
        p = 1.0 if diff == 0 else 0.0
    else:
        p = 2 * t.sf(abs(diff) / se, n - 1)
    ci = t.ppf(0.975, n - 1) * se
    adjusted = t.ppf(1 - 0.025 / n_tests, n - 1) * se
    return dict(
        result,
        CI_low=diff - ci,
        CI_high=diff + ci,
        p=p,
        Comparisons=n_tests,
        Adjusted_p=min(1.0, n_tests * p),
        Simultaneous_low=diff - adjusted,
        Simultaneous_high=diff + adjusted,
    )


def ablation(groups, out):
    effects = []
    for scene in TARGETS:
        for before, after in (("Base", "A"), ("A", "AB"), ("AB", "ABC")):
            lhs, rhs = [groups.get(("main", scene, c, "whole")) for c in (before, after)]
            if not lhs or not rhs or lhs.keys() != rhs.keys():
                continue
            for col in METRICS:
                delta = np.array([rhs[i][col] - lhs[i][col] for i in sorted(lhs)])
                effects.append(
                    dict(Scene=scene, Before=before, After=after, Metric=col, **paired_stats(delta, 27))
                )
    write_csv(out / "module_gains.csv", effects)


def response_checks(groups, files, out):
    encoder, counts = [], []
    for scene, target in TARGETS.items():
        key = ("main", scene, "ABC", "whole")
        main = groups.get(key, {})
        excluded = groups.get(("main", scene, "ABC", "excluded"), {})
        if not main:
            continue
        for name, label in (("vit16", "ViT-B/16"), ("vit32", "ViT-B/32"), ("vit14", "ViT-L/14")):
            alternative = groups.get((name, scene, name, "whole"))
            if alternative and main.keys() == alternative.keys():
                d = np.array([alternative[i]["OA"] - main[i]["OA"] for i in sorted(main)])
                result = paired_stats(d, 1)
                fields = ("N", "Difference", "CI_low", "CI_high", "p")
                encoder.append(
                    dict(
                        Target=target,
                        Encoder=label,
                        Reference="RN50",
                        **{k: result.get(k) for k in fields},
                    )
                )
        for seed in sorted(main):
            path = files[key, seed]
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as payload:
                truth = payload["truth"].reshape(-1).astype(int)
                pred = payload["pred"].reshape(-1)
            k = N_CLASSES[scene]
            n = np.bincount(truth, minlength=k)
            hits = np.bincount(truth[pred == truth], minlength=k)
            if len(n) != k or len(truth) != main[seed]["Pixels"]:
                raise ValueError(f"Class count mismatch: {path}")
            for i, col in enumerate(class_keys(scene)):
                if not np.isclose(100 * hits[i] / n[i], main[seed][col], rtol=0, atol=1e-6):
                    raise ValueError(f"Class recall mismatch: {path}, {col}")
                row = dict(
                    Target=target,
                    Seed=seed,
                    Class=i + 1,
                    Correct=hits[i],
                    Total=n[i],
                    Recall=main[seed][col],
                )
                if seed in excluded and len(truth) - excluded[seed]["Pixels"] == 20 * k:
                    remain = int(n[i]) - 20
                    correct = remain * excluded[seed][col] / 100
                    if remain < 1 or abs(correct - round(correct)) > 1e-6:
                        raise ValueError(f"Inconsistent validation split: {path}, {col}")
                    row.update(
                        OutsideCorrect=round(correct),
                        OutsideTotal=remain,
                        OutsideRecall=excluded[seed][col],
                    )
                counts.append(row)
    write_csv(out / "encoder_paired.csv", encoder)
    write_csv(out / "class_counts.csv", counts)


def compare(groups, csv_path, out):
    scores = defaultdict(dict)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            method, scene = row["Method"], row["Scene"]
            if method not in BASELINES or row.get("Scope", "whole") != "whole":
                continue
            key = scene, method
            seed = int(row["Seed"])
            if seed in scores[key]:
                raise ValueError(f"Duplicate baseline {key}, seed {seed}")
            scores[key][seed] = row
    all_rows = []
    for scene in TARGETS:
        main = groups.get(("main", scene, "ABC", "whole"), {})
        seeds = sorted(main)
        if seeds != list(range(100, 110)):
            raise ValueError(f"Table 8 needs seeds 100–109 for VLDG-Net on {scene}")
        for method in BASELINES:
            other = scores[scene, method]
            if sorted(other) != seeds:
                raise ValueError(f"Missing or unmatched baseline rows for {method} on {scene}")
            if any(
                other[i].get("Pixels") and int(other[i]["Pixels"]) != main[i]["Pixels"] for i in seeds
            ):
                raise ValueError(f"Evaluation masks differ for {method} on {scene}")
            for metric in METRICS:
                a = np.array([main[i][metric] for i in seeds], dtype=float)
                b = np.array([other[i][metric] for i in seeds], dtype=float)
                if not np.isfinite(b).all():
                    raise ValueError(f"Non-finite score for {method} on {scene}")
                all_rows.append(
                    dict(
                        Scene=scene,
                        Target=TARGETS[scene],
                        Metric=metric,
                        Baseline=method,
                        Baseline_mean=b.mean(),
                        VLDGNet=a.mean(),
                        **paired_stats(a - b, 30),
                    )
                )
    write_csv(out / "all_comparisons.csv", all_rows)
    write_csv(
        out / "table8.csv",
        [
            max(
                (row for row in all_rows if row["Scene"] == scene and row["Metric"] == m),
                key=lambda row: row["Baseline_mean"],
            )
            for scene in TARGETS
            for m in METRICS
        ],
    )


def project(out, name, scene, seed, features, labels, coords=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from sklearn import __version__ as sklearn_version
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    x = np.ascontiguousarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=int).reshape(-1)
    if (
        x.ndim != 2
        or len(x) != len(y)
        or not np.isfinite(x).all()
        or len(y) <= 30
        or y.min() < 0
        or y.max() >= N_CLASSES[scene]
    ):
        raise ValueError(f"Invalid t-SNE features or class labels: {scene}/{name}")
    with threadpool_limits(limits=1):
        pc = PCA(n_components=min(40, *x.shape), random_state=100).fit_transform(x)
        model = TSNE(
            n_components=2,
            init="pca",
            learning_rate="auto",
            perplexity=30,
            max_iter=1000,
            random_state=100,
            n_jobs=1,
        )
        z = model.fit_transform(pc)
    if not np.isfinite(z).all() or not np.isfinite(model.kl_divergence_):
        raise ValueError(f"Non-finite t-SNE output for {scene}/{name}")
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{name}+{scene}"
    archive = dict(
        seed=seed,
        projection_seed=100,
        sklearn_version=sklearn_version,
        labels=y,
        pca=pc,
        embedding=z,
        kl=model.kl_divergence_,
    )
    if coords is not None:
        archive["coords"] = coords
    np.savez_compressed(stem.with_suffix(".npz"), **archive)
    fig = Figure(figsize=(5.2, 4.7), dpi=300, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_axis_off()
    bounds = np.array([z.min(0), z.max(0)], dtype=float)
    center = bounds.mean(0)
    dims = np.array(canvas.get_width_height())
    half = dims * np.max((bounds[1] - bounds[0]) / dims) * 0.54
    ax.set_xlim(center[0] - half[0], center[0] + half[0])
    ax.set_ylim(center[1] - half[1], center[1] + half[1])
    ax.scatter(
        *z.T, c=COLORS[y] / 255.0, lw=0, marker="o", s=(4.4 if scene == "HyRANK" else 2.7) * 1.92**2
    )
    canvas.draw()
    rgb = np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
    Image.fromarray(rgb).save(stem.with_suffix(".png"), dpi=(300, 300))
    fig.clear()


def representatives(groups, files, out, tsne):
    selections = []
    for scene, target in TARGETS.items():
        key = ("main", scene, "ABC", "whole")
        rows = groups.get(key)
        if not rows:
            continue
        seeds = sorted(rows)
        cols = [*class_keys(scene), *METRICS]
        values = np.array([[rows[s][m] for m in cols] for s in seeds])
        distances = np.abs(values - values.mean(axis=0)).mean(axis=1)
        winner = seeds[distances.argmin()]
        for seed, dist in zip(seeds, distances):
            selections.append(
                dict(
                    Scene=scene,
                    Target=target,
                    Seed=seed,
                    N=len(seeds),
                    Epoch=rows[seed]["Epoch"],
                    MAE=dist,
                    Selected=int(seed == winner),
                )
            )
        path = files[key, winner]
        if not path.is_file():
            if tsne:
                raise FileNotFoundError(path)
            warnings.warn(f"Map unavailable for {scene}: {path}")
            continue
        with np.load(path, allow_pickle=False) as data:
            xy, labels = data["coords"], data["truth"].reshape(-1)
            pred, shape = data["pred"].reshape(-1), data["shape"]
            if (
                len(xy) != rows[winner]["Pixels"]
                or pred.shape != labels.shape
                or not np.isclose(np.mean(pred == labels) * 100, rows[winner]["OA"], atol=1e-6)
            ):
                raise ValueError(f"Prediction/metric mismatch: {path}")
            for method, y in (("VLDG-Net", pred), ("Reference", labels)):
                save_map(
                    out / "cls_maps" / f"{method}+{target.replace(' ', '')}.png", scene, xy, y, shape
                )
            if tsne:
                if np.any(np.diff(xy[:, 0].astype(np.int64) * shape[1] + xy[:, 1]) <= 0):
                    raise ValueError(f"Centers must be in row-major order: {path}")
                for tag, field in (("Raw", "spectra"), ("VLDG-Net", "features")):
                    project(out / "tsne", tag, scene, winner, data[field], labels[::10], xy[::10])
                if "source_spectra" in data:
                    project(
                        out / "tsne",
                        "Raw_SD",
                        scene,
                        winner,
                        data["source_spectra"],
                        data["source_truth"],
                        data.get("source_coords"),
                    )
    write_csv(out / "representatives.csv", selections)


GRIDS = {
    "neighbourhood": (
        "Neighborhood size",
        ["p6", "p13", "ABC", "p25", "p31"],
        ["6×6", "13×13", "19×19", "25×25", "31×31"],
    ),
    "learning_rate": (
        "Learning rate",
        ["lr_1e-05", "lr_0.0001", "ABC", "lr_0.01", "lr_0.1"],
        ["1e-5", "1e-4", "1e-3", "1e-2", "1e-1"],
    ),
    "encoder": (
        "Text encoder",
        ["ABC", "vit16", "vit32", "vit14"],
        ["RN50", "ViT-B/16", "ViT-B/32", "ViT-L/14"],
    ),
    **{
        f"lambda_{c}": (
            f"$λ_{c}$",
            [f"w{c}_0.25", f"w{c}_0.5", "ABC", f"w{c}_1.5", f"w{c}_2.0"],
            ["0.25", "0.5", "1", "1.5", "2"],
        )
        for c in "ABC"
    },
    "scale": (
        "Initial inverse temperature",
        ["scale2", "scale4", "ABC", "scale16", "scale32"],
        ["2", "4", "8", "16", "32"],
    ),
    "dimension": (
        "Embedding dimension",
        ["dim16", "dim32", "ABC", "dim128", "dim256"],
        ["16", "32", "64", "128", "256"],
    ),
}
SHOTS = ["shot1", "shot3", "ABC", "shot10", "shot15", "shot20"]


def draw_curves(out, name, title, ticks, series, bars=False, nshot=False):
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
    x = np.arange(len(ticks))
    styles = (
        [("#7351b5", "o"), ("#d64561", "*"), ("#008e95", "^")]
        if nshot
        else [("#1f77b4", "o"), ("#ff7f0e", "D"), ("#2ca02c", "s")]
    )
    for i, ((label, values), (color, marker)) in enumerate(zip(series.items(), styles)):
        if bars:
            ax.bar(x + (i - 1) * 0.23, values, width=0.23, label=label, color=color)
        else:
            ax.plot(
                x,
                values,
                marker=marker,
                label=label,
                color=color,
                ls="-" if nshot else "--",
                lw=1.9 if nshot else 1.1,
                ms=10 if marker == "*" else 6 if nshot else 4,
            )
    ax.set_xticks(x, ticks)
    ax.set_xlabel(title, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, color="#b8b8b8", alpha=0.45, linewidth=0.65)
    values = np.array(list(series.values()))
    lo = 5 * np.floor((values.min() - 1) / 5)
    hi = 5 * np.ceil((values.max() + 1) / 5)
    pad = max(5, 5 * np.ceil((hi - lo) * 0.45 / 5))
    ax.set_ylim((max(0, lo), hi + pad) if bars else (lo - pad, hi))
    legend = ax.legend(
        loc="upper right" if bars else "lower right",
        fontsize=10,
        facecolor="white",
        framealpha=0.93,
        edgecolor="#dddddd",
    )
    if nshot:
        for line in legend.get_lines():
            line.set_linestyle("None")
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(out / (name + ".png"), dpi=450)
    plt.close(fig)


def figures(rows, out, font):
    import matplotlib as mpl
    from matplotlib import font_manager

    mpl.use("Agg")
    if font:
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        fonts = {f.name for f in font_manager.fontManager.ttflist}
        family = "Times New Roman" if "Times New Roman" in fonts else "STIXGeneral"
    mpl.rcParams.update({"font.family": family, "mathtext.fontset": "stix", "pdf.fonttype": 42})
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    wanted = set(SHOTS).union(*(conds for _, conds, _ in GRIDS.values()))
    for r in rows:
        c = r["Condition"]
        if r["Scope"] != "whole" or c not in wanted or (c == "ABC" and r["Experiment"] != "main"):
            continue
        key = (r["Scene"], c)
        if key in data:
            raise ValueError(f"Multiple data sources for {key}")
        data[key] = r

    def ready(keys):
        return all(k in data for k in keys) and len({data[k]["Seeds"] for k in keys}) == 1

    panels = []
    for name, (title, conditions, ticks) in GRIDS.items():
        keys = [(scene, c) for scene in TARGETS for c in conditions]
        if not ready(keys):
            continue
        series = {
            target: [data[scene, c]["OA"] for c in conditions] for scene, target in TARGETS.items()
        }
        draw_curves(out, name, title, ticks, series, bars=name == "encoder")
        for i, c in enumerate(conditions):
            panels.append(
                dict(
                    Factor=name,
                    Value=ticks[i],
                    Condition=c,
                    N=data["Houston", c]["N"],
                    **{k: v[i] for k, v in series.items()},
                )
            )
    write_csv(out / "Figure5.csv", panels)
    shots = []
    for scene in TARGETS:
        keys = [(scene, c) for c in SHOTS]
        if not ready(keys):
            continue
        series = {
            title: [data[k][col] for k in keys] for title, col in zip(("OA", "AA", "Kappa"), METRICS)
        }
        ticks = ["1", "3", "5", "10", "15", "20"]
        draw_curves(out, f"nshot_{scene}", "n-shot", ticks, series, nshot=True)
        for k, tick in zip(keys, ticks):
            shots.append(
                dict(Scene=scene, Shots=tick, N=data[k]["N"], **{col: data[k][col] for col in METRICS})
            )
    write_csv(out / "Figure10.csv", shots)
    print(
        f"Figures: {len(set(r['Factor'] for r in panels))}/8 parameter panels, "
        f"{len(shots)//6}/3 n-shot panels. Only complete, seed-matched grids are plotted."
    )


def supplementary_tables(groups, out):
    for table, conditions in {
        "reply_backbones": ("cnn", "mamba", "mobile", "ABC"),
        "reply_regions": ("inner", "ring", "ABC"),
        "reply_prompts": (
            "names",
            "template",
            "coarse",
            "fine",
            "missing",
            "shuffled",
            "unrelated",
            "ABC",
        ),
        "reply_transfer": ("reverse", "h13", "h18", "joint"),
    }.items():
        rows = []
        for scene in (*TARGETS, "MUUFL"):
            conditions_here = conditions
            if table == "reply_transfer":
                conditions_here = conditions[1:] if scene == "MUUFL" else ("reverse",)
            packs = [
                groups.get(("main" if c == "ABC" else c, scene, c, "whole"), {}) for c in conditions_here
            ]
            if not all(packs):
                continue
            matched = sorted(set.intersection(*(set(d) for d in packs)))
            if not matched:
                continue
            for name, group in zip(conditions_here, packs):
                r = dict(
                    Scene=scene,
                    Target=group[matched[0]]["Target"],
                    Condition=name,
                    N=len(matched),
                    Seeds=" ".join(map(str, matched)),
                )
                for metric in METRICS:
                    data = [group[i][metric] for i in matched]
                    r[metric] = np.mean(data)
                    r[metric + "_SD"] = np.std(data, ddof=1) if len(data) > 1 else None
                rows.append(r)
        write_csv(out / (table + ".csv"), rows)
    costs = []
    for scene in TARGETS:
        for seed, r in groups.get(("timing", scene, "timing", "whole"), {}).items():
            costs.append(
                dict(
                    Scene=scene,
                    Seed=seed,
                    Epoch=r["Epoch"],
                    Params_M=r["params"] / 1e6,
                    Trainable_M=r["trainable"] / 1e6,
                    Frozen_M=r["frozen"] / 1e6,
                    GFLOPs=r.get("flops_G"),
                    Train_s=r.get("train_s"),
                    Test_s=r["test_s"],
                    Text_s=r.get("text_s"),
                    Text_pct=r.get("text_pct"),
                )
            )
    write_csv(out / "table11.csv", costs)


def main():
    parser = argparse.ArgumentParser(description='Rebuild VLDG-Net tables and figures from test.py outputs, without a GPU.\n\nEach metrics.json contains one list of records. Seed matching is within scene.\nOA, AA, recalls and kappa×100 use the 0–100 reporting scale. Empty cells\nmean undefined, e.g. a missing class after removing overlapping patches.\nOptional comparison CSV: Scene,Method,Seed,OA,AA,Kappa100[,Scope,Pixels].\nOnly whole-scene rows from the ten manuscript baselines enter Table 8.\n')
    parser.add_argument("--results", type=Path, default=Path("results"), help="Root of test outputs")
    parser.add_argument("--output", type=Path, default=Path("analysis"), help="New analysis directory")
    parser.add_argument("--baseline-csv", type=Path, help="Matched records from the ten baselines")
    parser.add_argument("--plots", action="store_true", help="Plot the parameter and n-shot grids")
    parser.add_argument("--font", type=Path, help="Optional Times New Roman TTF for the plots")
    parser.add_argument("--tsne", action="store_true", help="Project representative ABC runs on CPU")
    args = parser.parse_args()
    groups, files = load_runs(args.results)
    summary = summarize(groups, args.output)
    paper_tables(summary, args.output)
    supplementary_tables(groups, args.output)
    ablation(groups, args.output)
    response_checks(groups, files, args.output)
    if args.baseline_csv:
        compare(groups, args.baseline_csv, args.output)
    representatives(groups, files, args.output, args.tsne)
    if args.plots:
        figures(summary, args.output / "figures", args.font)
    print(f"{len(summary)} summaries written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
