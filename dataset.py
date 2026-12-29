from __future__ import annotations

from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCENES = ("Houston", "Pavia", "HyRANK")
SEEDS = tuple(range(100, 110))
ARMS = ("Base", "A", "B", "C", "AB", "AC", "BC", "ABC")
NAMES = (("Houston13", "Houston18"), ("paviaU", "paviaC"), ("Dioni", "Loukia"))
K = (7, 7, 12)
BANDS = (48, 102, 176)
SHAPES = (((954, 210), (954, 210)), ((610, 340), (1096, 715)), ((250, 1376), (249, 945)))
TRANSFER = ("reverse", "h13", "h18", "joint")
MU = "MUUFL"
MU_CLASSES = ("trees", "grass", "road", "water", "buildings")
UNRELATED = (
    "violin",
    "teapot",
    "scarf",
    "pencil",
    "suitcase",
    "guitar",
    "hammer",
    "chessboard",
    "spoon",
    "trumpet",
    "clock",
    "newspaper",
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def scene_index(scene):
    names = (*SCENES, MU)
    if isinstance(scene, Integral) and not isinstance(scene, bool) and 0 <= scene < len(names):
        return int(scene)
    if isinstance(scene, str):
        for i, name in enumerate(names):
            if scene.lower() == name.lower():
                return i
    raise ValueError(f"Unknown scene {scene!r}. Expected one of {names}.")


def _task(scene, transfer):
    d = scene_index(scene)
    if transfer in (None, "standard", "forward", "none"):
        transfer = "h13" if d == 3 else None
    _check(transfer is None or transfer in TRANSFER, f"Unknown transfer task {transfer!r}.")
    _check(
        (d == 3) == (transfer in TRANSFER[1:]),
        "Use MUUFL with h13/h18/joint and a standard pair for reverse transfer.",
    )
    return d, transfer


def mat(path, name):
    if h5py.is_hdf5(str(path)):
        with h5py.File(path, "r") as stream:
            return np.asarray(stream[name])
    return loadmat(path, variable_names=[name])[name]


def _file(root, scene, filename):
    root = Path(root).expanduser()
    for folder in (root / scene, root / "raw" / scene, root):
        path = folder / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {filename}. Expected {root / scene / filename}.")


def map_name(scene, target=True):
    d = scene_index(scene)
    if d == 3:
        return "All_Label.mat"
    return NAMES[d][int(target)] + ("_gt_out68.mat" if d == 2 else "_7gt.mat")


def _scale(x):
    norm = np.linalg.norm(x[::3, ::3], axis=-1)
    return np.ascontiguousarray(x / np.median(norm[norm > 1e-7]), dtype=np.float32)


def _muufl(root, target, transfer, labels):
    if target:
        if labels:
            a = mat(_file(root, MU, "All_Label.mat"), "All_Label")
            y = np.zeros_like(a, dtype=np.int64)
            for cls, original in enumerate((1, 2, 5, 6, 8), 1):
                y[a == original] = cls
            return y
        raw = mat(_file(root, MU, "HSI_data.mat"), "HSI_data")
        _check(raw.shape == (325, 220, 64), "Expected a 325 × 220 × 64 MUUFL cube.")
        idx = np.linspace(0, 63, 48)[:, None]
        weights = (1 - np.abs(idx - np.arange(64)[None, :]) / (64 / 48)).clip(0)
        return _scale(raw.astype("f") @ (weights / weights.sum(1, keepdims=True)).astype("f").T)

    parts = []
    for second in [False, True] if transfer == "joint" else [transfer == "h18"]:
        if labels:
            a = read_labels(0, second, root)
            part = np.asarray([0, 2, 2, 1, 4, 5, 5, 3], dtype=np.int64)[a]
        else:
            part = _scale(read_cube(0, second, root))
        if transfer == "joint":
            pad = ((0, 0), (24, 0) if second else (0, 24))
            part = np.pad(part, pad) if labels else np.pad(part, (*pad, (0, 0)), mode="reflect")
        parts.append(part)
    return np.concatenate(parts, axis=1)


def read_cube(scene, target=True, data_path=DATA, *, transfer=None):
    d, kind = _task(scene, transfer)
    if d == 3:
        return _muufl(data_path, target, kind, False)
    side = int(bool(target) ^ (kind == "reverse"))
    path = _file(data_path, SCENES[d], NAMES[d][side] + ".mat")
    x = mat(path, "ori_data")
    if d == 0:
        x = x.transpose(1, 2, 0)
    _check(x.shape == (*SHAPES[d][side], BANDS[d]), f"Unexpected shape {x.shape} in {path}.")
    _check(np.isfinite(x).all(), f"Nonfinite spectra in {path}.")
    return np.ascontiguousarray(x, dtype=np.float32)


def read_labels(scene, target=True, data_path=DATA, *, transfer=None):
    d, kind = _task(scene, transfer)
    if d == 3:
        return _muufl(data_path, target, kind, True)
    side = int(bool(target) ^ (kind == "reverse"))
    path = _file(data_path, SCENES[d], map_name(d, side))
    y = mat(path, "map")
    _check(
        y.shape == SHAPES[d][side] and np.array_equal(np.unique(y), np.arange(K[d] + 1)),
        f"Expected a {K[d]}-class map in {path}.",
    )
    return np.ascontiguousarray(y, dtype=np.int64)


def _five_shot(y, seed):
    groups = [np.argwhere(y == c) for c in range(1, int(y.max()) + 1)]
    rng = np.random.default_rng(seed)
    for _ in range(500):
        anchors = np.stack([g[rng.integers(len(g))] for g in groups])
        free = [g[(np.abs(g[:, None] - anchors).max(2) > 12).all(1)] for g in groups]
        if min(map(len, free)) >= 4:
            return np.vstack([a[rng.choice(len(a), 4, replace=False)] for a in free] + [anchors])
    raise ValueError("Could not draw five separated source samples per class. Try another seed.")


def _support(y, d, seed, shots, kind):
    if kind == "reverse":
        rng = np.random.default_rng(seed + 1000 * d + 64000)
        pools = [np.argwhere(y == c) for c in range(1, K[d] + 1)]
        return np.vstack([a[rng.choice(len(a), shots, replace=False)] for a in pools])
    if d == 3:
        out = []
        for i in range(len(MU_CLASSES)):
            group = np.argwhere(y == i + 1)
            for source in [1, 2] if kind == "joint" else [1 if kind == "h13" else 2]:
                pool, count = group, shots
                if kind == "joint":
                    pool = group[(group[:, 1] < y.shape[1] // 2) == (source == 1)]
                    count = shots // 2 + (shots % 2) * ((seed + i + source) % 2)
                rng = np.random.default_rng(90000 + seed + 1000 * source + 100 * i)
                out.append(pool[rng.choice(len(pool), shots, replace=False)[:count]])
        return np.vstack(out)

    fixed = _five_shot(y, seed)
    if shots == 5:
        return fixed
    rng = np.random.default_rng(132700 + seed + 1000 * d)
    out = []
    for c in range(1, K[d] + 1):
        base = fixed[y[tuple(fixed.T)] == c]
        order = rng.permutation(5)
        mask = y == c
        mask[tuple(base.T)] = False
        pool = np.argwhere(mask)
        _check(len(pool) >= shots - 5, f"Fewer than {shots} source samples in class {c}.")
        count = min(len(pool), max(15, shots - 5))
        more = pool[rng.choice(len(pool), count, replace=False)]
        out.append(np.vstack((base[order], more))[:shots])
    return np.vstack(out)


def get_split(data_path, scene, seed=100, *, shots=5, val_shots=20, protocol="target", transfer=None):
    d, kind = _task(scene, transfer)
    _check(isinstance(shots, Integral) and shots > 0, "shots must be a positive integer.")
    _check(protocol in ("source", "target"), "Expected protocol='source' or 'target'.")
    source = read_labels(d, False, data_path, transfer=kind)
    xy = np.ascontiguousarray(_support(source, d, int(seed), int(shots), kind), dtype=np.int64)
    labels = source[tuple(xy.T)] - 1
    _check(np.all(np.bincount(labels) == shots), "Unbalanced source sample.")
    _check(len(np.unique(xy, axis=0)) == len(xy), "Duplicate source centers.")
    if protocol == "source":
        centers = np.argwhere(source > 0)
        keep = source > 0
        keep[tuple(xy.T)] = False
        idx = np.flatnonzero(keep[tuple(centers.T)])
        val_map = source
    else:
        _check(
            isinstance(val_shots, Integral) and val_shots > 0, "val_shots must be a positive integer."
        )
        val_map = read_labels(d, True, data_path, transfer=kind)
        centers = np.argwhere(val_map > 0)
        y = val_map[tuple(centers.T)] - 1
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), d])))
        picks = []
        for c in range(int(source.max())):
            candidates = np.flatnonzero(y == c)
            _check(
                len(candidates) >= val_shots, f"Only {len(candidates)} validation centers in class {c}."
            )
            picks.append(rng.choice(candidates, val_shots, replace=False))
        idx = np.sort(np.concatenate(picks))
    val_xy = centers[idx]
    return dict(xy=xy, y=labels, val_xy=val_xy, val_y=val_map[tuple(val_xy.T)] - 1, val_index=idx)


def _outer_mask(device):
    pos = torch.arange(19, device=device) - 9
    return torch.maximum(pos[:, None].abs(), pos[None, :].abs()) > 4


def pool_patch(patch):
    small = patch[:, 8:11, 8:11].flatten(1, 2)
    inner = patch[:, 5:14, 5:14].flatten(1, 2)
    rim = patch[:, _outer_mask(patch.device)]
    return torch.stack(
        (patch[:, 9, 9], small.mean(1), inner.mean(1), inner.std(1), rim.mean(1), rim.std(1)),
        dim=1,
    )


def extra(patch):
    inner = patch[:, 5:14, 5:14]
    small = patch[:, 8:11, 8:11]
    mid = patch[:, 7:12, 7:12].flatten(1, 2)
    outer = _outer_mask(patch.device)
    rim = patch[:, outer]

    def grad(x, mask=None):
        dh = x.diff(dim=1).abs()
        dw = x.diff(dim=2).abs()
        if mask is None:
            dh = dh.flatten(1, 2)
            dw = dw.flatten(1, 2)
        else:
            dh = dh[:, mask[:-1] & mask[1:]]
            dw = dw[:, mask[:, :-1] & mask[:, 1:]]
        return (dh.mean(1) + dw.mean(1)) / 2

    local = torch.stack(
        (
            small.std((1, 2)),
            mid.mean(1),
            mid.std(1),
            mid.amax(1) - mid.amin(1),
            grad(inner),
            grad(patch, outer),
            rim.amax(1) - rim.amin(1),
        ),
        dim=1,
    )
    tiles = inner.reshape(len(patch), 3, 3, 3, 3, -1).mean((2, 4)).flatten(1, 2)
    return torch.cat((local, tiles[:, :4], tiles[:, 5:]), dim=1)


def morphology(patch):
    z = patch[:, 5:14, 5:14].permute(0, 3, 1, 2).contiguous()
    signals = []
    for size in (3, 5):

        def dilate(t):
            return F.max_pool2d(t, size, 1, padding=size // 2)

        bright = (z - dilate(-dilate(-z))).clamp_min(0)
        dark = (-dilate(-dilate(z)) - z).clamp_min(0)
        signals.extend(
            (
                bright.mean((2, 3)),
                dark.mean((2, 3)),
                bright[:, :, 3:6, 3:6].mean((2, 3)),
                dark[:, :, 3:6, 3:6].mean((2, 3)),
            )
        )
    return torch.stack(signals, dim=1)


def pixels(patch):
    inner = patch[:, 5:14, 5:14]
    return inner.reshape(len(patch), 3, 3, 3, 3, -1).transpose(2, 3).reshape(len(patch), 81, -1)


def _measurements(patch, outer, radius, quantiles):
    center = patch.size(1) // 2
    region = slice(center - radius, center + radius + 1)
    inner = patch[:, region, region]
    if radius != 4:
        inner = F.interpolate(
            inner.permute(0, 3, 1, 2), size=9, mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
    inside = F.pad(inner, (0, 0, 5, 5, 5, 5))
    rim = patch[:, outer]
    local = pool_patch(inside)
    local[:, 4] = rim.mean(1)
    local[:, 5] = rim.std(1)
    cues = extra(inside)
    row = patch.diff(dim=1).abs()[:, outer[:-1] & outer[1:]]
    col = patch.diff(dim=2).abs()[:, outer[:, :-1] & outer[:, 1:]]
    cues[:, 5] = (row.mean(1) + col.mean(1)) / 2
    cues[:, 6] = rim.amax(1) - rim.amin(1)
    return torch.cat(
        (local, quantiles[None].expand(len(patch), -1, -1), cues, morphology(inside), pixels(inside)),
        dim=1,
    )


def _padded(x, patch):
    q = patch // 2
    return F.pad(x.permute(2, 0, 1)[None], (q,) * 4, mode="reflect")[0].permute(1, 2, 0)


def _windows(padded, xy, steps):
    row, col = xy.T
    return padded[row[:, None, None] + steps[:, None], col[:, None, None] + steps[None, :]]


@torch.no_grad()
def compute(x, xy, patch=19):
    _check(patch in (6, 13, 19, 25, 31), "Use a window size of 6, 13, 19, 25 or 31.")
    _check(x.ndim == 3 and x.dtype == torch.float32, "Expected a float32 H × W × D tensor.")
    coords = torch.as_tensor(xy, device=x.device)
    _check(coords.ndim == 2 and coords.shape[1] == 2 and len(coords) > 0, "Expected N × 2 centers.")
    _check(coords.dtype in (torch.int32, torch.int64), "Centers must be integers.")
    _check(
        bool(((coords >= 0) & (coords < coords.new_tensor(x.shape[:2]))).all()), "Center out of bounds."
    )
    padded = _padded(x, patch)
    steps = torch.arange(patch, device=x.device)
    lattice = x[::3, ::3].reshape(-1, x.size(-1))
    ref = torch.quantile(lattice, x.new_tensor([0.02, 0.50, 0.98]), dim=0)
    tokens = torch.empty((len(coords), 113, x.size(-1)), dtype=torch.float32, device="cpu")

    if patch == 19:
        pooled = torch.cat([pool_patch(_windows(padded, part, steps)) for part in coords.split(512)])
        tokens[:, :9].copy_(torch.cat((pooled, ref[None].expand(len(pooled), -1, -1)), dim=1))
    else:
        offset = steps - patch // 2
        radius = 1 if patch == 6 else 4
        outer = torch.maximum(offset[:, None].abs(), offset[None, :].abs()) > radius

    for i, part in enumerate(coords.split(384)):
        win = _windows(padded, part, steps)
        block = tokens[384 * i : 384 * i + len(part)]
        if patch == 19:
            block[:, 9:].copy_(torch.cat((extra(win), morphology(win), pixels(win)), dim=1))
        else:
            block.copy_(_measurements(win, outer, radius, ref))
    return tokens


_TEXT = {
    "Houston": [
        [
            "grass healthy",
            "grass stressed",
            "trees",
            "water",
            "residential buildings",
            "non-residential buildings",
            "road",
        ],
        [
            "A hyperspectral image of grass healthy",
            "A hyperspectral image of grass stressed",
            "A hyperspectral image of trees",
            "A hyperspectral image of water",
            "A hyperspectral image of residential buildings",
            "A hyperspectral image of non-residential buildings",
            "A hyperspectral image of road",
        ],
        [
            "The grass healthy is next to the road",
            "The grass stressed is next to the road",
            "The trees are next to residential buildings or non residential buildings",
            "The water has a smooth surface",
            "Residential buildings are densely packed",
            "The shapes of the non-residential buildings are inconsistent",
            "Trees grew along the road",
        ],
        [
            "The grass healthy is dark green",
            "The grass stressed is pale green",
            "The trees appear as small circles",
            "The water appears dark blue or black",
            "Residential buildings appear as small blocks",
            "Non-residential buildings appear as large blocks",
            "The road appear as elongated strip shape",
        ],
        [
            "A patch showing grass healthy.",
            "A patch showing grass stressed.",
            "A patch showing trees.",
            "A patch showing water.",
            "A patch showing residential buildings.",
            "A patch showing non-residential buildings.",
            "A patch showing road.",
        ],
    ],
    "Pavia": [
        ["tree", "asphalt", "brick", "bitumen", "shadow", "meadow", "bare soil"],
        [
            "A hyperspectral image of trees",
            "A hyperspectral image of asphalt",
            "A hyperspectral image of brick",
            "A hyperspectral image of bitumen",
            "A hyperspectral image of shadow",
            "A hyperspectral image of meadow",
            "A hyperspectral image of bare soil",
        ],
        [
            "The trees beside the road",
            "Trees grew along the asphalt road",
            "Brick is a kind of road material",
            "Bitumen is a material for building surfaces",
            "The shadows next to buildings",
            "The surface of the meadow is green with grass",
            "No grass on the surface of bare soil",
        ],
        [
            "The trees appear as small circles",
            "The asphalt road appears as an elongated strip shape",
            "Bricks are generally arranged in strips",
            "Bitumen is a widely used waterproof material",
            "The shadow appears black",
            "The meadow is pale green",
            "The bare soil appears grayish-black color",
        ],
        [
            "A patch showing tree.",
            "A patch showing asphalt.",
            "A patch showing brick.",
            "A patch showing bitumen.",
            "A patch showing shadow.",
            "A patch showing meadow.",
            "A patch showing bare soil.",
        ],
    ],
    "HyRANK": [
        [
            "dense urban fabric",
            "mineral extractions sites",
            "non irrigated arable land",
            "fruit trees",
            "olive groves",
            "coniferous forest",
            "dense sderophyllous vegetation",
            "sparce sderophyllous vegetation",
            "sparce vegetated areas",
            "rocks and sand",
            "water",
            "coastal water",
        ],
        [
            "A hyperspectral image of dense urban fabric",
            "A hyperspectral image of mineral extraction sites",
            "A hyperspectral image of non-irrigated arable land",
            "A hyperspectral image of fruit trees",
            "A hyperspectral image of olive groves",
            "A hyperspectral image of coniferous forest",
            "A hyperspectral image of dense sclerophyllous vegetation",
            "A hyperspectral image of space sclerophyllous vegetation",
            "A hyperspectral image of space vegetated areas",
            "A hyperspectral image of rocks and sand",
            "A hyperspectral image of water",
            "A hyperspectral image of coastal water",
        ],
        [
            "Dense urban fabric beside non-irrigated arable land",
            "Mineral extraction sites beside dense sclerophyllous vegetation",
            "Non-irrigated arable land beside olive groves",
            "Fruit trees beside olive groves",
            "Olive groves beside sparse sclerophyllous vegetation",
            "Coniferous forest beside rocks and sand",
            "Dense sclerophyllous vegetation beside sparse sclerophyllous vegetation",
            "Sparse sclerophyllous vegetation beside dense sclerophyllous vegetation",
            "Sparse vegetated areas beside sparse sclerophyllous vegetation",
            "Rocks and sand beside coniferous forest",
            "Water beside coastal water",
            "Coastal water beside water",
        ],
        [
            "The dense urban fabric is an irregular mass shape",
            "Mineral extraction sites are elongated in shape",
            "The shape of non-irrigated arable land is irregularly dense",
            "Fruit trees are shaped like dense small circles",
            "Olive groves are shaped like rectangles of varying sizes",
            "The shape of the coniferous forest is irregular and small",
            "The shape of the dense sclerophyllous vegetation is scattered in large rectangles",
            "The shape of the sparse sclerophyllous vegetation is irregular and clustered",
            "The shape of the sparse vegetated areas is small rectangles clustered together",
            "The rocks and sand appear white",
            "The water appears blue",
            "Coastal water appears light blue",
        ],
        [
            "A patch showing dense urban fabric.",
            "A patch showing mineral extractions sites.",
            "A patch showing non irrigated arable land.",
            "A patch showing fruit trees.",
            "A patch showing olive groves.",
            "A patch showing coniferous forest.",
            "A patch showing dense sderophyllous vegetation.",
            "A patch showing sparce sderophyllous vegetation.",
            "A patch showing sparce vegetated areas.",
            "A patch showing rocks and sand.",
            "A patch showing water.",
            "A patch showing coastal water.",
        ],
    ],
}


def _indices(d, variant):
    ids = {
        "full": (1, 2, 3),
        "combined": (1, 2, 3),
        "RN50": (1, 2, 3),
        "names": (0, 0, 0),
        "coarse": (1, 1, 1),
        "template": (4, 4, 4),
        "missing": (1, 2, 1),
        "shuffled": (1, 2, 3),
    }
    _check(variant in ids, f"Unknown text variant {variant!r}.")
    perm = np.arange(K[d])
    if variant == "shuffled":
        rng = np.random.default_rng(32000 + d)
        order = rng.permutation(K[d])
        while (order == perm).any():
            order = rng.permutation(K[d])
        perm = order
    return ids[variant], perm


def prompts(scene, variant="full"):
    d = scene_index(scene)
    if d == 3:
        return [
            [fmt.format(c) for c in MU_CLASSES]
            for fmt in (
                "A hyperspectral image of {}.",
                "An aerial view of {}.",
                "A remote sensing image of {}.",
            )
        ]
    bank = _TEXT[SCENES[d]]
    if variant == "bank":
        return [row.copy() for row in bank]
    if variant == "fine":
        return [bank[2].copy(), bank[3].copy()]
    if variant == "unrelated":
        return [list(UNRELATED[: K[d]]) for _ in range(3)]
    idx, order = _indices(d, variant)
    return [bank[idx[0]].copy()] + [[bank[i][c] for c in order] for i in idx[1:]]


def select_text(bank, scene, variant="full"):
    d = scene_index(scene)
    if d == 3:
        _check(tuple(bank.shape[:2]) == (3, 5), "MUUFL expects three groups of five descriptions.")
        return bank
    if variant == "unrelated":
        _check(bank.ndim == 2 and len(bank) >= K[d], "Encode the unrelated nouns together.")
        return bank[: K[d]].unsqueeze(0).repeat(3, 1, 1)
    _check(bank.ndim == 3 and tuple(bank.shape[:2]) == (5, K[d]), "Expected a [5,K,E] text bank.")
    if variant in ("zero_text", "no_text"):
        out = bank.new_zeros(3, K[d], bank.size(-1))
        if variant == "no_text":
            out[:, :, : K[d]] = torch.eye(K[d], dtype=out.dtype, device=out.device)
        return out
    if variant == "fine":
        return torch.stack((0.5 * (bank[2] + bank[3]), bank[2], bank[3]))
    idx, order = _indices(d, variant)
    result = bank[list(idx)]
    if variant == "shuffled":
        result[1:] = result[1:, torch.as_tensor(order, device=bank.device)]
    return result


@torch.no_grad()
def visual_prototypes(data_path, scene, xy, y, visual, variant="visual", *, device="cpu", patch=19):
    _check(variant in ("visual", "brightness"), "Expected visual or brightness.")
    d = scene_index(scene)
    x = torch.as_tensor(read_cube(d, False, data_path), device=device)
    image = torch.stack([v.mean(-1) for v in x.chunk(6, -1)[4:0:-1][:3]], -1)
    lo, hi = torch.quantile(image[::3, ::3].flatten(0, 1), image.new_tensor([0.01, 0.99]), dim=0)
    padded = _padded(image, patch)
    coords = torch.as_tensor(xy, dtype=torch.long, device=device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    steps = torch.arange(patch, device=device)
    mean = image.new_tensor([0.48145466, 0.4578275, 0.40821073])
    std = image.new_tensor([0.26862954, 0.26130258, 0.27577711])
    views = []
    for group in coords.split(192):
        z = _windows(padded, group, steps)
        norm = (z - lo) / (hi - lo).clamp_min(1.0e-5)
        delta = norm - norm.mean((1, 2), True)
        texture = 0.5 + 0.23 * delta / (delta.square().mean((1, 2), True) + 0.0009).sqrt()
        rgb = (torch.cat((norm, texture), 0).clamp(0, 1) - mean) / std
        pic = F.interpolate(rgb.permute(0, 3, 1, 2), size=224, mode="bicubic", align_corners=False)
        views.append(torch.stack(visual(pic.to(dtype=next(visual.parameters()).dtype)).float().chunk(2)))
    features = F.normalize(torch.cat(views, 1), dim=2)
    class_vectors = F.normalize(
        torch.stack([features[:, labels == c].mean(1) for c in range(K[d])], 1), dim=-1
    )
    if variant == "brightness":
        return class_vectors[0:1].repeat(3, 1, 1)
    return torch.stack((F.normalize(class_vectors.mean(0), dim=-1), class_vectors[0], class_vectors[1]))
