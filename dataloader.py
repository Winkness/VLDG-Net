from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from dataset import compute, get_split, read_cube, read_labels


def load_data(
    data_path,
    scene,
    seed=100,
    *,
    shots=5,
    val_shots=20,
    patch=19,
    protocol="target",
    transfer=None,
    device="cpu",
):
    split = get_split(
        data_path, scene, seed, shots=shots, val_shots=val_shots, protocol=protocol, transfer=transfer
    )
    out = {key: torch.from_numpy(a) for key, a in split.items()}
    source = torch.as_tensor(read_cube(scene, False, data_path, transfer=transfer), device=device)
    out["tokens"] = compute(source, split["xy"], patch)
    if protocol == "source":
        validation = source
    else:
        del source
        validation = torch.as_tensor(read_cube(scene, True, data_path, transfer=transfer), device=device)
    out["val_tokens"] = compute(validation, split["val_xy"], patch)
    return out


def load_test(data_path, scene, *, patch=19, transfer=None, device="cpu"):
    mask = read_labels(scene, True, data_path, transfer=transfer) > 0
    xy = np.ascontiguousarray(np.argwhere(mask))
    cube = torch.as_tensor(read_cube(scene, True, data_path, transfer=transfer), device=device)
    return xy, compute(cube, xy, patch)


def load_truth(data_path, scene, xy, *, transfer=None):
    truth = read_labels(scene, True, data_path, transfer=transfer)
    xy = np.asarray(xy)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.issubdtype(xy.dtype, np.integer):
        raise ValueError("Expected integer (row, column) pairs.")
    if (xy < 0).any() or (xy >= truth.shape).any():
        raise ValueError("Coordinates outside the target scene.")
    labels = truth[tuple(xy.T)] - 1
    if (labels < 0).any():
        raise ValueError("Scoring requires labeled centers.")
    return labels


def load_labeled(data_path, scene, target=True, *, transfer=None, stride=10):
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer.")
    truth = read_labels(scene, target, data_path, transfer=transfer)
    xy = np.argwhere(truth > 0)[::stride].copy(order="C")
    labels = truth[tuple(xy.T)] - 1
    cube = read_cube(scene, target, data_path, transfer=transfer)
    raw = np.ascontiguousarray(cube[tuple(xy.T)])
    return xy, labels, truth.shape, raw


def evaluation_masks(xy, val_xy, patch=19):
    all_pixels = np.ones(len(xy), dtype=bool)
    if val_xy is None or len(val_xy) == 0:
        return {"whole": all_pixels}
    dist = cKDTree(np.asarray(val_xy)).query(np.asarray(xy), k=1, p=np.inf)[0]
    return {"whole": all_pixels, "excluded": dist > 0, "separated": dist >= patch}
