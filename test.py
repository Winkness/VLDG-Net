import argparse
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import dataset as ds
import dataloader as dl
from model import restore_model, features


def read_weight(path, device):
    job = torch.load(path, map_location="cpu", weights_only=True)
    if job.get("version") != 1:
        raise ValueError("Expected a VLDG-Net distribution checkpoint.")
    net = restore_model(job, arm=None, device=device)
    job.pop("state")
    return job, net.eval()


def metrics(y, pred, k):
    y, pred = np.asarray(y, np.int64), np.asarray(pred, np.int64)
    mat = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    n = int(mat.sum())
    if n == 0:
        raise ValueError("No pixels in this evaluation mask.")
    counts = mat.sum(1)
    hits = int(mat.trace())
    expected = int(counts @ mat.sum(0))
    recall = [100.0 * int(h) / int(c) if c else None for h, c in zip(mat.diagonal(), counts)]
    aa = float(np.mean(recall)) if counts.min() else None
    kappa = 100.0 * (hits * n - expected) / (n * n - expected) if expected != n * n else None
    return dict(
        Pixels=n,
        OA=100.0 * hits / n,
        AA=aa,
        Kappa100=kappa,
        **{f"Class_{i+1}": value for i, value in enumerate(recall)},
    )


@lru_cache(maxsize=1)
def query(data_path, scene, patch, transfer, device):
    xy, tokens = dl.load_test(data_path, scene, patch=patch, transfer=transfer, device=device)
    raw = tokens.to(device).transpose(0, 1).contiguous().transpose(0, 1)
    return xy, raw, features(raw)


@lru_cache(maxsize=1)
def image(data_path, scene, target, transfer):
    return ds.read_cube(scene, target, data_path, transfer=transfer)


def target_name(s, tr):
    if s == "MUUFL":
        return "MUUFL"
    names = (
        ("Houston 2013", "Pavia University", "Dioni")
        if tr == "reverse"
        else ("Houston 2018", "Pavia Center", "Loukia")
    )
    return names[ds.SCENES.index(s)]


@torch.no_grad()
def evaluate(
    path,
    data_path,
    device,
    *,
    results=None,
    maps=None,
    arrays=False,
    extra_rules=True,
    flops=False,
    quiet=False,
):
    job, net = read_weight(path, device)
    cfg = job["config"]
    exp, scene, seed = job["experiment"], job["scene"], job["seed"]
    tr = cfg["mode"] if cfg["mode"] in ds.TRANSFER else None
    patch = cfg["patch"]
    out = Path(exp) / scene / str(seed)
    names = list(job["arms"])
    epochs = list(job["epochs"])
    timing = exp == "timing"
    use_rules = exp == "main" and extra_rules and "ABC" in names
    use_source = job["protocol"] == "source"
    split = (
        None
        if use_source
        else ds.get_split(
            data_path, scene, seed, shots=cfg["shots"], val_shots=job["val_shots"], transfer=tr
        )
    )
    extra = {}
    if timing:
        from timing import online_test

        xy, pred, extra = online_test(net, data_path, scene, device, flops)
        clock_file = Path(path).with_name(Path(path).stem + "_timing.json")
        from language import bank

        frozen = bank()["parameters"]["RN50"]
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        extra.update(params=trainable + frozen, trainable=trainable, frozen=frozen)
        if clock_file.is_file():
            stat = json.loads(clock_file.read_text(encoding="utf8"))
            if (stat["scene"], stat["seed"], stat["best_epoch"], stat["trainable"]) != (
                scene,
                seed,
                epochs[0],
                trainable,
            ):
                raise ValueError("Training timestamps and model metadata disagree.")
            extra.update(
                train_s=stat["train_s"],
                text_s=stat["text_s"],
                text_pct=100 * stat["text_s"] / stat["train_s"],
                steps=stat["steps"],
                checks=stat["checks"],
            )
        pred = pred[None]
    else:
        xy, raw, feat = query(str(data_path), scene, patch, tr, str(device))
        if job["bands"] != raw.size(-1):
            raise ValueError("Image and weight band counts differ.")
        if hasattr(net, "trunk"):
            feat = (*feat, raw[:, 32:113])
        scores, z = net.infer(feat, return_features=True)
        if len(names) == 1:
            scores = scores[-1:]
        if use_rules:
            source = torch.as_tensor(image(str(data_path), scene, False, tr), device=device)
            support = ds.compute(source, split["xy"], patch).to(device).contiguous()
            labels = torch.tensor(split["y"], device=device, dtype=torch.long)
            zs = net.fuse(*net.project(net.training_features(support), net.matrices()))[-1]
            proto = F.normalize(F.one_hot(labels).float().T @ zs, dim=-1)
            similarities = z[-1] @ zs.T
            nearest = torch.stack([similarities[:, labels == i].amax(1) for i in range(len(proto))], -1)
            scores = torch.cat([scores, torch.stack((z[-1] @ net.prompts.T, z[-1] @ proto.T, nearest))])
            names += ["initial_text", "prototype", "nearest"]
            epochs += [epochs[-1]] * 3
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite classifier output.")
        pred = scores.argmax(-1).byte().cpu().numpy()
    if exp != "main":
        names = ["selected" if use_source else exp]
    if len(names) != len(pred):
        raise ValueError(f"Inconsistent prediction count in {path}")
    labels = ds.read_labels(scene, True, data_path, transfer=tr)
    truth = labels[tuple(xy.T)].astype(np.int64) - 1
    if truth.min() < 0:
        raise ValueError("Background in test mask")
    masks = dl.evaluation_masks(xy, None if use_source else split["val_xy"], patch)
    rows = []
    for name, p, ep in zip(names, pred, epochs):
        for scope, mask in masks.items():
            if scope == "separated":
                if name != "ABC":
                    continue
                scope = "spatial"
            row = dict(
                Experiment=exp,
                Scene=scene,
                Target=target_name(scene, tr),
                Condition=name,
                Scope=scope,
                Seed=seed,
                Epoch=ep,
                **metrics(truth[mask], p[mask], len(net.prompts)),
                **extra,
            )
            rows.append(row)
            if not quiet and scope == "whole":
                print(
                    f"{scene} {name} seed={seed} epoch={ep} OA={row['OA']:.6f} "
                    f"AA={row['AA']:.6f} Kappa100={row['Kappa100']:.6f}",
                    flush=True,
                )
        if maps:
            from analysis import save_map

            folder = Path(maps) / out
            folder.mkdir(parents=True, exist_ok=True)
            save_map(folder / f"{name}.png", scene, xy, p, shape=labels.shape)
        if arrays:
            payload = dict(coords=xy, pred=p, truth=truth, shape=labels.shape)
            if name == "ABC":
                st = dl.load_labeled(data_path, scene, target=False, stride=10)
                tg = dl.load_labeled(data_path, scene, target=True, stride=10)
                np.testing.assert_array_equal(tg[0], xy[::10])
                single = restore_model(net.state_dict(), arm="ABC", patch=patch, device=device)
                single_score, single_z = single.infer(feat, return_features=True)
                changed = int((single_score[0].argmax(-1).cpu().numpy() != p).sum())
                if changed:
                    print(f"single ABC vs batched ABC: {changed} different pixels")
                payload.update(
                    features=single_z[0, ::10].cpu().numpy(),
                    spectra=tg[3],
                    source_coords=st[0],
                    source_truth=st[1],
                    source_spectra=st[3],
                )
            folder = Path(results) / out
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{name}.npz", **payload)
    if results:
        folder = Path(results) / out
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metrics.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False), encoding="utf8"
        )
    return rows, xy, pred


def main():
    p = argparse.ArgumentParser(description='Replay a selected VLDG-Net checkpoint on raw MAT files. Labels are scored after inference.')
    p.add_argument("--data_path", type=Path, default=Path("data"))
    p.add_argument("--dataset", choices=(*ds.SCENES, ds.MU))
    p.add_argument("--experiment", default="main")
    p.add_argument("--seed", type=int, nargs="+", default=[100])
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument(
        "--weights", type=Path, help="Explicit single .pt file instead of the experiment path"
    )
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--cls_maps", type=Path, default=Path("cls_maps"))
    p.add_argument("--save_arrays", action="store_true", help="Write per-pixel data for analysis.py")
    p.add_argument("--no_maps", action="store_true")
    p.add_argument("--no_extra_rules", action="store_true")
    p.add_argument(
        "--flops", action="store_true", help="Repeat the timing forward pass with operator counting"
    )
    a = p.parse_args()
    if not a.weights and not a.dataset:
        p.error("Supply --dataset or --weights.")
    torch.set_num_threads(1)
    if a.device == "cuda":
        a.device = "cuda:0"
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_device(torch.device(a.device))
    files = (
        [a.weights]
        if a.weights
        else [a.checkpoints / a.experiment / a.dataset / f"{seed}.pt" for seed in a.seed]
    )
    rows = []
    for path in files:
        start = datetime.now(timezone.utc)
        r, _, _ = evaluate(
            path,
            a.data_path,
            a.device,
            results=a.results,
            maps=None if a.no_maps else a.cls_maps,
            arrays=a.save_arrays,
            extra_rules=not a.no_extra_rules,
            flops=a.flops,
        )
        print(f"{path} started {start.isoformat()} finished {datetime.now(timezone.utc).isoformat()}")
        rows.extend(r)
    if len(files) > 1:
        for name in dict.fromkeys(r["Condition"] for r in rows):
            q = [r for r in rows if r["Condition"] == name and r["Scope"] == "whole"]
            print(
                name,
                "n =",
                len(q),
                " ".join(
                    f"{k}={np.mean(v):.4f}±{np.std(v,ddof=1):.4f}"
                    for k in ("OA", "AA", "Kappa100")
                    if (v := [r[k] for r in q])
                ),
            )


if __name__ == "__main__":
    main()
