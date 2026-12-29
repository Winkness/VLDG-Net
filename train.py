import argparse
import math
from contextlib import nullcontext
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import dataset as ds
import dataloader as dl
from augment import augment, exposure
from language import ALIAS, class_inputs
from model import ARMS, VLDGNet, BLOCKS, features


def parser():
    p = argparse.ArgumentParser(description='Train VLDG-Net from raw MAT data, select by validation AA, and save weights only.')
    p.add_argument("--dataset", "--scene", choices=(*ds.SCENES, ds.MU), required=True)
    p.add_argument("--source_name", help="Optional MAT stem; checked against the chosen scene.")
    p.add_argument("--target_name", help="Optional MAT stem; checked against the chosen scene.")
    p.add_argument("--data_path", type=Path, default=Path("data"))
    p.add_argument("--clip_dir", type=Path, default=Path("checkpoints/clip"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints/retrained"))
    p.add_argument(
        "--experiment", default="main", help="Output subdirectory; set the hyperparameters explicitly."
    )
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, nargs="+", default=[100])
    p.add_argument("--num_epoch", "--epochs", type=int, default=200)
    p.add_argument("--val_interval", type=int, default=10)
    p.add_argument("--lr", "--learning_rate", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--source_per_class", "--shots", type=int, default=5)
    p.add_argument("--target_per_class", "--val_shots", type=int, default=20)
    p.add_argument(
        "--batch_size", type=int, default=0, help="Full support set, automatically K times shots when 0."
    )
    p.add_argument(
        "--bands", "--num_bands", type=int, default=0, help="Check the MAT spectral dimension; 0=auto."
    )
    p.add_argument("--patch_size", type=int, choices=(6, 13, 19, 25, 31), default=19)
    p.add_argument("--encoder", choices=ALIAS, default="RN50")
    p.add_argument(
        "--text_mode",
        choices=("frozen", "encode"),
        default="frozen",
        help="Use the frozen CLIP class vectors or re-encode the prompts from CLIP weights.",
    )
    p.add_argument(
        "--prompt",
        choices=(
            "full",
            "names",
            "coarse",
            "fine",
            "missing",
            "shuffled",
            "template",
            "unrelated",
            "visual",
            "brightness",
            "no_text",
            "zero_text",
        ),
        default="full",
    )
    p.add_argument("--model", choices=("all", *ARMS), default="all")
    p.add_argument(
        "--mode", choices=("standard", "inner", "ring", "cnn", "mobile", "mamba"), default="standard"
    )
    p.add_argument(
        "--transfer", choices=ds.TRANSFER, help="Reverse a scene pair or use the MUUFL transfer setting."
    )
    p.add_argument("--width", type=int, choices=(16, 32, 64, 128, 256), default=64)
    p.add_argument("--init_scale", type=float, default=8.0)
    p.add_argument("--lambda_a", type=float, default=1.0, help="CRAM relation loss")
    p.add_argument("--lambda_b", type=float, default=1.0, help="MSRM recovery loss")
    p.add_argument("--lambda_c", type=float, default=1.0, help="ORCM consistency loss")
    p.add_argument("--protocol", choices=("target", "source"), default="target")
    p.add_argument(
        "--search", action="store_true", help="Select one candidate per seed using source labels."
    )
    p.add_argument("--lr_candidates", type=float, nargs="+", default=[0.1, 0.01, 0.001, 0.0001, 0.00001])
    p.add_argument("--patch_candidates", type=int, nargs="+", default=[6, 13, 19, 25, 31])
    p.add_argument("--encoder_candidates", nargs="+", choices=ALIAS, default=list(ALIAS))
    p.add_argument(
        "--timing", action="store_true", help="Measure a single ABC with online features at every epoch."
    )
    p.add_argument(
        "--deterministic_cudnn",
        action="store_true",
        help="Request deterministic cuDNN algorithms for new CNN control runs.",
    )
    p.add_argument(
        "--no_graph", action="store_true", help="Use eager training rather than CUDA graph replay."
    )
    p.add_argument(
        "--overwrite", action="store_true", help="Allow replacement of existing training output."
    )
    return p


def validate(a):
    if a.dataset == ds.MU:
        if a.transfer not in ("h13", "h18", "joint"):
            raise ValueError("MUUFL requires --transfer h13, h18, or joint")
        k, bands = 5, 48
        names = (
            dict(h13="Houston13", h18="Houston18", joint="Houston13+Houston18")[a.transfer],
            "MUUFL",
        )
    else:
        j = ds.SCENES.index(a.dataset)
        k, bands = ds.K[j], ds.BANDS[j]
        if a.transfer not in (None, "reverse"):
            raise ValueError("h13, h18 and joint require --dataset MUUFL")
        names = ds.NAMES[j][::-1] if a.transfer == "reverse" else ds.NAMES[j]
    if any(x and x != y for x, y in zip((a.source_name, a.target_name), names)):
        raise ValueError(f"MAT names for this scene pair: {names}")
    if a.bands not in (0, bands):
        raise ValueError(f"Expected {bands} bands")
    if a.batch_size not in (0, k * a.source_per_class):
        raise ValueError(f"The support set has {k*a.source_per_class} centres; pass this value or 0.")
    a.batch_size, a.bands = k * a.source_per_class, bands
    if min(a.lr, a.num_epoch, a.source_per_class, a.val_interval) <= 0:
        raise ValueError("Use positive hyperparameters and at least one epoch.")
    if a.mode in BLOCKS and a.model != "ABC":
        raise ValueError("Alternative visual backbones use --model ABC.")
    if a.encoder != "RN50" and a.prompt != "full":
        raise ValueError("Prompt variants are defined for RN50.")
    if a.search and (a.protocol != "source" or a.transfer or a.mode != "standard" or a.model != "all"):
        raise ValueError(
            "Source selection requires --protocol source --model all and the standard forward pair."
        )
    if a.protocol == "source" and a.transfer:
        raise ValueError("Source-only selection uses the three forward transfers.")
    if a.timing or a.experiment == "timing":
        if not (
            a.timing
            and a.experiment == "timing"
            and a.protocol == "target"
            and a.model == "ABC"
            and a.encoder == "RN50"
            and a.mode == "standard"
            and a.prompt == "full"
            and a.transfer is None
            and a.lr == 0.001
            and a.weight_decay == 1e-6
            and a.num_epoch == 200
            and a.val_interval == 10
            and a.source_per_class == 5
            and a.target_per_class == 20
            and a.patch_size == 19
            and a.width == 64
            and a.init_scale == 8
            and a.lambda_a == a.lambda_b == a.lambda_c == 1
        ):
            raise ValueError("For comparable timing use the explicit timing command in train.sh.")
    if not a.experiment or Path(a.experiment).name != a.experiment or a.experiment == "..":
        raise ValueError("Use a directory name for --experiment.")


def configurations(a):
    cfg = dict(
        name="default" if a.search or a.experiment in ("main","timing") else a.experiment,
        patch=a.patch_size,
        lr=a.lr,
        text=ALIAS[a.encoder] if a.prompt == "full" else a.prompt,
        weights=[a.lambda_a, a.lambda_b, a.lambda_c],
        width=a.width,
        scale=a.init_scale,
        shots=a.source_per_class,
        mode=a.transfer or a.mode,
    )
    yield cfg
    if a.search:
        for rate in a.lr_candidates:
            if rate != cfg["lr"]:
                yield dict(cfg, name=f"lr_{rate}", lr=rate)
        for patch in a.patch_candidates:
            if patch != cfg["patch"]:
                yield dict(cfg, name=f"p{patch}", patch=patch)
        for enc in a.encoder_candidates:
            if enc != a.encoder:
                yield dict(cfg, name=ALIAS[enc].replace("clip", "vit"), text=ALIAS[enc])


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def counts(net, frozen):
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad) // len(net.arms)
    return dict(trainable=trainable, frozen=frozen, total=trainable + frozen)


def rank_aa(pred, truth, k):
    counts = np.bincount(truth, minlength=k)
    if not counts.min():
        raise ValueError("All classes must be represented in validation.")
    hits = np.bincount(truth[truth == pred], minlength=k)
    return sum(Fraction(int(h), int(c)) for h, c in zip(hits, counts)) / k


@lru_cache(maxsize=1)
def source_bank(path, scene, patch, device):
    xy = np.argwhere(ds.read_labels(scene, False, path) > 0)
    raw = torch.as_tensor(ds.read_cube(scene, False, path), device=device)
    tokens = ds.compute(raw, xy, patch)
    return xy, tokens, features(tokens.to(device))


def prepare(a, seed, cfg, device):
    scene, patch = a.dataset, cfg["patch"]
    if a.protocol == "target":
        batch = dl.load_data(
            a.data_path,
            scene,
            seed,
            shots=cfg["shots"],
            val_shots=a.target_per_class,
            patch=patch,
            transfer=a.transfer,
            device=device,
        )
        return batch, None
    split = ds.get_split(a.data_path, scene, seed, shots=cfg["shots"], protocol="source")
    xy, tokens, feat = source_bank(a.data_path, scene, patch, device)
    index = {tuple(p): i for i, p in enumerate(xy)}
    train = [index[tuple(p)] for p in split["xy"]]
    batch = {key: torch.from_numpy(ar) for key, ar in split.items()}
    batch["tokens"] = tokens[train].contiguous()
    valid = batch["val_index"].to(device)
    return batch, tuple(x.index_select(0, valid) for x in feat)


def fit(a, seed, cfg, device):
    start = utc()
    start_ns = clock(device)
    batch, query = prepare(a, seed, cfg, device)
    x, y, xy = [batch[key].to(device).contiguous() for key in ("tokens", "y", "xy")]
    if x.shape != (a.batch_size, 113, a.bands):
        raise ValueError(f"Unexpected input: {x.shape}")
    batch = dict(batch, seed=seed)
    text, frozen = class_inputs(a, cfg, batch, device)
    truth = batch["val_y"].numpy()
    torch.manual_seed(seed)
    arms = ARMS if a.model == "all" else (a.model,)
    model = VLDGNet(
        text.to(device),
        y,
        x,
        xy,
        arms=arms,
        patch=cfg["patch"],
        width=cfg["width"],
        init_scale=cfg["scale"],
        loss_weights=tuple(cfg["weights"]),
        mode=a.mode,
        seed=seed,
    )
    n = counts(model, frozen)
    cuda = device.type == "cuda"
    lr = torch.tensor(cfg["lr"], device=device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=a.weight_decay, capturable=cuda, fused=cuda
    )
    horizon = max(200, a.num_epoch)
    schedule = augment(x, y, xy, seed, patch=cfg["patch"], epochs=horizon) + exposure(
        x, y, seed, epochs=horizon
    )
    fixed = tuple(piece[0].clone() for piece in schedule)
    if query is None:
        with torch.no_grad():
            query = model.features(batch["val_tokens"].to(device))
    graph = torch.cuda.CUDAGraph() if cuda and a.mode not in BLOCKS and not a.no_graph else None

    def step():
        opt.zero_grad(set_to_none=True)
        loss, terms = model.objective(fixed)
        loss.sum().backward()
        opt.step()
        return terms.detach()

    take_all = a.experiment == "main" and not a.search
    tracks = list(range(len(arms))) if take_all else [len(arms) - 1]
    best = [Fraction(-1)] * len(tracks)
    epochs = [0] * len(tracks)
    best_params = [None] * len(tracks)
    best_bn = {}
    history, losses = [], []
    print(start, a.dataset, seed, cfg["name"], n, "batch", len(y), "validation", len(truth), flush=True)
    for epoch in range(1, a.num_epoch + 1):
        model.train()
        cosine = math.cos((epoch - 1) * math.pi / horizon)
        lr.fill_(cfg["lr"] * (0.12 + 0.88 * 0.5 * (1 + cosine)))
        for dest, series in zip(fixed, schedule):
            dest.copy_(series[epoch - 1])
        if epoch <= 3 or graph is None:
            terms = step()
        else:
            if epoch == 4:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    terms = step()
            graph.replay()
        losses.append(terms.clone())
        if epoch % a.val_interval != 0 and epoch != a.num_epoch:
            continue
        with torch.no_grad():
            model.eval()
            scores = model.infer(query)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(f"Non-finite output at epoch {epoch}")
            p = scores.argmax(-1).byte().cpu().numpy()
            ranks = [rank_aa(p[i], truth, text.size(1)) for i in tracks]
            history.append([epoch, *[float(q) * 100 for q in ranks]])
            for j, (i, score) in enumerate(zip(tracks, ranks)):
                if score > best[j]:
                    best[j], epochs[j] = score, epoch
                    best_params[j] = {
                        name: (w[i : i + 1] if len(arms) > 1 else w).detach().clone()
                        for name, w in model.named_parameters()
                    }
                    if a.mode in BLOCKS:
                        best_bn = {
                            k: v.detach().clone()
                            for k, v in model.named_buffers()
                            if k.startswith("trunk.")
                        }
    if not torch.isfinite(torch.stack(losses)).all():
        raise FloatingPointError("Non-finite training loss")
    if not all(int(s["step"]) == a.num_epoch for s in opt.state.values()):
        raise RuntimeError("Unexpected AdamW step count")
    state = {name: t for name, t in model.state_dict().items() if name not in ("support", "local")}
    for key in best_params[0]:
        state[key] = (
            torch.cat([d[key] for d in best_params], 0) if len(tracks) > 1 else best_params[0][key]
        )
    state.update(best_bn)
    packet = dict(
        version=1,
        experiment=a.experiment,
        scene=a.dataset,
        seed=seed,
        protocol=a.protocol,
        config=cfg,
        epochs=epochs,
        arms=[arms[i] for i in tracks],
        lanes=len(arms),
        val_shots=a.target_per_class if a.protocol == "target" else 0,
        state={k: v.detach().contiguous().cpu().clone() for k, v in state.items()},
        bands=a.bands,
        num_epoch=a.num_epoch,
        val_interval=a.val_interval,
        weight_decay=a.weight_decay,
        parameters=n,
        batch_size=len(y),
        start_utc=start,
        end_utc=utc(),
        fit_s=(clock(device) - start_ns) * 1e-9,
        validation=history,
    )
    print(
        packet["end_utc"],
        "epoch",
        epochs,
        "best AA",
        [round(float(q) * 100, 5) for q in best],
        "elapsed",
        round(packet["fit_s"], 3),
        "s",
        flush=True,
    )
    return packet, best[-1]


def run(a, seed, device):
    dest = a.checkpoints / a.experiment / a.dataset / f"{seed}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not a.overwrite:
        raise FileExistsError(f"{dest} exists. Use a new --checkpoints root or --overwrite.")
    if a.timing:
        from timing import online_train

        return online_train(a, seed, device, dest)
    best = Fraction(-1)
    candidates = []
    for cfg in configurations(a):
        packet, aa = fit(a, seed, cfg, device)
        candidates.append(dict(name=cfg["name"], fraction=str(aa), epoch=packet["epochs"][-1]))
        if aa > best:
            best, selected = aa, packet
    if a.search:
        selected["candidates"] = candidates
    tmp = dest.with_suffix(".tmp")
    torch.save(selected, tmp)
    tmp.replace(dest)
    print(utc(), "saved", dest, "selected", selected["config"]["name"], flush=True)
    return selected


def main():
    a = parser().parse_args()
    validate(a)
    device = torch.device("cuda:0" if a.device == "cuda" else a.device)
    if a.deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if a.timing and device.type != "cuda":
        raise RuntimeError("The online timing experiment requires CUDA.")
    scope = (
        torch.cuda.stream(torch.cuda.Stream(device=device))
        if device.type == "cuda" and not a.timing
        else nullcontext()
    )
    with scope:
        for seed in a.seed:
            run(a, seed, device)


if __name__ == "__main__":
    main()
