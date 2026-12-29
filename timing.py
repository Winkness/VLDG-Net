import csv
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import augment
import dataset as ds
from dataset import extra, morphology, pixels, pool_patch
from model import VLDGNet, codebook, inputs, smoothness


def _stamp(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter_ns()


def _utc(ns):
    second, fraction = divmod(ns, 10**9)
    moment = datetime.fromtimestamp(second, timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + f".{fraction:09d}Z"


class _Clock:

    def __init__(self, device):
        self.device, self.events = device, []
        self.last = _stamp(device), time.time_ns()

    def mark(self, phase, epoch):
        end = _stamp(self.device), time.time_ns()
        self.events.append((phase, epoch, *self.last, *end))
        self.last = end
        return end[0]

    def write(self, path):
        with path.open("w", newline="", encoding="utf8") as file:
            log = csv.writer(file)
            log.writerow(
                [
                    "phase",
                    "epoch",
                    "step",
                    "start_ns",
                    "end_ns",
                    "start_utc",
                    "end_utc",
                    "elapsed_ns",
                    "elapsed_s",
                ]
            )
            for phase, epoch, a, utc_a, b, utc_b in self.events:
                log.writerow(
                    [phase, epoch, epoch, a, b, _utc(utc_a), _utc(utc_b), b - a, f"{(b-a)/1e9:.9f}"]
                )


@torch.no_grad()
def measurements(cube, centres):
    z = F.pad(cube.permute(2, 0, 1)[None], (9, 9, 9, 9), mode="reflect")[0].permute(1, 2, 0)
    delta = torch.arange(19, device=cube.device)

    def crop(batch):
        row, col = batch.T
        return z[row[:, None, None] + delta[:, None], col[:, None, None] + delta[None, :]]

    pooled = torch.cat([pool_patch(crop(batch)) for batch in centres.split(512)])
    lattice = cube[::3, ::3].reshape(-1, cube.shape[-1])
    reference = torch.quantile(lattice, cube.new_tensor([0.02, 0.50, 0.98]), dim=0)
    summary = torch.cat([pooled, reference[None].expand(len(pooled), -1, -1)], dim=1)
    tokens = summary.new_empty((len(centres), 113, cube.size(-1)))
    tokens[:, :9].copy_(summary)
    offset = 0
    for batch in centres.split(384):
        patch = crop(batch)
        cues = torch.cat((extra(patch), morphology(patch), pixels(patch)), dim=1)
        tokens[offset : offset + len(batch), 9:].copy_(cues)
        offset += len(batch)
    return tokens


class OnlineABC(VLDGNet):

    def __init__(self, bands, classes, device):
        nn.Module.__init__(self)
        self.arms = ("ABC",)
        self.m = 1
        self.b = b = bands
        self.nbin = 16 * b - 5
        self.register_buffer("flags", torch.ones(3, 1, device=device))
        self.register_buffer("off", 1 - torch.eye(classes, device=device))
        for name in ("support", "local", "prompts", "labels", "h"):
            self.register_buffer(name, None, persistent=name not in ("support", "local"))

        def init(n, m):
            return torch.randn(n, m, device=device) / math.sqrt(n)

        self.mapping = nn.Parameter(init(self.nbin, 64)[None].clone())
        mean, change, detail, du, uniform, dv = init(6 * b - 3, 64).split((b, b - 1) * 3)
        compressed = torch.cat((mean, change, detail, uniform, (du - dv) / math.sqrt(2)))
        self.context = nn.Parameter(compressed[None].clone())
        self.register_buffer("init_core", self.mapping[0].detach().clone())
        self.register_buffer("init_ring", self.context[0].detach().clone())
        self.register_buffer("smooth", smoothness(b, device))
        self.log_temp = nn.Parameter(torch.full((1, 1, 1), math.log(8), device=device))
        self.latent = nn.Parameter(init(64, 64)[None].clone())
        self.adapt_out = nn.Parameter(torch.zeros(1, classes, 64, device=device))


@torch.no_grad()
def refresh(model, text, tokens, labels, xy):
    raw = tokens.transpose(0, 1)
    model.support = torch.cat((raw, raw.new_full((1, *raw.shape[1:]), 3)))
    model.local = tokens[:, :1, :1]
    model.prompts = codebook(text)
    model.labels = labels
    model.h = F.one_hot(labels, text.size(1)).float()
    raw = model.support[:113].transpose(0, 1).contiguous()
    model.visual_prior(raw, 3)
    data = inputs(raw)[0][:, : model.nbin]
    center = model.remove(data, model.axis_core, model.scale_core)
    center = model.remove(center, model.recurring, model.reduce).double()
    model.prompt_prior(text, center)
    model.semantic_calibration(center)
    model.bind(xy)


class OnlineAugment:

    def __init__(self, y, xy, bands, seed):
        n, k, steps = len(y), len(y) // 5, augment.EPOCHS
        dev = y.device

        def rng(offset):
            return torch.Generator(device=dev).manual_seed(seed + offset)

        self.y = y
        self.groups = y.argsort(stable=True).reshape(-1, 5)
        self.u = torch.rand((steps, n), device=dev, generator=rng(1001), dtype=torch.float64)
        gen = rng(1001)
        torch.randint(0, bands - bands // 4 + 1, (steps, n, 1), generator=gen, device=dev)
        self.shift = torch.randint(1, k, (steps, 1), generator=gen, device=dev)
        self.shuffles = torch.rand((steps, k, 5), generator=gen, device=dev)
        pts = xy.cpu().numpy()
        self.labels = y.cpu().numpy()
        self.allowed = (np.abs(pts[:, None] - pts[None]).max(-1) >= 19) & (
            self.labels[:, None] != self.labels[None]
        )
        self.ties = np.random.default_rng(seed + 133000)
        gen = rng(53000)
        self.rank = torch.randint(0, n, (steps, n), device=dev, generator=gen)
        self.tilt = torch.randint(1, k, (steps, n), device=dev, generator=gen)
        self.strength = torch.rand((steps, n, 1), device=dev, generator=gen)
        self.mix = torch.empty(steps, k, device=dev, dtype=torch.float64).exponential_(
            generator=rng(70001)
        )
        self.noise_rng = rng(157000)
        self.next_index = 0

    def mask(self, support, index):
        bands = support.size(-1)
        width = bands // 4
        span = (support[:, 8] - support[:, 6]).double().clamp_min(torch.finfo(torch.float64).eps)
        x = F.normalize((support[:, 1] - support[:, 7]).double() / span, dim=-1)
        change = x.diff(dim=-1).abs().mean(0)
        weights = F.pad(change, (0, 1)) + F.pad(change, (1, 0))
        probs = weights.unfold(0, width, 1).sum(-1)
        cdf = probs.cumsum(0) / probs.sum()
        start = torch.searchsorted(cdf, self.u[index : index + 1]).clamp_max(bands - width)
        offset = torch.arange(bands, device=x.device) - start[:, :, None]
        return (offset >= 0) & (offset < width)

    def donors(self, index):
        groups, y, labels = self.groups, self.y, self.labels
        n, k = len(y), len(groups)
        ranks = self.shuffles[index].argsort(-1).flatten()[groups.flatten().argsort()]
        proposed = groups[(y + self.shift[index]) % k, ranks].cpu().numpy()
        rows = np.arange(n)
        if not self.allowed[rows, proposed].all():
            cost = self.ties.uniform(size=(n, n))
            mismatch = (labels[None] != labels[proposed, None]).astype(float)
            mismatch += (n + 1) * (rows[None] != proposed[:, None])
            cost += mismatch * (n + 1)
            cost[~self.allowed] = np.inf
            proposed[:] = linear_sum_assignment(cost)[1]
        assert self.allowed[rows, proposed].all() and (np.sort(proposed) == rows).all()
        return torch.as_tensor(proposed, device=y.device)

    def illumination(self, support, index):
        y = self.y
        spectrum = support[:, 1]
        h = F.one_hot(y, len(self.groups)).float()
        log = spectrum.log()
        residual = log - h @ ((h.T @ log) / h.sum(0)[:, None])
        axis = torch.linspace(-1, 1, log.size(1), device=y.device)
        q = torch.linalg.qr(torch.stack([axis.pow(0), axis.pow(1)], 1), mode="reduced")[0]
        response = (residual @ q) @ q.T
        src = self.groups[(self.tilt[index] + y) % h.size(1), self.rank[index] % 5]
        amount = self.strength[index : index + 1]
        coeff = (response[src][None] * amount).exp()
        h = h.double()
        weights = F.normalize(self.mix[index : index + 1], p=1, dim=-1) @ (h.T / h.sum(0)[:, None])
        ring = support[:, 4].double()
        mean = ring.mean(0, True)
        delta = weights @ (ring - mean)
        offset = (mean - (mean + delta)).float()[:, None].expand_as(coeff)
        gain = (spectrum[None] * coeff) / spectrum[None]
        return coeff, gain, offset, amount

    @torch.no_grad()
    def __call__(self, support, index):
        assert index == self.next_index
        self.next_index += 1
        n, _, bands = support.shape
        hide = self.mask(support, index)
        donor = self.donors(index)
        coeff, gain, offset, amount = self.illumination(support, index)
        changed = augment._bound_motion(support, self.y, augment._scatter(support, self.y, amount), hide)
        sd, spectral, spatial = augment._noise(support)
        if index % 10 == 0:
            self.white = torch.randn((10, n, 81, bands), device=support.device, generator=self.noise_rng)
        eps = self.white[index % 10]
        v = torch.empty_like(support)
        v[:, 6:9] = support[:, 6:9]
        v[:, 4:6] = support[:, 4:6] * coeff[0, :, None]
        v[:, 4] += offset[0]
        v[:, 14:16] = support[:, 14:16] * coeff[0, :, None]
        v[:, 32:113] = changed[0] * gain[0, :, None] + offset[0, :, None]
        v[:, 32:113] += (spatial @ (eps @ spectral)) * (sd * gain[0])[:, None]
        inside = augment._grid(v)
        patches = F.pad(inside, (0, 0, 5, 5, 5, 5))
        v[:, 0] = inside[:, 4, 4]
        v[:, 1] = inside[:, 3:6, 3:6].mean((1, 2))
        v[:, 3] = inside.flatten(1, 2).std(1)
        local = extra(patches)
        v[:, 9:14] = local[:, :5]
        v[:, 16:24] = local[:, 7:]
        v[:, 2] = (v[:, 16:24].sum(1) + v[:, 1]) / 9
        v[:, 24:32] = morphology(patches)
        return v, hide[0], donor, gain[0], offset[0]


def online_train(a, seed, device, dest):
    from language import load_tower, tokenize, vocabulary

    device, dest = torch.device(device), Path(dest)
    if device.type != "cuda":
        raise ValueError("The online training timer requires CUDA with fused AdamW")
    if (seed, a.num_epoch, a.val_interval, a.lr, a.weight_decay) != (100, 200, 10, 0.001, 1e-6):
        raise ValueError("Timing requires seed 100, 200 epochs, interval 10, lr 0.001, decay 1e-6")
    scene = a.dataset
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    source = ds.read_cube(scene, False, a.data_path)
    target = ds.read_cube(scene, True, a.data_path)
    split = ds.get_split(a.data_path, scene, seed, shots=5, val_shots=20)
    val_y = split["val_y"]
    k, bands = ds.K[ds.scene_index(scene)], source.shape[-1]
    if target.shape[-1] != bands or not np.all(np.bincount(val_y) == 20):
        raise ValueError("Expected matched bands and exactly 20 validation centres per class")
    prompts = ds.prompts(scene)
    tower = load_tower(a.clip_dir, "RN50", device).requires_grad_(False).eval()
    vocabulary(a.clip_dir)
    frozen = sum(p.numel() for p in tower.parameters())
    config = dict(
        name="default",
        patch=19,
        lr=a.lr,
        text="RN50",
        weights=[1.0, 1.0, 1.0],
        width=64,
        scale=8.0,
        shots=5,
        mode="standard",
    )
    packet = dict(
        version=1,
        experiment="timing",
        scene=scene,
        seed=seed,
        protocol="target",
        config=config,
        arms=["ABC"],
        lanes=1,
        val_shots=20,
        bands=bands,
        num_epoch=a.num_epoch,
        val_interval=a.val_interval,
        weight_decay=a.weight_decay,
    )
    best_hits = -1
    checks, saves, predictions, losses = [], [], [], []
    times = np.zeros((a.num_epoch, 7), dtype=np.float64)
    torch.manual_seed(seed)
    init_start = _stamp(device)
    model = OnlineABC(bands, k, device)
    initialized = _stamp(device)
    lr = torch.tensor(a.lr, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=a.weight_decay, capturable=True, fused=True
    )

    clock = _Clock(device)
    start = clock.last[0]
    src = torch.as_tensor(source, device=device)
    dst = torch.as_tensor(target, device=device)
    xy = torch.as_tensor(split["xy"], device=device)
    labels = torch.as_tensor(split["y"], device=device)
    val_xy = torch.as_tensor(split["val_xy"], device=device)
    ids = tokenize(a.clip_dir, prompts, device)
    augmentation = OnlineAugment(labels, xy, bands, seed)
    prepared = end = clock.mark("prep", 0)
    for i in range(a.num_epoch):
        epoch = i + 1
        begin = end
        with torch.no_grad():
            text = tower(ids).reshape(3, k, 1024)
        encoded = _stamp(device)
        tokens = measurements(src, xy)
        measured = _stamp(device)
        refresh(model, text, tokens, labels, xy)
        calibrated = _stamp(device)
        batch = augmentation(tokens, i)
        augmented = _stamp(device)
        cosine = math.cos(i * math.pi / a.num_epoch)
        lr.fill_(a.lr * (0.12 + 0.88 * 0.5 * (1 + cosine)))
        optimizer.zero_grad(set_to_none=True)
        loss, components = model.objective(batch)
        loss.sum().backward()
        optimizer.step()
        losses.append(components.detach())
        fitted = end = clock.mark("fit", epoch)
        times[i, :4] = (
            encoded - begin,
            measured - encoded,
            calibrated - measured,
            augmented - calibrated,
        )
        if epoch % a.val_interval:
            continue
        with torch.no_grad():
            windows = measurements(dst, val_xy)
            extracted = _stamp(device)
            scores = model.infer(model.features(windows))[0]
            pred = scores.argmax(-1).byte().cpu().numpy()
            hits = int((pred == val_y).sum())
            predictions.append(pred)
            checks.append(epoch)
        validated = end = clock.mark("val", epoch)
        times[i, 4:6] = extracted - fitted, validated - extracted
        if hits > best_hits:
            best_hits = hits
            torch.save(dict(packet, epochs=[epoch], state=model.state_dict()), tmp)
            tmp.replace(dest)
            saves.append(epoch)
            end = clock.mark("save", epoch)
            times[i, 6] = end - validated

    prefix = dest.parent / dest.stem
    clock.write(prefix.with_name(prefix.name + "_timestamps.csv"))
    steps = {int(x["step"].item()) for x in optimizer.state.values()}
    if steps != {a.num_epoch} or len(checks) != a.num_epoch // a.val_interval:
        raise RuntimeError("Incomplete timing run")
    losses = torch.stack(losses).cpu().numpy()
    pred = np.stack(predictions)
    hits = (pred == val_y).sum(1)
    if not np.isfinite(losses).all() or saves[-1] != checks[hits.argmax()]:
        raise RuntimeError("Invalid losses or incorrect validation selection")
    names = [
        "text_s",
        "train_windows_s",
        "support_setup_s",
        "augmentation_s",
        "validation_windows_s",
        "validation_predict_s",
        "save_s",
    ]
    times /= 1e9
    np.savez_compressed(
        prefix.with_name(prefix.name + "_validation.npz"),
        epochs=checks,
        pred=pred,
        labels=val_y,
        train=split["xy"],
        xy=split["val_xy"],
        correct=hits,
        aa=100 * hits / len(val_y),
        loss=losses,
        saves=saves,
        timer_names=names,
        timer_seconds=times,
    )
    parts = dict(zip(names, times.sum(0).tolist()))
    val_s = parts["validation_windows_s"] + parts["validation_predict_s"]
    fit_s = (end - prepared) / 1e9 - val_s - parts["save_s"]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stats = dict(
        scene=scene,
        seed=seed,
        epochs=a.num_epoch,
        validation_interval=a.val_interval,
        device=torch.cuda.get_device_name(device),
        pytorch=str(torch.__version__),
        train_s=(end - start) / 1e9,
        train_start_ns=start,
        train_end_ns=end,
        model_init_s=(initialized - init_start) / 1e9,
        optimizer_init_s=(start - initialized) / 1e9,
        prep_s=(prepared - start) / 1e9,
        fit_s=fit_s,
        val_s=val_s,
        **parts,
        train_feature_calls=len(losses),
        val_feature_calls=len(checks),
        text_feature_calls=len(losses),
        checks=len(checks),
        steps=steps.pop(),
        params=trainable + frozen,
        frozen=frozen,
        trainable=trainable,
        n_train=len(labels),
        n_val=len(val_y),
        best_epoch=saves[-1],
        best_aa=100 * best_hits / len(val_y),
        saves=saves,
    )
    prefix.with_name(prefix.name + "_timing.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        f"{scene} train={stats['train_s']:.6f} s, best epoch={saves[-1]}, "
        f"parameters={stats['params']}, trainable={trainable}",
        flush=True,
    )
    return stats


_LAYOUT = set(
    """
    _to_copy _unsafe_view alias arange cat clone constant_pad_nd copy_ detach diagonal expand
    eye gather index lift_fresh masked_fill new_empty ones_like permute reflection_pad2d select
    slice split squeeze squeeze_ stack t transpose transpose_ unbind unsqueeze unsqueeze_ view
    where as_strided reshape split_with_sizes reshape_alias _reshape_alias contiguous empty_like
    empty zeros_like fill_ amax amin any argmax bitwise_and clamp_min eq gt isnan lt le ge ne
    max_pool2d_with_indices maximum median minimum sort equal logical_and_ new_ones all
""".split()
)
_ARITHMETIC = set("abs neg sqrt exp log ceil_ pow add sub mul div rsub".split())


def _cost(op, args, result):
    if op in _LAYOUT:
        return 0
    out = result if torch.is_tensor(result) else result[0]
    n = out.numel()
    if op in _ARITHMETIC or op == "sum":
        if not out.is_floating_point():
            return 0
        return (args[0].numel() - n) if op == "sum" else n
    if op in ("mm", "bmm"):
        return 2 * n * args[0].size(-1)
    if op == "_softmax":
        return 4 * n - n // out.size(args[1])
    if op == "native_layer_norm":
        affine = int(args[2] is not None) + int(args[3] is not None)
        return (5 + affine) * n + 2 * (n // math.prod(args[1]))
    if op == "gelu":
        return 5 * n
    if op == "mean":
        return args[0].numel()
    if op == "std":
        return 4 * args[0].numel() + n
    if op == "linalg_vector_norm" and args[1] == 2:
        return 2 * args[0].numel()
    if op == "_linalg_solve_ex" and args[1].size(-1) == 1:
        order = args[0].size(-1)
        lu = sum(2 * i * i + i for i in range(1, order))
        substitution = 2 * order * (order - 1) + order
        return math.prod(args[0].shape[:-2]) * (lu + substitution)
    if op == "lerp_":
        return 3 * n
    raise ValueError(f"Unclassified operation {op}. Check the installed PyTorch version.")


class _Arithmetic(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = str(func).split(".")[1]
        self.operations[op] += _cost(op, args, out)
        return out


def _predict(model, target, xy, device):
    tokens = measurements(torch.as_tensor(target, device=device), torch.as_tensor(xy, device=device))
    middle = _stamp(device)
    query = tokens.transpose(0, 1).contiguous().transpose(0, 1)
    scores = model.infer(model.features(query))[0]
    pred = scores.argmax(-1).byte().cpu().numpy()
    return scores, pred, middle


@torch.no_grad()
def online_test(net, data_path, scene, device, flops=False):
    if net.arms != ("ABC",) or net.mode != "standard" or net.patch != 19 or net.shots != 5:
        raise ValueError("Timing requires the single ABC model with 19x19 windows and five shots")
    net.eval()
    target = ds.read_cube(scene, True, data_path)
    xy = np.ascontiguousarray(np.argwhere(ds.read_labels(scene, True, data_path) > 0))
    if target.shape[-1] != net.b:
        raise ValueError("Image and checkpoint band counts differ")
    start = _stamp(device)
    scores, pred, middle = _predict(net, target, xy, device)
    end = _stamp(device)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite classifier output")
    stats = dict(
        test_s=(end - start) / 1e9,
        test_start_ns=start,
        test_end_ns=end,
        test_feature_calls=1,
        target_windows_s=(middle - start) / 1e9,
        forward_s=(end - middle) / 1e9,
    )
    if flops:
        meter = _Arithmetic()
        with meter:
            _, replay, _ = _predict(net, target, xy, device)
        np.testing.assert_array_equal(replay, pred)
        total = sum(meter.operations.values())
        stats.update(flops=total, flops_G=total / 1e9)
    print(
        f"{scene} test={stats['test_s']:.6f} s" + (f", FLOPs={stats['flops_G']:.9f} G" if flops else ""),
        flush=True,
    )
    return xy, pred, stats
