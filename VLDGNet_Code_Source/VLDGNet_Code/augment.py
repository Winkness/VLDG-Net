import math
from statistics import NormalDist

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from dataset import extra, morphology


def _mask(support, seed, epochs=200):
    bands = support.size(-1)
    width = bands // 4
    span = (support[:, 8] - support[:, 6]).double().clamp_min(torch.finfo(torch.float64).eps)
    x = F.normalize((support[:, 1] - support[:, 7]).double() / span, dim=-1)
    change = x.diff(dim=-1).abs().mean(0)
    weights = F.pad(change, (0, 1)) + F.pad(change, (1, 0))
    probs = weights.unfold(0, width, 1).sum(-1)
    if not (torch.isfinite(probs).all() and (probs > 0).any()):
        raise ValueError("无法从训练光谱一阶变化量构建遮挡分布")
    cdf = probs.cumsum(0) / probs.sum()
    gen = torch.Generator(device=x.device).manual_seed(seed + 1001)
    u = torch.rand((epochs, len(x)), device=x.device, generator=gen, dtype=torch.float64)
    start = torch.searchsorted(cdf, u).clamp_max(bands - width)
    offset = torch.arange(bands, device=x.device) - start[:, :, None]
    return (offset >= 0) & (offset < width)


def _donors(y, xy, bands, seed, patch=19, epochs=200):
    gen = torch.Generator(device=y.device).manual_seed(seed + 1001)
    n = len(y)
    shots = n // int(y.max().item() + 1)
    groups = y.argsort(stable=True).reshape(-1, shots)
    k = len(groups)
    torch.randint(0, bands - bands // 4 + 1, (epochs, n, 1), generator=gen, device=y.device)
    shift = torch.randint(1, k, (epochs, 1), generator=gen, device=y.device)
    ranks = torch.rand((epochs, k, shots), generator=gen, device=y.device).argsort(-1)
    ranks = ranks.flatten(1)[:, groups.flatten().argsort()]
    proposed = groups[(y[None] + shift) % k, ranks].cpu().numpy()
    points, labels = xy.cpu().numpy(), y.cpu().numpy()
    gap = np.abs(points[:, None] - points[None]).max(-1)
    allowed = (gap >= patch) & (labels[:, None] != labels[None])
    rng = np.random.default_rng(seed + 133000)
    rows = np.arange(n)
    for assignment in proposed:
        if allowed[rows, assignment].all():
            continue
        cost = rng.uniform(size=(n, n))
        mismatch = (labels[None] != labels[assignment, None]).astype(float)
        mismatch += (n + 1) * (rows[None] != assignment[:, None])
        cost += mismatch * (n + 1)
        cost[~allowed] = np.inf
        assignment[:] = linear_sum_assignment(cost)[1]
    assert allowed[rows[None], proposed].all()
    assert (np.sort(proposed, axis=1) == rows[None]).all()
    return torch.as_tensor(proposed, device=y.device)


def _log_input(spectrum):
    if (spectrum > 0).all():
        return spectrum
    positive = spectrum.masked_fill(spectrum <= 0, float("inf"))
    floor = positive.amin(0)
    fallback = positive.amin()
    assert torch.isfinite(fallback)
    return torch.where(spectrum > 0, spectrum, torch.where(torch.isfinite(floor), floor, fallback))


def _illumination(support, y, seed, epochs=200):
    spectrum = support[:, 1]
    if not (spectrum > 0).all():
        spectrum = _log_input(spectrum)
    h = F.one_hot(y).float()
    log = spectrum.log()
    residual = log - h @ ((h.T @ log) / h.sum(0)[:, None])
    axis = torch.linspace(-1, 1, log.size(1), device=y.device)
    q = torch.linalg.qr(torch.stack([axis.pow(0), axis.pow(1)], 1), mode="reduced")[0]
    response = (residual @ q) @ q.T
    gen = torch.Generator(device=y.device).manual_seed(seed + 53000)
    rank = torch.randint(0, len(y), (epochs, len(y)), device=y.device, generator=gen)
    shift = torch.randint(1, h.size(1), rank.shape, device=y.device, generator=gen)
    shots = len(y) // h.size(1)
    src = y.argsort(stable=True).view(-1, shots)[(shift + y[None]) % h.size(1), rank % shots]
    amount = torch.rand((epochs, len(y), 1), device=y.device, generator=gen)
    coeff = (response[src] * amount).exp()
    h = h.double()
    gen = torch.Generator(device=y.device).manual_seed(seed + 70001)
    weights = torch.empty(epochs, h.size(1), device=y.device, dtype=h.dtype).exponential_(generator=gen)
    weights = F.normalize(weights, p=1, dim=-1) @ (h.T / h.sum(0)[:, None])
    ring = support[:, 4].double()
    mean = ring.mean(0, True)
    delta = weights @ (ring - mean)
    offset = (mean - (mean + delta)).float()[:, None].expand_as(coeff)
    gain = (spectrum[None] * coeff) / spectrum[None]
    return coeff, gain, offset, amount


@torch.no_grad()
def exposure(support, labels, seed, epochs=200):
    _, gain, offset, _ = _illumination(support, labels, seed, epochs)
    return gain, offset


def _scatter(support, y, amount):
    shots = len(y) // int(y.max().item() + 1)
    if shots == 1:
        return support[None, :, 32:113].expand(len(amount), -1, -1, -1)
    pixels = support[:, 32:113].double()
    scale = pixels.amax((0, 1)).clamp_min(torch.finfo(pixels.dtype).eps)
    raw = pixels / scale
    grouped = _log_input(support[:, 1]).double().log()[y.argsort(stable=True).view(-1, shots)]
    i, j = torch.triu_indices(shots, shots, offset=1, device=y.device)
    magnitude = (grouped[:, i] - grouped[:, j]).abs().median(1).values[y]
    s = (2 * amount.double() - 1) * magnitude
    r = raw[None].clamp_min(0)
    moved = r / (r + (1 - r) * s[:, :, None].exp())
    return (scale * torch.where(raw[None] < 0, raw[None], moved)).float()


def _bound_motion(support, y, changed, hide):
    x = support[:, 1].double()
    scale = support[:, 8].abs().double().clamp_min(torch.finfo(support.dtype).eps)
    point = x / scale
    alt = point[None] - point[:, None]
    move = (changed[:, :, 36:45].double().mean(2) - x[None]) / scale
    seen = (~hide).double()
    dot = 2 * torch.einsum("tnd,nkd->tnk", move * seen, alt)
    sq = torch.einsum("tnd,nkd->tnk", seen, alt.square())
    valid = (dot > 0) & (y[:, None] != y[None, :])[None]
    ratio = torch.where(valid, sq / dot.clamp_min(torch.finfo(dot.dtype).tiny), 1.0)
    length = ratio.amin(2).clamp_max(1.0)
    length = torch.where(length < 1, torch.nextafter(length, torch.zeros_like(length)), length)
    assert ((length[:, :, None] * dot <= sq + torch.finfo(sq.dtype).eps * sq) | ~valid).all()
    base = support[None, :, 32:113]
    return base + (changed - base) * length.float()[:, :, None, None]


def _grid(tokens):
    return (
        tokens[:, 32:113]
        .reshape(len(tokens), 3, 3, 3, 3, -1)
        .transpose(2, 3)
        .reshape(len(tokens), 9, 9, -1)
    )


def _sqrt_corr(corr):
    corr.diagonal().fill_(1.0)
    values, axes = torch.linalg.eigh(corr)
    root = (axes * values.clamp_min(0).sqrt()[None]) @ axes.T
    assert torch.allclose(root @ root.T, corr, atol=1.0e-7)
    return root.float()


def _noise(support):
    grid = _grid(support)
    edges = torch.cat([grid.diff(dim=1).flatten(1, 2), grid.diff(dim=2).flatten(1, 2)], 1) / math.sqrt(2)
    mad = (edges - edges.median(1, True).values).abs().median(1).values
    sd = mad / NormalDist().inv_cdf(0.75)
    z = edges.flatten(0, 1).double()
    z = F.normalize(z - z.mean(0, True), dim=0)
    spectral = _sqrt_corr(z.T @ z)
    x = F.normalize(grid.double(), dim=-1).permute(0, 3, 1, 2)
    res = (x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)).permute(0, 2, 3, 1)
    spatial = x.new_zeros(81, 81)
    for k in range(4):
        z = res.rot90(k, (1, 2))
        for view in (z, z.flip(1)):
            h = view.flatten(1, 2).transpose(0, 1).flatten(1)
            h = F.normalize(h - h.mean(1, True))
            spatial += h @ h.T
    positions = torch.arange(81, device=x.device).reshape(3, 3, 3, 3).transpose(1, 2).reshape(-1)
    return sd, spectral, _sqrt_corr(spatial / 8)[positions][:, positions]


@torch.no_grad()
def augment(support, labels, xy, seed, patch=19, epochs=200):
    y = labels
    n, rows, bands = support.shape
    assert rows == 113 and bands >= 4 and support.dtype == torch.float32
    assert y.shape == (n,) and xy.shape == (n, 2) and y.dtype == xy.dtype == torch.long
    assert support.device == y.device == xy.device
    counts = torch.bincount(y)
    assert len(counts) >= 2 and (counts == counts[0]).all() and counts[0] > 0
    assert patch in (6, 13, 19, 25, 31)
    assert (support[:, 6:9] == support[:1, 6:9]).all()
    hide = _mask(support, seed, epochs)
    donors = _donors(y, xy, bands, seed, patch, epochs)
    coeff, gain, offset, amount = _illumination(support, y, seed, epochs)
    changed = None
    if int(counts[0]) <= 5:
        changed = _bound_motion(support, y, _scatter(support, y, amount), hide)
    sd, spectral, spatial = _noise(support)
    gen = torch.Generator(device=support.device).manual_seed(seed + 157000)
    series = support.new_empty(epochs, n, rows, bands)
    for first in range(0, epochs, 10):
        group = slice(first, first + 10)
        batch = series[group]
        batch[:, :, 6:9] = support[None, :, 6:9]
        batch[:, :, 4:6] = support[None, :, 4:6] * coeff[group, :, None]
        batch[:, :, 4] += offset[group]
        batch[:, :, 14:16] = support[None, :, 14:16] * coeff[group, :, None]
        if changed is None:
            moved = _bound_motion(support, y, _scatter(support, y, amount[group]), hide[group])
        else:
            moved = changed[group]
        batch[:, :, 32:113] = moved * gain[group, :, None] + offset[group, :, None]
        v = batch.flatten(0, 1)
        eps = torch.randn((len(batch), n, 81, bands), device=v.device, generator=gen)
        v[:, 32:113] += (spatial @ (eps.flatten(0, 1) @ spectral)) * (sd[None] * gain[group]).flatten(
            0, 1
        )[:, None]
        inside = _grid(v)
        patches = F.pad(inside, (0, 0, 5, 5, 5, 5))
        v[:, 0] = inside[:, 4, 4]
        v[:, 1] = inside[:, 3:6, 3:6].mean((1, 2))
        v[:, 3] = inside.flatten(1, 2).std(1)
        local = extra(patches)
        v[:, 9:14] = local[:, :5]
        v[:, 16:24] = local[:, 7:]
        v[:, 2] = (v[:, 16:24].sum(1) + v[:, 1]) / 9
        v[:, 24:32] = morphology(patches)
    assert torch.isfinite(series).all() and (hide.sum(-1) == bands // 4).all()
    return series, hide, donors
