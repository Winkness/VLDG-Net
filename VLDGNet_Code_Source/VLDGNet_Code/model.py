import os
import math
import torch
from torch import nn
import torch.nn.functional as F


ARMS = ("Base", "A", "B", "C", "AB", "AC", "BC", "ABC")
MODEL_ARMS = {
    "baseline": ("Base",),
    "v1": ("A",),
    "v2": ("AB",),
    "v3": ("ABC",),
    "all": ARMS,
    **{arm: (arm,) for arm in ARMS},
}
BLOCKS = ("cnn", "mamba", "mobile")
MODES = ("standard", "inner", "ring", *BLOCKS)


def unit(x):
    return F.normalize(x, dim=-1)


def _grid(pixels):
    return pixels.reshape(len(pixels), 3, 3, 3, 3, -1).transpose(2, 3).reshape(len(pixels), 9, 9, -1)


def _pool_tiles(pixels):
    samples = pixels.reshape(len(pixels), 9, 9, -1)
    directions = unit(samples)
    grid = _grid(directions)
    dx = grid.diff(dim=2).square().sum(-1)
    dy = grid.diff(dim=1).square().sum(-1)
    spread = torch.cat((dx.flatten(1), dy.flatten(1)), dim=1).median(-1).values[:, None, None]
    spread = spread.clamp_min(torch.finfo(grid.dtype).eps)
    dist = (grid - grid[:, 4:5, 4:5]).square().sum(-1)
    confidence = (spread / (dist + spread)).reshape(len(grid), 3, 3, 3, 3)
    confidence = confidence.transpose(2, 3).reshape(len(grid), 9, 9, 1)
    weights = confidence / confidence.sum(2, True)
    return unit((weights * directions).sum(2)) * samples.mean(2).norm(dim=-1, keepdim=True)


def _representative(tiles):
    neighbours = torch.cat((tiles[:, :4], tiles[:, 5:]), dim=1)
    diff = neighbours - tiles[:, 4:5]
    gram = diff @ diff.transpose(1, 2)
    ridge = gram.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None]
    system = gram / ridge.masked_fill(ridge == 0, 1) + torch.eye(
        8, device=tiles.device, dtype=tiles.dtype
    )
    weights = torch.linalg.solve_ex(system, torch.ones_like(system[:, :, :1]), check_errors=False)[0]
    weights = weights / weights.sum(1, True)
    return (weights.transpose(1, 2) @ neighbours)[:, 0]


def _boundary(tiles, keep):
    valid = keep[:, None] & (tiles > 0)
    log = torch.where(valid, tiles, torch.ones_like(tiles)).log()
    centered = (log - log.sum(-1, True) / valid.sum(-1, True).clamp_min(1)) * valid
    grid = (centered - centered.mean(1, True)).view(len(tiles), 3, 3, -1)
    dx = (grid[:, :, 1:] - grid[:, :, :-1]).flatten(1, 2)
    dy = (grid[:, 1:] - grid[:, :-1]).flatten(1, 2)
    return torch.cat((dx, dy), dim=1).abs().mean(1)


def _scatter(spectra, keep, width):
    pad = (0, (-spectra.size(-1)) % width)
    valid = keep[:, None] & (spectra > 0)
    x = torch.where(valid, spectra, torch.ones_like(spectra))
    valid = F.pad(valid, pad).unflatten(-1, (-1, width))
    x = F.pad(x, pad).unflatten(-1, (-1, width))
    count = valid.sum(-1, True).clamp_min(1)
    x = x - x.gather(-1, valid.long().argmax(-1, True))
    z = (x - (x * valid).sum(-1, True) / count) * valid
    rms = (z.square().sum(-1, True) / count).sqrt()
    z = z / torch.where(rms > 0, rms, torch.ones_like(rms))
    return z.flatten(-2)[..., : spectra.size(-1)]


def _detrend(grid, axis):
    gradients = grid[:, 3:8, 2:7] - grid[:, 1:6, 2:7]
    residual = gradients - gradients.mean((1, 2), keepdim=True)
    for ramp in (axis[:, None], axis[None, :]):
        row = ramp[None, :, :, None]
        moment = (residual * row).mean((1, 2), keepdim=True)
        residual = residual - row * moment / row.square().mean()
    return residual


def _orientation(reflectance):
    grid = _grid(unit(reflectance)).double()
    axis = torch.arange(-2, 3, dtype=reflectance.dtype, device=reflectance.device)
    x = _detrend(grid, axis)
    y = _detrend(grid.transpose(1, 2), axis).transpose(1, 2)
    xx, yy, xy = x.square(), y.square(), x * y
    other_x, other_y, other_xy = (q.sum(-1, True) - q for q in (xx, yy, xy))
    denom = other_x + other_y
    energy = xx + yy
    eps = torch.finfo(xx.dtype).eps
    evidence = (xx * other_x + 2 * xy * other_xy + yy * other_y) / denom.clamp_min(eps)
    aligned = torch.where(denom > eps, evidence, energy / 2)
    aligned = torch.minimum(energy, aligned.clamp_min(0))
    return aligned.mean((1, 2)).clamp_min(0).sqrt().to(reflectance.dtype)


def conceal(aug, hide):
    count = (~hide).sum(1)[:, None, None]
    visible = aug.masked_fill(hide[:, None], 0)
    replacement = visible.sum(-1, True) / count
    return torch.where(hide[:, None], replacement, aug)


def inputs(raw, hide=None):
    bands = raw.size(-1)
    if hide is None:
        x = raw
        keep = torch.ones_like(raw[:, 0], dtype=torch.bool)
    else:
        x = raw.masked_fill(hide[:, None], 0)
        keep = ~hide

    def delta(signal):
        diff = signal.diff(dim=-1)
        if hide is not None:
            diff = diff.masked_fill((hide[:, 1:] | hide[:, :-1])[:, None], 0)
        return diff

    low, median, high = x[:, 6:7], x[:, 7:8], x[:, 8:9]
    scale = (high - low).clamp_min(torch.finfo(x.dtype).eps)
    reference = high.abs().clamp_min(torch.finfo(x.dtype).eps)

    def relative(signal):
        z = signal - median
        width = torch.where(z < 0, median - low, high - median)
        safe = torch.where(width > torch.finfo(signal.dtype).eps, width, scale)
        return z / safe

    pixels = x[:, 32:113]
    tiles = _pool_tiles(pixels)
    means = torch.stack((x[:, 0], tiles[:, 4], _representative(tiles)), dim=1)
    white = means / reference
    keep_band = keep[:, None]

    def raw_shape(signal):
        avg = (signal * keep_band).sum(-1, True) / keep_band.sum(-1, True).clamp_min(1)
        return (signal - avg) * keep_band

    width = math.isqrt(bands) // 2 * 2 + 1
    local_shape = _scatter(white[:, 1:2], keep, width)
    pixel_profile = _scatter(white[:, :1], keep, bands)
    pooled_profile = raw_shape(means[:, 2:3])
    shape = torch.cat((pixel_profile, local_shape, pooled_profile), dim=1)

    slopes = delta(tiles / reference)
    rms = slopes.square().mean(1, True).sqrt()
    coherence = slopes.mean(1, True).abs() / rms.clamp_min(torch.finfo(slopes.dtype).tiny)
    boundary = (_boundary(tiles, keep)[:, None] * scale) / scale
    q = x[:, 3:4].abs()
    background = x[:, 2:3].abs()
    pair = keep[:, 1:] & keep[:, :-1]

    def paired(a):
        return (a[..., 1:] + a[..., :-1]) * pair[:, None]

    q, background = paired(q), paired(background)
    total = (q + background).clamp_min(torch.finfo(x.dtype).tiny)
    details = (q / total).sqrt()
    smooth = (background / total).sqrt()
    amount = (q.sum(-1, True) / total.sum(-1, True)).sqrt()
    edge = torch.cat((details, amount), -1)
    texture = torch.cat((edge, smooth), -1)

    reflectance = pixels / reference
    if len(raw) > 4096:
        aligned = torch.cat([_orientation(part) for part in reflectance.split(4096)])
    else:
        aligned = _orientation(reflectance)
    reflect = relative(means)
    denom = 1 + reflect.square()
    core = (
        (reflect.square() - 1) / denom,
        2 * reflect / denom,
        shape,
        delta(white) * coherence,
        aligned[:, None],
        delta(boundary),
    )
    radiometry = torch.cat((core[0], core[1]), dim=1) * keep[:, None]
    light = math.sqrt(radiometry.size(1)) * unit(radiometry.flatten(1))
    core = unit(
        torch.cat(
            [
                light,
                *[unit(col).flatten(1) for col in core[2:]],
                math.sqrt(2) * unit(texture).flatten(1),
            ],
            dim=1,
        )
    )
    inner = core

    offset = relative(x[:, 4:5])
    context = offset / (1 + offset.square()).sqrt()
    rms = x[:, 5:6].abs()
    base = x[:, 4:5].abs()
    den = (base + rms).clamp_min(torch.finfo(x.dtype).tiny)
    detail = (rms / den).sqrt()
    uniform = (base / den).sqrt()
    power = torch.cat((detail, uniform), 1)
    joint = math.sqrt(power.size(1)) * unit(power.flatten(1))
    g = (unit(delta(detail)) - unit(delta(uniform))) / math.sqrt(2)
    ring = unit(
        torch.cat((unit(context).flatten(1), unit(delta(context)).flatten(1), joint, g.flatten(1)), 1)
    )
    return inner, ring


def codebook(text, width=64):
    z = unit(text.double()).mean(0)
    z = unit(z - z.mean(0))
    q = torch.linalg.qr(z.T, mode="reduced")[0]
    small = F.pad(z @ q, (0, width - z.size(0)))
    assert torch.allclose(small @ small.T, z @ z.T, atol=1.0e-8)
    return small.float()


def features(raw):
    pieces = [inputs(x) for x in raw.split(512)]
    return tuple(torch.cat(it) for it in zip(*pieces))


def denoise(positive, negative, reference):
    signal = (positive.double() - negative.double()) / 2
    val, q = torch.linalg.eigh(signal @ signal.T)
    val = val.clamp_min(0)
    eps = torch.finfo(val.dtype).eps
    axes = (q.T @ signal) / val.clamp_min(eps).sqrt()[:, None]
    spread = (reference.double() - reference.double().mean(0, True)).square().sum() / (len(signal) - 1)
    return axes.float(), (val / (val + spread.clamp_min(eps))).float()


def protect_classes(x, h):
    h = h.double()
    shots = len(h) // h.size(1)
    if shots == 1:
        return torch.zeros_like(x, dtype=torch.float32), x.new_zeros(len(x), dtype=torch.float32)
    avg = h.T @ x / h.sum(0)[:, None]
    e = x - h @ avg
    e = e - (e @ torch.linalg.pinv(avg)) @ avg
    r = e[h.argmax(1).argsort(stable=True)].view(len(avg), shots, -1)
    cov = r @ r.transpose(-1, -2)
    variance = cov.diagonal(dim1=-2, dim2=-1).sum(-1) / (shots - 1)
    val, vec = torch.linalg.eigh(cov)
    scale = (val.clamp_min(0) + variance[:, None]).clamp_min(torch.finfo(r.dtype).eps).rsqrt()
    f = ((vec.transpose(1, 2) @ r) * scale[:, :, None]).flatten(0, 1)
    vals, q = torch.linalg.eigh(f @ f.T)
    axes = (q.T @ f) / vals.clamp_min(torch.finfo(r.dtype).eps).sqrt()[:, None]
    return axes.float(), (1 - vals.clamp_min(1).rsqrt()).float()


def smoothness(n, device):
    I = torch.eye(n, device=device, dtype=torch.double)
    D = I.diff(dim=0)
    vals, axes = torch.linalg.eigh(I + D.T @ D)
    return ((axes * vals.rsqrt()[None]) @ axes.T).float()


def filtered(x, initial, S, parts):
    start = 0
    values = []
    for deriv, count in parts:
        n = S.size(0) - deriv
        stop = start + n * count
        y = x[:, start:stop]
        if not deriv:
            z = initial[start:stop]
            y = z + (S @ (y - z).reshape(-1, n, x.size(-1))).reshape_as(y)
        start = stop
        values.append(y)
    assert start == x.size(1)
    return torch.cat(values, 1)


class VLDGNet(nn.Module):

    width, shots, patch = 64, 5, 19
    mode = "standard"
    loss_weights = (1.0, 1.0, 1.0)

    def __init__(
        self,
        text,
        labels,
        tokens,
        xy,
        *,
        arms=("ABC",),
        patch=19,
        loss_weights=(1.0, 1.0, 1.0),
        init_scale=8.0,
        width=64,
        mode="standard",
        seed=100,
    ):
        super().__init__()
        if isinstance(arms, str):
            arms = MODEL_ARMS.get(arms, (arms,))
        if not arms or not set(arms) <= set(ARMS) or len(set(arms)) != len(arms):
            raise ValueError("Invalid ablation combination")
        if mode not in MODES or (mode in BLOCKS and tuple(arms) != ("ABC",)):
            raise ValueError("Use a supported mode and a single ABC arm for alternative trunks")
        self.mode = mode
        if text.ndim != 3 or text.size(1) < 2 or text.size(-1) < text.size(1):
            raise ValueError("Expected a text bank [descriptions, classes, embedding dimension]")
        if tokens.ndim != 3 or tokens.shape[1] != 113:
            raise ValueError("Expected tokens [samples, 113, bands]")
        if xy.shape != (len(tokens), 2) or labels.shape != (len(tokens),):
            raise ValueError("Support coordinates or labels do not match tokens")
        self.shots = len(labels) // text.size(1)
        if self.shots < 1 or len(labels) != self.shots * text.size(1):
            raise ValueError("Expected the same positive number of centres per class")
        if not (torch.bincount(labels, minlength=text.size(1)) == self.shots).all():
            raise ValueError("Unbalanced support labels")
        if patch not in (6, 13, 19, 25, 31):
            raise ValueError("Unsupported patch size")
        self.patch = int(patch)
        if width not in (16, 32, 64, 128, 256) or width < text.size(1):
            raise ValueError("Invalid projection width")
        if not math.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("Inverse temperature must be positive")
        if len(loss_weights) != 3 or not all(math.isfinite(t) and t >= 0 for t in loss_weights):
            raise ValueError("Expected three finite nonnegative loss coefficients for A, B, C")
        self.width = int(width)
        self.loss_weights = tuple(float(t) for t in loss_weights)
        raw = tokens.transpose(0, 1)
        anchor = torch.cat((raw, raw.new_full((1, *raw.shape[1:]), 3)))
        volume = tokens[:, :1, :1]
        self.arms = tuple(arms)
        self.m = len(arms)
        dev = anchor.device
        self.b = b = anchor.size(-1)
        self.register_buffer("prompts", codebook(text, self.width))
        self.register_buffer("labels", labels)
        self.register_buffer(
            "flags",
            text.new_tensor(
                [[int(arm != "Base" and letter in arm) for arm in arms] for letter in "ABC"]
            ),
        )
        self.register_buffer("support", anchor, persistent=False)
        self.register_buffer("local", volume, persistent=False)
        self.register_buffer("h", F.one_hot(labels, text.size(1)).float())
        k = self.h.size(1)
        self.register_buffer("off", 1 - torch.eye(k, device=dev))
        raw = anchor[:113].transpose(0, 1).contiguous()
        self.nbin = 16 * b - 5

        def param(x):
            return nn.Parameter(x[None].repeat(self.m, *[1] * x.ndim))

        def init(n, m):
            return torch.randn(n, m, device=dev) / math.sqrt(n)

        self.mapping = param(init(self.nbin, self.width))
        mean, change, detail, du, uniform, dv = init(6 * b - 3, self.width).split((b, b - 1) * 3)
        compressed = torch.cat((mean, change, detail, uniform, (du - dv) / math.sqrt(2)))
        assert compressed.size(0) == 5 * b - 2
        self.context = param(compressed)
        self.register_buffer("init_core", self.mapping[0].detach().clone())
        self.register_buffer("init_ring", self.context[0].detach().clone())
        self.register_buffer("smooth", smoothness(b, dev))
        self.log_temp = param(text.new_full((1, 1), math.log(init_scale)))
        self.latent = param(init(self.width, self.width))
        if self.flags[0].any():
            self.adapt_out = param(text.new_zeros(k, self.width))

        self.visual_prior(raw, int(anchor[-1, 0, 0].item()))
        data = inputs(raw)[0][:, : self.nbin]
        center = self.remove(data, self.axis_core, self.scale_core)
        center = self.remove(center, self.recurring, self.reduce).double()
        self.prompt_prior(text, center)
        self.semantic_calibration(center)
        self._attach_trunk(seed)
        self.bind(xy)

    def _attach_trunk(self, seed):
        if self.mode in BLOCKS:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(seed) + 7100)
                module = Trunk(self.mode, self.b, self.width)
            self.trunk = module.to(self.mapping).train(self.training)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        if hasattr(self, "clean"):
            self.clean = tuple(fn(t) for t in self.clean)
            self.xy, self.groups, self.pool = map(fn, (self.xy, self.groups, self.pool))
        return self

    def load_state_dict(self, state_dict, strict=True, assign=False):
        weights = compact_state_dict(state_dict)
        return super().load_state_dict(weights, strict=strict, assign=assign)

    @torch.no_grad()
    def bind_support(self, tokens, xy):
        if tokens.shape != (len(self.labels), 113, self.b) or xy.shape != (len(tokens), 2):
            raise ValueError("Source centres must match the checkpoint")
        tokens = tokens.to(self.mapping)
        raw = tokens.transpose(0, 1)
        self.support = torch.cat((raw, raw.new_full((1, *raw.shape[1:]), 3)))
        self.local = tokens[:, :1, :1]
        self.bind(xy.to(self.mapping.device))
        return self

    @torch.no_grad()
    def visual_prior(self, raw, degree):
        h = self.h.double()
        x = raw[:, 1].double().abs().clamp_min(torch.finfo(h.dtype).eps).log()
        delta = x - h @ ((h.T @ x) / h.sum(0)[:, None])
        if degree:
            v = torch.linspace(-1, 1, self.b, device=x.device, dtype=x.dtype)
            design = torch.stack([v.pow(i) for i in range(degree)], 1)
            q = torch.linalg.qr(design, mode="reduced")[0]
            delta = (delta @ q) @ q.T

        def moved(t):
            amp = t.exp().float()[:, None]
            z = raw.clone()
            z[:, :6] *= amp
            z[:, 9:] *= amp
            return inputs(z)

        def reduced(pair):
            return (pair[0][:, : self.nbin], pair[1])

        base = reduced(inputs(raw))
        for key, pos, neg, orig in zip(
            ("core", "ring"), reduced(moved(delta)), reduced(moved(-delta)), base
        ):
            axes, weight = denoise(pos, neg, orig)
            self.register_buffer("axis_" + key, axes)
            self.register_buffer("scale_" + key, weight)
        core = self.remove(base[0].double(), self.axis_core.double(), self.scale_core.double())
        axes, weight = protect_classes(core, h)
        self.register_buffer("recurring", axes)
        self.register_buffer("reduce", weight)

    @staticmethod
    def remove(x, basis, weights):
        return unit(x - ((x @ basis.T) * weights) @ basis)

    @torch.no_grad()
    def prompt_prior(self, text, center):
        h = self.h.double()
        x = unit(center - center.mean(0, True))
        means = (h.T @ x) / h.sum(0)[:, None]
        axes = unit(means - means.mean(0, True))
        graph = axes @ axes.T
        self.register_buffer("graph", graph.float())
        names = unit(text.double())
        names = unit(names - names.mean(1, True))
        shape = names @ names.transpose(1, 2)
        weights = (unit(shape * self.off) * unit(graph * self.off)[None]).sum(-1).softmax(0)
        joint = unit((weights[:, :, None] * names).sum(0))
        mapped = codebook(joint[None], self.width).double()
        semantic = self.prompts.double()
        U, _, V = torch.linalg.svd(mapped.T @ semantic, full_matrices=False)
        self.register_buffer("delta", (unit(mapped @ (U @ V)) - semantic).float())

    def discrepancy(self, cosine):
        return (1 - cosine).clamp_min(0)

    @torch.no_grad()
    def semantic_calibration(self, center):
        h = self.h.double()
        y = unit(self.prompts.double() + self.delta.double())
        count = h.sum(0)[:, None]
        means = (h.T @ center) / count
        n = len(h) // len(y)
        order = h.argmax(1).argsort(stable=True)
        grouped = center[order].reshape(len(y), n, -1)
        if n == 1:
            scatter = torch.zeros_like(means)
        else:
            left, right = torch.triu_indices(n, n, 1, device=h.device)
            diff = (grouped[:, left] - grouped[:, right]).abs()
            scatter = (torch.pi / 4) * diff.mean(1).square()
        eps = torch.finfo(h.dtype).eps
        i, j = torch.triu_indices(len(y), len(y), 1, device=y.device)
        d = (y[:, None] - y[None]).square().sum(-1)
        affinity = self.off.double() / d.clamp_min(eps)
        local = affinity / affinity.sum(-1, True).clamp_min(eps)
        weights = local[i, j] + local[j, i]
        weights = weights / weights.sum()

        def nearby(stat):
            b = self.b
            width = (b,) * 9 + (b - 1,) * 3 + (b, b - 1, b - 1, 1, b - 1)
            assert stat.size(-1) == sum(width)
            groups = stat.split(width, dim=-1)

            def solve(row):
                matrix = operators[row.size(-1)]
                return row @ matrix

            operators = {}
            for n in (b - 1, b):
                eye = torch.eye(n, device=stat.device, dtype=stat.dtype)
                delta = eye.diff(dim=0)
                operators[n] = torch.linalg.inv(eye + delta.T @ delta)
            rows = []
            for block, row in enumerate(groups):
                if row.size(-1) > 1:
                    row = solve(row)
                rows.append(row)
            return torch.cat(rows, dim=-1)

        scatter = nearby(scatter)
        gap = (means[i] - means[j]).square()
        spread = scatter[i] + scatter[j]
        noise = scatter[i] / count[i] + scatter[j] / count[j]
        evidence = (gap - noise).clamp_min(0)
        confidence = weights @ (evidence / (gap + spread).clamp_min(eps))
        basis = confidence.clamp(0, 1).sqrt()
        origin = torch.zeros_like(center[:1])
        self.register_buffer("landmark_origin", origin.float())
        self.register_buffer("landmark_scale", basis.float())
        center = unit((center - origin) * basis)
        affinity = center @ center.T
        same = h @ h.T
        diag = torch.eye(len(center), device=h.device, dtype=h.dtype)
        pairs = same - diag if n > 1 else 1 - diag
        radius = (((1 - affinity) * pairs).sum() / pairs.sum()).clamp_min(torch.finfo(h.dtype).eps)
        self.register_buffer("within_scale", radius.float())
        energy = self.discrepancy(affinity)
        spread = ((energy * pairs).sum() / pairs.sum()).clamp_min(torch.finfo(h.dtype).eps)
        K = (-energy / spread).exp()
        prior = K.mean(0, True)
        K = K - prior
        K = K - K.mean(1, True)
        code = h @ y
        if n == 1:
            coef = torch.linalg.pinv(K) @ (code - code.mean(0, True))
        else:
            residual = diag - h @ (h.T / h.sum(0)[:, None])
            noise = (K * residual).sum() / (len(h) - h.shape[1])
            coef = torch.linalg.solve(
                K + diag * noise.clamp_min(torch.finfo(h.dtype).eps), code - code.mean(0, True)
            )
        coef = coef * (
            center.norm()
            * math.sqrt(y.size(1) / self.nbin)
            / (K @ coef).norm().clamp_min(torch.finfo(h.dtype).eps)
        )
        self.register_buffer("landmarks", center.float())
        self.register_buffer("bandwidth", spread.float())
        self.register_buffer("kernel_mean", prior.float())
        self.register_buffer("kernel_coef", coef.float())

    def image_to_text(self, center):
        z = unit((center - self.landmark_origin) * self.landmark_scale)
        energy = self.discrepancy(z @ self.landmarks.T)
        K = (-energy / self.bandwidth).exp() - self.kernel_mean
        return (K - K.mean(1, True)) @ self.kernel_coef

    def semantic(self):
        t = self.prompts[None].expand(self.m, -1, -1)
        if not hasattr(self, "adapt_out"):
            return t
        residual = self.adapt_out + self.graph.softmax(-1) @ self.adapt_out
        return unit(t + self.flags[0, :, None, None] * (self.delta + residual))

    def bind(self, xy):
        self.xy = xy
        h = self.h
        keep = (xy[:, None] - xy[None]).abs().amax(-1) >= self.patch
        pos = h[None] * keep[:, :, None]
        self.pool = pos / pos.sum(1, True).clamp_min(1)
        raw = self.support[:113].transpose(0, 1).contiguous()
        self.clean = inputs(raw)
        if hasattr(self, "trunk"):
            self.clean = (*self.clean, self.support[32:113].transpose(0, 1))
        spec = unit(raw[:, 1].double() / raw[:, 8].double().clamp_min(torch.finfo(raw.dtype).eps))
        mean = unit(h.double().T @ spec)
        deviation = 1 - (spec * mean[self.labels]).sum(1)
        byclass = self.labels.argsort(stable=True).view(-1, self.shots)
        self.groups = byclass.gather(1, deviation[byclass].argsort(dim=1, stable=True)).T.contiguous()

    def matrices(self):
        core = filtered(
            self.mapping, self.init_core, self.smooth, ((0, 9), (1, 3), (0, 1), (1, 1), (0, 1), (1, 1))
        )
        ring = filtered(self.context, self.init_ring, self.smooth, ((0, 1), (1, 1), (0, 2), (1, 1)))
        return core, ring

    def project(self, features, matrices):
        x, y = features[:2]
        center = self.remove(x[:, : self.nbin], self.axis_core, self.scale_core)
        center = self.remove(center, self.recurring, self.reduce)
        ring = self.remove(y, self.axis_ring, self.scale_ring)
        core_map, ring_map = matrices
        mapped = center
        if hasattr(self, "adapt_out"):
            mapped = torch.where(
                self.flags[0, :, None, None].bool(), unit(center * self.landmark_scale), center
            )
        a = mapped @ core_map
        if hasattr(self, "adapt_out"):
            a = a + self.flags[0, :, None, None] * self.image_to_text(center)[None]
        if hasattr(self, "trunk"):
            a = a + self.trunk(features[2])[None]
        v = ring @ ring_map
        if self.mode == "inner":
            v = v * 0
        elif self.mode == "ring":
            a = a * 0
        return a, v

    def fuse(self, a, b):
        z = a + b
        return unit(z + F.gelu(F.layer_norm(z, (self.width,))) @ self.latent / math.sqrt(self.width))

    def features(self, raw):
        optical = features(raw)
        if hasattr(self, "trunk"):
            return (*optical, raw[:, 32:113])
        return optical

    def training_features(self, raw):
        optical = inputs(raw)
        if hasattr(self, "trunk"):
            return (*optical, raw[:, 32:113])
        return optical

    def forward(self, query, *, return_features=False):
        descriptors = self.features(query)
        logits, z = self.infer(descriptors, return_features=True)
        if self.m == 1:
            logits, z = logits[0], z[0]
        return (logits, z) if return_features else logits

    def infer(self, kernels, *, return_features=False):
        core, ring = self.project(kernels, self.matrices())
        class_vectors = self.semantic()
        z = self.fuse(core, ring)
        logits = self.log_temp.exp() * (z @ class_vectors.transpose(1, 2))
        return (logits, z) if return_features else logits

    def objective(self, batch):
        if not hasattr(self, "clean"):
            raise RuntimeError("Run bind_support(tokens, xy) before training a restored model")
        aug, hide, donor = batch[:3]
        t = self.semantic()
        matrices = self.matrices()
        h = self.h
        scale = self.log_temp.exp()
        a, b, c = self.flags

        def score(z):
            return scale * (z @ t.transpose(1, 2))

        def ce(scores):
            return F.cross_entropy(
                scores.transpose(1, 2), self.labels.expand(self.m, -1), reduction="none"
            )

        u, v = self.project(self.training_features(aug), matrices)
        z = self.fuse(u, v)
        logits = score(z)
        with torch.no_grad():
            x, y = self.project(self.clean, matrices)
            p = logits.softmax(-1)
            uncertainty = (p * (1 - p)).sum(-1)
            importance = uncertainty / ((uncertainty @ h / h.sum(0)) @ h.T).clamp_min(
                torch.finfo(z.dtype).eps
            )
        risks = (ce(logits) * importance)[:, self.groups].mean(-1)
        primary = risks.logsumexp(1) - math.log(self.shots)
        with torch.no_grad():
            centre = self.fuse(x, torch.zeros_like(y))
            disjoint = torch.einsum("nkc,mkd->mncd", self.pool, centre)
            same = (disjoint * h[None, :, :, None]).sum(2)
            reference = unit(centre + same)
        masked_core, masked_ring = self.project(self.training_features(conceal(aug, hide)), matrices)
        student = self.fuse(masked_core, masked_ring)
        with torch.no_grad():
            direction = (logits.softmax(-1) - h) @ t
            direction = direction - (direction * z).sum(-1, True) * z
            direction = unit(direction - (direction * student).sum(-1, True) * student)
        mismatch = student - reference
        residual = mismatch - (mismatch * direction).sum(-1, True) * direction
        geo = residual.square().sum(-1).mean(1) / 2

        def offdiag(x):
            y = x * self.off
            return unit((y - y.sum(-1, True) / self.off.sum(-1, True)) * self.off)

        rel = 1 - (offdiag(t @ t.transpose(1, 2)) * offdiag(self.graph)).sum(-1).mean(-1)

        donor_ring = v.index_select(1, donor)
        left, right = logits.log_softmax(-1), score(self.fuse(u, donor_ring)).log_softmax(-1)
        middle = torch.logaddexp(left, right) - math.log(2)
        js = ((left.exp() * (left - middle) + right.exp() * (right - middle)).sum(-1) / 2).mean(1)
        if self.loss_weights != (1.0, 1.0, 1.0):
            wa, wb, wc = self.loss_weights
            a, b, c = a * wa, b * wb, c * wc
        loss = primary + a * rel + b * geo + c * js
        return loss, torch.stack((loss, primary, b * geo, a * rel, c * js), 0)


def build_model(name, text, labels, tokens, xy, **kwargs):
    if name not in MODEL_ARMS:
        raise ValueError(f"Choose one of {tuple(MODEL_ARMS)}")
    return VLDGNet(text, labels, tokens, xy, arms=MODEL_ARMS[name], **kwargs)


_PARAMETERS = ("mapping", "context", "log_temp", "latent", "adapt_out")
_BUFFERS = (
    "prompts",
    "labels",
    "flags",
    "h",
    "off",
    "init_core",
    "init_ring",
    "smooth",
    "axis_core",
    "scale_core",
    "axis_ring",
    "scale_ring",
    "recurring",
    "reduce",
    "graph",
    "delta",
    "landmark_origin",
    "landmark_scale",
    "within_scale",
    "landmarks",
    "bandwidth",
    "kernel_mean",
    "kernel_coef",
)


def compact_state_dict(state):
    return {k: v for k, v in state.items() if k not in ("support", "local")}


def _trunk_mode(state):
    if "trunk.encoder.state.0.x_proj_weight" in state:
        return "mamba"
    if "trunk.encoder.layers.0.weight" in state:
        return "mobile" if state["trunk.encoder.layers.0.weight"].size(1) == 1 else "cnn"
    return "standard"


def restore_model(state, arm="ABC", mode=None, device="cpu", patch=None):
    if isinstance(state, (str, os.PathLike)):
        state = torch.load(state, map_location="cpu", weights_only=True)
    config = state.get("config") or {}
    lanes = state.get("lanes")
    state = compact_state_dict(state.get("model", state.get("state", state)))
    flags = state["flags"]
    if lanes == 8 and state["mapping"].size(0) == 1:
        if arm not in (None, "all", "ABC", "v3"):
            raise ValueError("Only ABC parameters were retained for this experiment")
        for name in _PARAMETERS:
            state[name] = state[name].expand(8, *state[name].shape[1:]).clone()
    arms = tuple("".join(c for c, on in zip("ABC", col) if on) or "Base" for col in flags.T.tolist())
    if arm is not None and arm != "all":
        arm = MODEL_ARMS.get(arm, (arm,))[0]
        if arm not in arms:
            raise ValueError(f"Arm {arm!r} missing, available arms are {arms}")
        i = arms.index(arm)
        for name in _PARAMETERS:
            if name in state:
                state[name] = state[name][i : i + 1].clone()
        state["flags"] = flags[:, i : i + 1].clone()
        if "A" not in arm:
            state.pop("adapt_out", None)
        arms = (arm,)

    net = VLDGNet.__new__(VLDGNet)
    nn.Module.__init__(net)
    net.arms, net.m = arms, len(arms)
    net.b = state["smooth"].size(0)
    net.nbin, net.width = state["mapping"].shape[1:]
    net.shots = len(state["labels"]) // len(state["prompts"])
    net.patch = int(patch if patch is not None else config.get("patch", 19))
    net.loss_weights = tuple(config.get("weights", config.get("loss_weights", net.loss_weights)))
    net.mode = mode or config.get("mode") or _trunk_mode(state)
    if net.mode in ("reverse", "h13", "h18", "joint"):
        net.mode = "standard"
    if net.mode not in MODES:
        raise ValueError(f"Unknown mode {net.mode!r}")
    for name in _PARAMETERS:
        if name != "adapt_out" or "adapt_out" in state:
            setattr(net, name, nn.Parameter(torch.empty_like(state[name])))
    for name in _BUFFERS:
        net.register_buffer(name, torch.empty_like(state[name]))
    net.register_buffer("support", None, persistent=False)
    net.register_buffer("local", None, persistent=False)
    net._attach_trunk(0)
    net.load_state_dict(state)
    return net.to(device).eval()


def _scan(x, dt, A, B, C, D, bias):
    if x.is_cuda:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        return selective_scan_fn(
            x, dt, A, B, C, D, z=None, delta_bias=bias, delta_softplus=True, return_last_state=False
        )
    n, channels, length = x.shape
    state = x.new_zeros(n, channels, A.size(1))
    B = B.repeat_interleave(channels // B.size(1), dim=1)
    C = C.repeat_interleave(channels // C.size(1), dim=1)
    dt = F.softplus(dt + bias[None, :, None])
    values = []
    for i in range(length):
        step = dt[:, :, i, None]
        state = torch.exp(step * A) * state + step * B[..., i] * x[:, :, i, None]
        values.append((state * C[..., i]).sum(-1))
    return torch.stack(values, dim=-1) + x * D[None, :, None]


class SS2D(nn.Module):

    def __init__(self, channels=64, states=16):
        super().__init__()
        self.states = states
        self.rank = rank = math.ceil(channels / 16)
        self.in_proj = nn.Linear(channels, 2 * channels, bias=False)
        self.conv2d = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.act = nn.SiLU()
        self.x_proj_weight = nn.Parameter(
            torch.stack([nn.Linear(channels, rank + 2 * states, bias=False).weight for _ in range(4)])
        )
        steps = []
        for _ in range(4):
            layer = nn.Linear(rank, channels)
            nn.init.uniform_(layer.weight, -(rank**-0.5), rank**-0.5)
            dt = torch.exp(
                torch.rand(channels) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            ).clamp(min=1e-4)
            with torch.no_grad():
                layer.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            steps.append(layer)
        self.dt_projs_weight = nn.Parameter(torch.stack([m.weight for m in steps]))
        self.dt_projs_bias = nn.Parameter(torch.stack([m.bias for m in steps]))
        rates = torch.arange(1, states + 1, dtype=torch.float32).repeat(4 * channels, 1)
        self.A_logs = nn.Parameter(rates.log())
        self.Ds = nn.Parameter(torch.ones(4 * channels))
        self.A_logs._no_weight_decay = self.Ds._no_weight_decay = True
        self.out_norm = nn.LayerNorm(channels)
        self.out_proj = nn.Linear(channels, channels, bias=False)

    def forward(self, x):
        n, h, w, c = x.shape
        length = h * w
        projected, gate = self.in_proj(x).chunk(2, dim=-1)
        local = self.act(self.conv2d(projected.permute(0, 3, 1, 2).contiguous()))
        row_col = torch.stack((local.flatten(2), local.transpose(2, 3).contiguous().flatten(2)), 1)
        directions = torch.cat((row_col, row_col.flip(-1)), 1)
        data = torch.einsum("b k d l, k c d -> b k c l", directions, self.x_proj_weight)
        dt, B, C = data.split((self.rank, self.states, self.states), dim=2)
        dt = torch.einsum("b k r l, k d r -> b k d l", dt, self.dt_projs_weight)
        y = _scan(
            directions.float().view(n, -1, length),
            dt.contiguous().float().view(n, -1, length),
            -self.A_logs.float().exp(),
            B.float(),
            C.float(),
            self.Ds.float(),
            self.dt_projs_bias.float().view(-1),
        ).view(n, 4, c, length)
        reverse = y[:, 2:].flip(-1)

        def unroll(col):
            return col.view(n, c, w, h).transpose(2, 3).contiguous().view(n, c, length)

        y = y[:, 0] + reverse[:, 0] + unroll(y[:, 1]) + unroll(reverse[:, 1])
        y = self.out_norm(y.transpose(1, 2).contiguous().view(n, h, w, c))
        return self.out_proj(y * F.silu(gate))


class ScanOnly(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.project = nn.Linear(48, 64, bias=False)
        self.state = nn.ModuleList([SS2D() for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(64) for _ in range(2)])
        self.out = nn.Linear(128, out, bias=False)

    def forward(self, x):
        t = self.project(x.permute(0, 2, 3, 1))
        for block, norm in zip(self.state, self.norm):
            t = t + 0.25 * block(norm(t).contiguous())
        return self.out(torch.cat((t.mean((1, 2)), t[:, 4, 4]), 1))


class ConvOnly(nn.Module):
    def __init__(self, out, mobile):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate([(48, 64), (64, 96), (96, 128)]):
            if mobile:
                layers.extend(
                    [
                        nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False),
                        nn.BatchNorm2d(a),
                        nn.SiLU(),
                        nn.Conv2d(a, b, 1, bias=False),
                    ]
                )
            else:
                layers.append(nn.Conv2d(a, b, 3, padding=1, bias=False))
            layers.extend([nn.BatchNorm2d(b), nn.SiLU()])
            if i < 2:
                layers.append(nn.AvgPool2d(3, 2, 1, count_include_pad=False))
        self.layers = nn.Sequential(*layers)
        self.out = nn.Linear(256, out, bias=False)

    def forward(self, x):
        t = self.layers(x)
        return self.out(torch.cat((t.mean((2, 3)), t[:, :, 1, 1]), 1))


class Trunk(nn.Module):

    def __init__(self, kind, bands, width):
        super().__init__()
        self.kind = kind
        axis = torch.linspace(0, bands - 1, 48)
        span = max(bands / 48, 1)
        weights = (1 - (axis[:, None] - torch.arange(bands)).abs() / span).clamp_min(0)
        self.register_buffer("bank", F.normalize(weights, p=1, dim=1)[:, :, None, None])
        self.project = nn.Linear(384, width, bias=False)
        self.encoder = ScanOnly(384) if kind == "mamba" else ConvOnly(384, mobile=kind == "mobile")

    def _apply_block(self, pixels):
        x = _grid(pixels).permute(0, 3, 1, 2)
        x = (F.normalize(x, dim=1) * math.sqrt(x.size(1))).contiguous()
        h = self.encoder(F.conv2d(x, self.bank))
        return self.project(F.normalize(F.layer_norm(h, (384,)), dim=1))

    def forward(self, pixels):
        if self.training:
            return self._apply_block(pixels)
        return torch.cat([self._apply_block(v) for v in pixels.split(256)], dim=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(100)
    k, shots, bands = 3, 5, 48
    n = k * shots
    labels = torch.arange(k).repeat_interleave(shots)
    coords = torch.stack((torch.arange(n) * 19, torch.zeros(n, dtype=torch.long)), 1)
    text = torch.randn(3, k, 1024)
    tokens = torch.rand(n, 113, bands) + 0.1
    tokens[:, 6:9] = torch.tensor([0.1, 0.6, 1.1])[None, :, None]
    net = build_model("all", text, labels, tokens, coords)
    hide = (torch.arange(bands) < bands // 4).expand(n, -1)
    loss, components = net.objective((tokens, hide, torch.arange(n).roll(shots)))
    loss.sum().backward()
    assert torch.isfinite(components).all()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    state = net.state_dict()
    assert not {"support", "local"}.intersection(state)
    with torch.no_grad():
        logits = net.eval()(tokens)
        restored = restore_model(state, arm=None)
        torch.testing.assert_close(restored(tokens), logits, rtol=0, atol=0)
        print(f"CPU check passed. Arms {net.arms}, logits {tuple(logits.shape)}.")
