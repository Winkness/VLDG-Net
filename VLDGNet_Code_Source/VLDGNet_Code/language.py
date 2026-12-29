from pathlib import Path
from functools import lru_cache
import gzip
import html
import regex
import torch
from torch import nn
import dataset as ds

FILES = dict(RN50="RN50.pt", clip16="ViT-B-16.pt", clip32="ViT-B-32.pt", clip14="ViT-L-14.pt")
ALIAS = {"RN50": "RN50", "ViT-B/16": "clip16", "ViT-B/32": "clip32", "ViT-L/14": "clip14"}
EMBEDDINGS = Path(__file__).resolve().parent / "checkpoints" / "text_tower.pt"


class BPE:

    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            pairs = [tuple(x.split()) for x in f.read().splitlines()[1:48895]]
        ascii_codes = [*range(33, 127), *range(161, 173), *range(174, 256)]
        other = [x for x in range(256) if x not in ascii_codes]
        chars = list(map(chr, ascii_codes)) + [chr(256 + i) for i in range(len(other))]
        self.byte = dict(zip(ascii_codes + other, chars))
        self.merges = {v: i for i, v in enumerate(pairs)}
        self.ids = {
            t: i
            for i, t in enumerate(
                chars + [t + "</w>" for t in chars] + ["".join(pair) for pair in pairs]
            )
        }
        self.pattern = regex.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+", regex.I
        )
        self.memo = {}

    def encode(self, text):
        seq = []
        for word in self.pattern.findall(" ".join(html.unescape(html.unescape(text)).lower().split())):
            if word not in self.memo:
                parts = [self.byte[b] for b in word.encode("utf8")]
                parts[-1] += "</w>"
                while len(parts) > 1:
                    pairs = set(zip(parts, parts[1:])) & self.merges.keys()
                    if not pairs:
                        break
                    pair = min(pairs, key=self.merges.get)
                    merged = []
                    i = 0
                    while i < len(parts):
                        if tuple(parts[i : i + 2]) == pair:
                            merged.append("".join(pair))
                            i += 2
                        else:
                            merged.append(parts[i])
                            i += 1
                    parts = merged
                self.memo[word] = [self.ids[t] for t in parts]
            seq.extend(self.memo[word])
        return [49406, *seq, 49407]


@lru_cache(maxsize=2)
def vocabulary(clip_dir):
    return BPE(Path(clip_dir) / "bpe_simple_vocab_16e6.txt.gz")


def tokenize(clip_dir, groups, device):
    tokenizer = vocabulary(clip_dir)
    lines = [s for group in groups for s in group]
    ids = torch.zeros(len(lines), 77, dtype=torch.long)
    for i, text in enumerate(lines):
        q = tokenizer.encode(text)
        if len(q) > 77:
            raise ValueError(f"Prompt exceeds the CLIP context length: {text}")
        ids[i, : len(q)] = torch.tensor(q)
    return ids.to(device)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, d // 64)
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.ModuleDict({"c_fc": nn.Linear(d, 4 * d), "c_proj": nn.Linear(4 * d, d)})

    def forward(self, x, mask):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        y = self.mlp["c_fc"](self.ln_2(x))
        return x + self.mlp["c_proj"](y * torch.sigmoid(1.702 * y))


class TextTower(nn.Module):
    def __init__(self, state):
        super().__init__()
        n, d = state["token_embedding.weight"].shape
        layers = len(
            [
                x
                for x in state
                if x.startswith("transformer.resblocks.") and x.endswith(".attn.in_proj_bias")
            ]
        )
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.positional_embedding = nn.Parameter(torch.empty(77, d))
        self.token_embedding = nn.Embedding(n, d)
        self.ln_final = nn.LayerNorm(d)
        self.text_projection = nn.Parameter(torch.empty(state["text_projection"].shape))
        self.register_buffer("mask", torch.full((77, 77), -torch.inf).triu_(1), persistent=False)
        self.load_state_dict({k: state[k].float() for k in self.state_dict()}, strict=True)
        self.requires_grad_(False).eval()

    def forward(self, ids):
        x = (self.token_embedding(ids) + self.positional_embedding).transpose(0, 1)
        for block in self.transformer.resblocks:
            x = block(x, self.mask)
        x = self.ln_final(x.transpose(0, 1))
        return x[torch.arange(len(ids), device=x.device), ids.argmax(-1)] @ self.text_projection


@lru_cache(maxsize=1)
def load_tower(clip_dir, encoder, device):
    path = Path(clip_dir) / FILES[ALIAS.get(encoder, encoder)]
    tower = TextTower(torch.jit.load(str(path), map_location="cpu").state_dict())
    return tower.to(device)


@lru_cache(maxsize=1)
def _visual(clip_dir, device, scene, variant):
    tower = torch.jit.load(str(Path(clip_dir) / FILES["RN50"]), map_location=device).visual.eval()
    return tower, set()


@lru_cache(maxsize=1)
def bank():
    return torch.load(EMBEDDINGS, weights_only=True, map_location="cpu")


@torch.no_grad()
def class_inputs(a, cfg, batch, device):
    scene, tag = a.dataset, cfg["text"]
    k = int(batch["y"].max()) + 1
    if tag in ("no_text", "zero_text"):
        return ds.select_text(torch.zeros(5, k, 1024), scene, tag), 0
    if tag in ("visual", "brightness"):
        enc, seen = _visual(a.clip_dir, device, scene, tag)
        n = 2 * len(batch["y"])
        earlier = k in ds.K[: ds.SCENES.index(scene)] or batch.get("seed", 100) > 100
        if earlier and n not in seen:
            ds.visual_prototypes(
                a.data_path, scene, batch["xy"], batch["y"], enc, tag, device=device, patch=cfg["patch"]
            )
        seen.add(n)
        vectors = ds.visual_prototypes(
            a.data_path, scene, batch["xy"], batch["y"], enc, tag, device=device, patch=cfg["patch"]
        )
        return vectors.cpu(), sum(p.numel() for p in enc.parameters())
    encoder = tag if tag in FILES else "RN50"
    variant = "full" if tag in FILES else tag
    if a.text_mode == "frozen":
        store = bank()
        if encoder != "RN50":
            vec = store[scene][encoder]
        elif tag == "unrelated":
            vec = ds.select_text(store["unrelated"], scene, tag)
        else:
            vec = ds.select_text(store[scene]["RN50"], scene, variant)
        return vec.contiguous(), store["parameters"][encoder]
    tower = load_tower(a.clip_dir, encoder, device)
    if encoder != "RN50":
        lines = ds.prompts(scene)
    elif tag == "unrelated":
        lines = [ds.UNRELATED]
    else:
        lines = ds.prompts(scene, "bank")
    encoded = tower(tokenize(a.clip_dir, lines, device)).cpu()
    if tag == "unrelated":
        vec = ds.select_text(encoded, scene, variant)
    else:
        vec = encoded.view(len(lines), k, -1)
        if encoder == "RN50":
            vec = ds.select_text(vec, scene, variant)
    return vec.contiguous(), sum(p.numel() for p in tower.parameters())
