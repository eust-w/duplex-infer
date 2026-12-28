"""Image encoders other than Qwen's: InternVL's, Pixtral's (also in Mistral 3), and those of Gemma 3 (SigLIP) and LLaVA (CLIP).

All are plain transformers over patches; they differ in how a patch knows its place, in norms, and in how the
patches of an image become fewer tokens of the language model's width.
"""
from __future__ import annotations

import json
import math
import os
from collections import OrderedDict

import torch
import torch.nn.functional as F

CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def kind(outer: dict) -> str | None:
    """Which of these a config.json asks for."""
    theirs = outer.get("model_type")
    inner = (outer.get("vision_config") or {}).get("model_type")
    if theirs in ("internvl", "internvl_chat"):
        return "internvl"
    if theirs == "mistral3" or theirs == "llava" and inner == "pixtral":
        return "pixtral"
    return {"gemma3": "siglip", "llava": "clip"}.get(theirs)


def settings(outer: dict) -> dict:
    """What the encoder needs of a config.json, under one set of names."""
    v, k = outer["vision_config"], kind(outer)

    def side(x):
        return x if isinstance(x, int) else x[0]

    size = {"siglip": 224, "clip": 336, "internvl": 448, "pixtral": 1540}[k]
    out = {"kind": k, "layers": v.get("num_hidden_layers", {"siglip": 27}.get(k, 24)), "heads": v.get("num_attention_heads", 16),
           "patch_size": side(v.get("patch_size", 14)), "image_size": side(v.get("image_size", size)), "eps": v.get("layer_norm_eps", 1e-6 if k != "clip" else 1e-5),
           "act": v.get("hidden_act", {"siglip": "gelu_pytorch_tanh", "clip": "quick_gelu", "pixtral": "silu"}.get(k, "gelu")), "merge": 1}
    if k == "internvl":
        out |= {"merge": round(1 / outer.get("downsample_ratio", 0.5)), "old": outer["model_type"] == "internvl_chat",
                "norm": v.get("norm_type", v.get("normalization_type", "layer_norm")), "qk_norm": bool(v.get("use_qk_norm", v.get("qk_normalization")))}
    elif k == "pixtral":
        out |= {"merge": outer.get("spatial_merge_size", 2) if outer["model_type"] == "mistral3" else 1,
                "theta": (v.get("rope_parameters") or {}).get("rope_theta") or v.get("rope_theta", 10000.0)}
    elif k == "siglip":
        out["tokens"] = outer.get("mm_tokens_per_image", 256)
    layer = outer.get("vision_feature_layer", -1 if k != "clip" else -2)
    if not isinstance(layer, int):
        raise ValueError("models that read several layers of their image encoder are not supported")
    # hidden_states[-1] comes after the last layer.
    out["used"] = out["layers"] + 1 + layer if layer < 0 else layer
    out["gelu"] = outer.get("projector_hidden_act", "gelu")
    return out


def load(cfg, get, put) -> dict:
    v = cfg.vision
    k, old = v["kind"], v.get("old")

    def pair(name, optional=False):
        weight, bias = get(name + ".weight", optional=optional), get(name + ".bias", optional=True)
        return None if weight is None else (put(weight), None if bias is None else put(bias))

    if k == "internvl":
        root = "vision_model." if old else "vision_tower."
        e = root + "embeddings."
        w = {"patch": pair(e + ("patch_embedding" if old else "patch_embeddings.projection")),
             "first": put(get(e + ("class_embedding" if old else "cls_token"))),
             "places": put(get(e + ("position_embedding" if old else "position_embeddings")).squeeze(0))}
        layers, names = root + ("encoder.layers." if old else "encoder.layer."), ("norm1", "norm2") if old else ("layernorm_before", "layernorm_after")
        attn, out, ffn = "attn.", "attn.proj" if old else "attention.projection_layer", ("mlp.fc1", "mlp.fc2")
        attn = attn if old else "attention."
    elif k == "pixtral":
        w = {"patch": pair("vision_tower.patch_conv"), "before": pair("vision_tower.ln_pre")}
        layers, names, attn, out = "vision_tower.transformer.layers.", ("attention_norm", "ffn_norm"), "attention.", "attention.o_proj"
        ffn = "feed_forward.gate_proj", "feed_forward.up_proj", "feed_forward.down_proj"
    else:
        root = "vision_tower."
        if get("vision_tower.vision_model.embeddings.patch_embedding.weight", optional=True) is not None:
            root += "vision_model."
        w = {"patch": pair(root + "embeddings.patch_embedding"), "places": put(get(root + "embeddings.position_embedding.weight"))}
        if k == "clip":
            w["first"], w["before"] = put(get(root + "embeddings.class_embedding")), pair(root + "pre_layrnorm")
        else:
            w["after"] = pair(root + "post_layernorm")
        layers, names, attn, out, ffn = root + "encoder.layers.", ("layer_norm1", "layer_norm2"), "self_attn.", "self_attn.out_proj", ("mlp.fc1", "mlp.fc2")
    w["patch"] = w["patch"][0].flatten(1), w["patch"][1]
    w["blocks"] = []
    for i in range(v["used"]):
        b = f"{layers}{i}."
        if get(b + attn + "qkv.weight", optional=True) is not None:
            qkv = pair(b + attn + "qkv")
        else:
            parts = [pair(f"{b}{attn}{x}_proj") for x in "qkv"]
            qkv = torch.cat([p[0] for p in parts]), None if parts[0][1] is None else torch.cat([p[1] for p in parts])
        block = {"norm1": pair(b + names[0]), "norm2": pair(b + names[1]), "qkv": qkv, "o": pair(b + out), "mlp": [pair(b + n) for n in ffn]}
        if v.get("qk_norm"):
            block["qk"] = [put(get(b + attn + x + ".weight")) for x in ("q_norm", "k_norm")]
        if k == "internvl":
            block["scale"] = [put(get(b + n)) for n in (("ls1", "ls2") if old else ("lambda_1", "lambda_2"))]
        w["blocks"].append(block)
    m = "multi_modal_projector."
    if k == "siglip":
        norm = get(m + "mm_soft_emb_norm.weight")
        w["norm"], w["out"] = put(norm.to(torch.promote_types(norm.dtype, torch.float32)) + 1), put(get(m + "mm_input_projection_weight"))
        return w
    if k == "internvl":
        w["norm"] = pair("mlp1.0" if old else m + "layer_norm")
        w["out"] = [pair(n) for n in (("mlp1.1", "mlp1.3") if old else (m + "linear_1", m + "linear_2"))]
        return w
    if v["merge"] > 1:
        w["norm"], w["join"] = pair(m + "norm"), pair(m + "patch_merger.merging_layer")
    w["out"] = [pair(m + "linear_1"), pair(m + "linear_2")]
    return w


ACTS = {"gelu": F.gelu, "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"), "gelu_fast": lambda x: F.gelu(x, approximate="tanh"),
        "quick_gelu": lambda x: x * torch.sigmoid(1.702 * x), "silu": F.silu, "relu": F.relu}


class Tower:
    """Called like vision.Encoder."""

    def __init__(self, cfg, device, dtype, path: str | None):
        self.cfg, self.v, self.device, self.dtype = cfg, cfg.vision, device, dtype
        self.turns: OrderedDict = OrderedDict()
        k = self.v["kind"]
        mean, std = {"internvl": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), "siglip": ([0.5] * 3, [0.5] * 3)}.get(k, (CLIP_MEAN, CLIP_STD))
        if path and os.path.exists(file := os.path.join(path, "preprocessor_config.json")):
            with open(file) as f:
                c = json.load(f)
            mean, std = c.get("image_mean") or mean, c.get("image_std") or std
        self.mean, self.std = (torch.tensor(x, device=device, dtype=torch.float32) for x in (mean, std))
        self.breaks = None
        if k == "pixtral" and path:
            from .tokens import load_tokenizer
            tk = load_tokenizer(path)
            self.breaks = [tk.token_to_id(t) for t in ("[IMG_BREAK]", "[IMG_END]")]

    def _turn(self, H: int, W: int):
        """Rotations by row and column, for Pixtral."""
        if (H, W) not in self.turns:
            size = self.v["dim"] // self.v["heads"]
            inv = 1.0 / self.v["theta"] ** (torch.arange(0, size, 2).float() / size)
            r, c = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
            ang = torch.cat((torch.outer(r.flatten(), inv[::2]), torch.outer(c.flatten(), inv[1::2])), 1).repeat(1, 2)
            self.turns[H, W] = [x.to(self.device, torch.promote_types(self.dtype, torch.float32)) for x in (ang.cos(), ang.sin())]
            if len(self.turns) > 64:
                self.turns.popitem(last=False)
        self.turns.move_to_end((H, W))
        return self.turns[H, W]

    def _norm(self, x, w, eps=None):
        weight, bias = w
        if self.v["kind"] == "pixtral":
            return F.rms_norm(x, weight.shape, weight, 1e-5 if eps is None else eps)
        if self.v.get("norm") == "rms_norm" and bias is None:
            return F.rms_norm(x, weight.shape, weight, self.v["eps"])
        return F.layer_norm(x, weight.shape, weight, bias, self.v["eps"] if eps is None else eps)

    def _attend(self, w, x, turn):
        B, N, C = x.shape
        q, k, v = F.linear(x, *w["qkv"]).chunk(3, -1)
        if "qk" in w:
            q, k = (F.rms_norm(y, n.shape, n, self.v["eps"]) for y, n in zip((q, k), w["qk"]))
        q, k, v = (y.view(B, N, self.v["heads"], -1).transpose(1, 2) for y in (q, k, v))
        if turn:
            cos, sin = turn

            def rotate(y):
                a, b = y.to(cos.dtype).chunk(2, -1)
                return (y * cos + torch.cat((-b, a), -1) * sin).to(self.dtype)

            q, k = rotate(q), rotate(k)
        return F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C), *w["o"])

    @torch.inference_mode()
    def __call__(self, w, pixels, embed=None):
        """pixels: [images, height, width, 3], all of one size. Returns [images, tokens, hidden]."""
        v, p, act, kind = self.v, self.v["patch_size"], ACTS[self.v["act"]], self.v["kind"]
        B, H, W = len(pixels), pixels.shape[1] // p, pixels.shape[2] // p
        self.v["dim"] = w["patch"][0].shape[0]
        x = ((pixels.to(torch.float32) / 255 - self.mean) / self.std).to(self.dtype)
        x = x.view(B, H, p, W, p, 3).permute(0, 1, 3, 5, 2, 4).reshape(B, H * W, -1)
        x = F.linear(x, *w["patch"])
        if "first" in w:
            x = torch.cat((w["first"].view(1, 1, -1).expand(B, -1, -1), x), 1)
        if "places" in w:
            x = x + w["places"]
        if "before" in w:
            x = self._norm(x, w["before"])
        turn = self._turn(H, W) if kind == "pixtral" else None
        for b in w["blocks"]:
            one, two = b.get("scale", (1, 1))
            x = x + one * self._attend(b, self._norm(x, b["norm1"]), turn)
            h = self._norm(x, b["norm2"])
            if len(b["mlp"]) == 3:
                gate, up, down = b["mlp"]
                h = F.linear(act(F.linear(h, *gate)) * F.linear(h, *up), *down)
            else:
                h = F.linear(act(F.linear(h, *b["mlp"][0])), *b["mlp"][1])
            x = x + two * h
        if "after" in w:
            x = self._norm(x, w["after"])
        if "first" in w:
            x = x[:, 1:]
        return self._project(w, x, H, W, embed)

    def _project(self, w, x, H: int, W: int, embed):
        """Makes tokens of the patches."""
        v, m, B, C = self.v, self.v["merge"], len(x), x.shape[-1]
        if v["kind"] == "siglip":
            by = H // math.isqrt(v["tokens"])
            x = F.avg_pool2d(x.mT.reshape(B, C, H, W), by).flatten(2).mT
            return F.rms_norm(x, w["norm"].shape, w["norm"], v["eps"]) @ w["out"]
        act = ACTS[v["gelu"]]
        if v["kind"] == "internvl":
            x = x.view(B, H // m, m, W // m, m, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H * W // m ** 2, -1)
            x = F.layer_norm(x, w["norm"][0].shape, *w["norm"], 1e-5)
        elif m > 1:
            x = self._norm(x, w["norm"], self.cfg.rms_eps)
            x = x.view(B, H // m, m, W // m, m, C).permute(0, 1, 3, 5, 2, 4).reshape(B, H * W // m ** 2, -1)
            x = F.linear(x, *w["join"])
        one, two = w["out"]
        x = F.linear(act(F.linear(x, *one)), *two)
        if self.breaks:  # each row ends with a token of the vocabulary
            rows = H // m
            ends = embed[torch.tensor([self.breaks[0]] * (rows - 1) + [self.breaks[1]], device=x.device)]
            x = torch.cat((x.unflatten(1, (rows, -1)), ends[None, :, None].expand(B, -1, -1, -1)), 2).flatten(1, 2)
        return x
