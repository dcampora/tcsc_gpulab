"""Checkpoint loading and a full-prefix Qwen3 engine."""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MAX_CONTEXT = 256
MAX_SLOTS = 4
GIB = 1024 ** 3


@dataclass(frozen=True)
class ModelAssets:
    config: dict
    tokenizer: Tokenizer
    weights_file: Path


@cache
def load_assets():
    checkpoint = Path(snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
    ))
    return ModelAssets(
        config=json.loads((checkpoint / "config.json").read_text()),
        tokenizer=Tokenizer.from_file(str(checkpoint / "tokenizer.json")),
        weights_file=checkpoint / "model.safetensors",
    )


def load_weights(device, dtype):
    weights = {}
    with safe_open(load_assets().weights_file, framework="pt", device="cpu") as checkpoint_file:
        for name in checkpoint_file.keys():
            if name != "lm_head.weight":  # Tied to model.embed_tokens.weight.
                weights[name] = checkpoint_file.get_tensor(name).to(device=device, dtype=dtype)
    return weights


def rms_norm(x, weight, eps):
    x32 = x.float()
    normalised = x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps)
    return normalised.to(x.dtype) * weight


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class Engine:
    def __init__(self, weights):
        self.weights = weights
        embed = weights["model.embed_tokens.weight"]
        self.device, self.dtype = embed.device, embed.dtype
        self.config = load_assets().config
        self.head_dim = self.config["head_dim"]
        self.q_heads = self.config["num_attention_heads"]
        self.kv_heads = self.config["num_key_value_heads"]
        frequencies = torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
        self.inv_freq = self.config["rope_theta"] ** (-frequencies / self.head_dim)

    def norm(self, x, name):
        return rms_norm(x, self.weights[name], self.config["rms_norm_eps"])

    def linear(self, x, name):
        return F.linear(x, self.weights[name])

    def qkv(self, x, prefix, cos, sin):
        batch, steps, _ = x.shape
        q = self.linear(x, prefix + "q_proj.weight").view(batch, steps, self.q_heads, self.head_dim)
        k = self.linear(x, prefix + "k_proj.weight").view(batch, steps, self.kv_heads, self.head_dim)
        v = self.linear(x, prefix + "v_proj.weight").view(batch, steps, self.kv_heads, self.head_dim)
        q = self.norm(q, prefix + "q_norm.weight").transpose(1, 2)
        k = self.norm(k, prefix + "k_norm.weight").transpose(1, 2)
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin, v.transpose(1, 2)

    def attention_weights(self, q, k, allowed):
        group = self.q_heads // self.kv_heads
        k = k.repeat_interleave(group, dim=1)
        scores = (q.float() @ k.float().transpose(-2, -1)) * self.head_dim ** -0.5
        return scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)

    def attention(self, q, k, v, allowed):
        probs = self.attention_weights(q, k, allowed).to(v.dtype)
        v = v.repeat_interleave(self.q_heads // self.kv_heads, dim=1)
        return probs @ v

    def hidden(self, ids, positions, allowed, update_kv=None):
        # ids / positions: [batch, query positions]. allowed: [batch, 1, query positions, keys].
        x = F.embedding(ids, self.weights["model.embed_tokens.weight"])
        angles = positions[..., None] * self.inv_freq
        angles = torch.cat((angles, angles), dim=-1)[:, None]
        cos, sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        for layer in range(self.config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}."
            normed = self.norm(x, prefix + "input_layernorm.weight")
            q, k, v = self.qkv(normed, prefix + "self_attn.", cos, sin)
            if update_kv is not None:
                k, v = update_kv(layer, k, v)
            attention = self.attention(q, k, v, allowed).transpose(1, 2).flatten(2)
            x = x + self.linear(attention, prefix + "self_attn.o_proj.weight")
            normed = self.norm(x, prefix + "post_attention_layernorm.weight")
            gated = F.silu(self.linear(normed, prefix + "mlp.gate_proj.weight"))
            gated = gated * self.linear(normed, prefix + "mlp.up_proj.weight")
            x = x + self.linear(gated, prefix + "mlp.down_proj.weight")
        return self.norm(x, "model.norm.weight")

    def logits(self, x):
        return self.linear(x, "model.embed_tokens.weight").float()

    def forward(self, ids, *, all_logits=False):
        positions = torch.arange(ids.shape[1], device=self.device).expand_as(ids)
        allowed = positions[:, None, :, None] >= positions[:, None, None, :]
        hidden = self.hidden(ids, positions, allowed)
        return self.logits(hidden if all_logits else hidden[:, -1])


def encode(text):
    return load_assets().tokenizer.encode(text, add_special_tokens=False).ids


def token_tensor(rows, engine):
    return torch.tensor(rows, device=engine.device, dtype=torch.long)


def check_length(prompt, steps):
    if not prompt or steps < 1 or len(prompt) + steps > MAX_CONTEXT:
        raise ValueError(f"Use a nonempty prompt and 1–{MAX_CONTEXT - len(prompt)} new tokens.")


@torch.inference_mode()
def greedy(engine, prompt, steps, emit):
    check_length(prompt, steps)
    prefix = list(prompt)
    for _ in range(steps):
        token = engine.forward(token_tensor([prefix], engine)).argmax(-1).item()
        prefix.append(token)
        emit(token)
