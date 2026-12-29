#!/usr/bin/env python3
# Copyright 2026 Juan Carlo Sagre
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Gutenberg StemDNA — 7-Layer Unified Multimodal & Multilingual Trainer (v55-v5)
Author: Juan Carlo Sagre
License: Apache-2.0

v11 Unified 5-Layer Architecture (Not a bolted-together hybrid — pure DNA synthesis):
  Layout: [1st Attn] -> [2nd SSM] -> [3rd Attn] -> [4th SSM] -> [5th Attn] -> [6th SSM] -> [7th Attn]

  1. Attention Layers (1st, 3rd, 5th — 90%-Capped / 10% Sliding-Window KV Cache):
     - Retains exact token-to-token retrieval (Q @ K^T with offset-aware RoPE)
       and zero-initialized VSA role-filler binding.
     - Caps persistent KV cache by 90% (keeps only the most recent 10% window,
       O(1) bounded memory) for fast local retrieval & multi-step generation retention.
  2. SSM Layers (2nd, 4th — Bounded Decay-Free Surprise-Driven Associative Memory):
     - Retains O(1) linear sequence processing and compact fixed-size state S.
     - Surprise-modulated delta-rule updates (err = v_t - S @ k_t) with soft
       Frobenius state-norm bounding so long-range memory stays decay-free without drift.
  3. 1.58-Bit Ternary Compute + Per-Unit Scoped C-LoRA + Anti-Collapse Pooling:
     - All 5 layers use BitLinear158 + stage-routed C-LoRA blocks.
     - Uses `content_eq` pooling + residual `id_proj` + 15-step LR warmup.
     - Enforces strict 70% freeze gate -> C-LoRA refinement -> 100% jump gate
       across all 12 curriculum units (1..3, 4.1..4.7, 5, 6).
"""

from __future__ import annotations

import os


def _configure_cpu_env_early() -> int:
    logical = os.cpu_count() or 4
    target_threads = min(6, max(1, logical // 2)) if logical >= 8 else max(1, logical)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(target_threads))
    return target_threads


_DEFAULT_THREADS = _configure_cpu_env_early()

import argparse
import csv
import datetime as _dt
import json
import math
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 0. Curriculum Units, Platform & Workspace Management
# ---------------------------------------------------------------------------

CURRICULUM_UNITS: List[Tuple[str, str, str, int]] = [
    ("1", "identity", "Stage 1: Identity (digits, numbers, quantity)", 1),
    ("2", "sequence", "Stage 2: Sequence Understanding (order, position)", 2),
    ("3", "matching_sorting", "Stage 3: Matching & Sorting (patterns, grouping)", 3),
    ("3.5", "comp_gen", "Stage 3.5: Compositional Generalization (symbol binding & inverse ops)", 3),
    ("4.1", "math_l1_addition", "Stage 4 L01: Arithmetic — Addition", 4),
    ("4.2", "math_l2_subtraction", "Stage 4 L02: Arithmetic — Subtraction", 4),
    ("4.3", "math_l3_multiplication", "Stage 4 L03: Arithmetic — Multiplication", 4),
    ("4.4", "math_l4_division", "Stage 4 L04: Arithmetic — Division", 4),
    ("4.5", "math_l5_fraction", "Stage 4 L05: Arithmetic — Fraction", 4),
    ("4.6", "math_l6_ratio", "Stage 4 L06: Arithmetic — Ratio", 4),
    ("4.7", "math_l7_decimal", "Stage 4 L07: Arithmetic — Decimal", 4),
    ("5", "logic", "Stage 5: Computational Logic (rules, conditions)", 5),
    ("6", "spatial", "Stage 6: Spatial Reasoning (shapes, geometry)", 6),
    ("7", "mm_image", "Stage 7: Multimodal Image ID & CFM Generation", 7),
    ("8", "mm_audio", "Stage 8: Multimodal Audio ID & CFM Generation", 8),
    ("9", "mm_video", "Stage 9: Multimodal Video ID & CFM Generation", 9),
    ("10", "multilingual_core", "Stage 10: Multilingual Core (EN, TL, ES, FR, JA, ZH)", 10),
    ("11", "multilingual_global", "Stage 11: Global 12-Lang Internet (EN, ZH, ES, KO, JA, FIL, RU, FR, DE, AR, TH, HI)", 11),
    ("12", "cross_modal_cfm", "Stage 12: Cross-Modal Text-to-CFM Alignment (T2I, I2I, T2A, T2V, I2V)", 12),
    ("13", "drama_director", "Stage 13: AI Drama Shot-List, Continuity & DTW Audio-Sync", 13),
    ("14", "vae_latent_bridge", "Stage 14: CPU-Trainable 2D Causal VAE + Latent CFM Bridge", 14),
    ("15", "real_image_prep", "Stage 15: 64x64 Causal VAE + CFG Norm-Clamp + Channel-Wise I2I Ref Conditioning", 15),
    ("16", "real_image_cfm", "Stage 16: Real-Image Caption-to-Latent64 CFM + I2I Refiner", 16),
    ("17", "transparent_image_cfm", "Stage 17: Alpha-Composited Transparent-PNG HR-VAE + Latent64 CFM", 17),
    ("18", "solid_3d_cfm", "Stage 18: Shaded 3D Solid-Shape HR-VAE + Latent64 CFM", 18),
    ("19", "combine_group_cfm", "Stage 19: Combined Multi-Style 2D/3D HR-VAE + Latent64 CFM", 19),
    ("20", "native_96_cfm", "Stage 20: Native 96x96 HR-VAE + 576-Token Latent CFM (Batched CFG)", 20),
    ("21", "native_128_cfm", "Stage 21: Native 128x128 HR-VAE + 1024-Token Multi-Scale Spatial CFM (Batched CFG)", 21),
    ("22", "native_256_cfm", "Stage 22: Native 256x256 8x Hybrid HR-VAE (16ch L3-Fit) + 256-Token FiLM CFM (Partial CFG)", 22),
    ("23", "native_384_cfm", "Stage 23: Native 384x384 8x Hybrid HR-VAE (16ch L3-Fit) + 3x3-Patchified 256-Token FiLM CFM", 23),
    ("24", "native_512_cfm", "Stage 24: Native 512x512 8x Hybrid HR-VAE (16ch L3-Fit) + 4x4-Patchified 256-Token FiLM CFM (Latent-Sobel)", 24),
    ("25", "native_768_cfm", "Stage 25: Native 768x768 8x Hybrid HR-VAE (16ch L3-Fit) + 4x4-Patchified 576-Token FiLM CFM (Latent-Sobel)", 25),
]

UNIT_BY_CODE: Dict[str, Tuple[str, str, str, int]] = {u[0]: u for u in CURRICULUM_UNITS}
UNIT_BY_KEY: Dict[str, Tuple[str, str, str, int]] = {u[1]: u for u in CURRICULUM_UNITS}
MULTIMODAL_UNIT_MODALITY: Dict[str, str] = {
    "mm_image": "image",
    "mm_audio": "audio",
    "mm_video": "video",
}


def resolve_target_units(stage_arg: str) -> List[Tuple[str, str, str, int]]:
    s = stage_arg.strip().lower()
    if s == "all":
        return list(CURRICULUM_UNITS)
    if s == "mm":
        return [u for u in CURRICULUM_UNITS if u[3] in {7, 8, 9}]
    if s == "ml":
        return [u for u in CURRICULUM_UNITS if u[3] == 10]
    if s in UNIT_BY_CODE:
        return [UNIT_BY_CODE[s]]
    if s in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22"}:
        major = int(s)
        return [u for u in CURRICULUM_UNITS if u[3] == major]
    raise ValueError(
        f"Invalid --stage '{stage_arg}'. Use 1..20, 3.5, 4.1..4.7, 'mm', 'ml', or 'all'."
    )


def detect_hardware_profile() -> Dict[str, Any]:
    os_name = platform.system()
    machine_raw = (platform.machine() or "").strip()
    machine = machine_raw.lower()
    logical_cpus = os.cpu_count() or 1

    if machine in {"x86_64", "amd64", "x64", "i386", "i686", "x86"}:
        arch_family = "x86"
    elif any(k in machine for k in ("arm", "aarch64")):
        arch_family = "arm"
    elif "riscv" in machine:
        arch_family = "risc"
    else:
        arch_family = "other"

    return {
        "os": os_name,
        "os_release": platform.release(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "machine": machine_raw,
        "arch_family": arch_family,
        "logical_threads": logical_cpus,
        "processor": platform.processor() or machine_raw,
    }


def enforce_architecture_policy(mode: str, hw: Dict[str, Any]) -> None:
    arch_family = hw["arch_family"]
    if mode in {"train_open_weights", "train_curriculum", "refine_96", "refine_128", "refine_256", "refine_384", "refine_512", "refine_768", "train_vae256", "check_vae256", "train_vae384", "check_vae384", "train_vae512", "check_vae512", "train_vae768", "check_vae768"} and arch_family != "x86":
        raise PermissionError(
            f"[ARCH POLICY BLOCKED] Mode '{mode}' is not permitted on '{hw['machine']}' "
            f"(family: {arch_family.upper()}). On 2020-class RISC/ARM processors, finished "
            f"Gutenberg StemDNA models can only be run for inference/evaluation (--mode eval or --mode infer)."
        )


def configure_cpu_runtime(num_threads: Optional[int] = None) -> int:
    threads = num_threads if num_threads and num_threads > 0 else _DEFAULT_THREADS
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(2, threads // 2)))
    except RuntimeError:
        pass
    return threads


def ensure_workspace_dirs(base_dir: Path) -> Dict[str, Path]:
    base = base_dir.resolve()
    dirs = {
        "base": base,
        "datasets": base / "datasets",
        "models": base / "models",
        "evaluations": base / "evaluations",
        "reports": base / "reports",
        "generated": base / "generated_samples",
        "drama": base / "drama_episodes",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


# ---------------------------------------------------------------------------
# 1. Gutenberg StemDNA 5-Layer Unified Core (Juan Carlo Sagre, Apache-2.0)
# ---------------------------------------------------------------------------

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
OFFSET = 16
PROMPT_SEQ_LEN = 36
FULL_SEQ_LEN = 42


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


def absmean_ternary_ste(w: torch.Tensor) -> torch.Tensor:
    scale = w.abs().mean().clamp(min=1e-5)
    w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
    return w + (w_q - w).detach()


def absmax_int8_ste(x: torch.Tensor) -> torch.Tensor:
    q_max = 127.0
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = torch.clamp(torch.round(x * (q_max / scale)), -q_max, q_max) * (scale / q_max)
    return x + (x_q - x).detach()


def apply_rope(x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    """Offset-aware Rotary Positional Embedding on (B, H, T, D) without extra parameters."""
    _, _, t, d = x.shape
    half = d // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / float(half)))
    pos = torch.arange(pos_offset, pos_offset + t, device=x.device, dtype=x.dtype)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos().view(1, 1, t, half)
    sin = freqs.sin().view(1, 1, t, half)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < d:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class CLoRAModule(nn.Module):
    """Single modular C-LoRA block: Delta W = B @ R @ A."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 12,
        stage_key: str = "stage",
        stage_tag: str = "init",
        prior_A: Optional[torch.Tensor] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.rank = rank
        self.stage_key = stage_key
        self.stage_tag = stage_tag
        self.dropout = float(dropout)

        A_init = torch.empty(rank, in_features)
        nn.init.orthogonal_(A_init)
        if prior_A is not None and prior_A.numel() > 0:
            with torch.no_grad():
                p = l2norm(prior_A, dim=-1)
                proj = A_init @ p.t()
                A_orth = A_init - proj @ p
                if A_orth.norm() > 1e-4:
                    A_init = l2norm(A_orth, dim=-1)

        self.A = nn.Parameter(A_init)
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        self.R = nn.Parameter(torch.eye(rank) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.A)
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        h = F.linear(h, self.R)
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return F.linear(h, self.B)

    def freeze(self) -> None:
        self.A.requires_grad = False
        self.B.requires_grad = False
        self.R.requires_grad = False


class StageEmbedDelta(nn.Module):
    """Lightweight low-rank residual token embedding adapter per stage/unit."""

    def __init__(self, vocab_size: int, d_model: int, rank: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, rank)
        nn.init.normal_(self.embed.weight, std=0.05)
        self.proj = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.embed(token_ids))

    def freeze(self) -> None:
        self.embed.weight.requires_grad = False
        self.proj.weight.requires_grad = False


class TextCondAdapter(nn.Module):
    """Post-backbone conditioning adapter using hashed lowercased char n-grams + base embedding."""

    def __init__(self, d_model: int, n_buckets: int = 2048, ngram_dim: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_buckets = n_buckets
        self.ngram_dim = ngram_dim
        self.ngram_emb = nn.Embedding(n_buckets, ngram_dim)
        nn.init.normal_(self.ngram_emb.weight, std=0.05)
        self.mlp = nn.Sequential(
            nn.Linear(d_model + ngram_dim, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def _ngram_features(self, token_ids: torch.Tensor) -> torch.Tensor:
        b, seq_len = token_ids.shape
        device = token_ids.device
        # Lowercase ASCII A-Z (65..90 -> 97..122) on UTF-8 byte tokens (offset by 4 for special IDs)
        # Note: PAD_ID=0, BOS_ID=1, EOS_ID=2, UNK_ID=3; byte b -> b + 4
        t = token_ids.long()
        valid = (t >= 4)
        raw_b = (t - 4).clamp(min=0)
        is_upper = valid & (raw_b >= 65) & (raw_b <= 90)
        low_t = torch.where(is_upper, t + 32, t)

        feats = torch.zeros((b, self.ngram_dim), device=device, dtype=self.ngram_emb.weight.dtype)
        counts = torch.zeros((b, 1), device=device, dtype=self.ngram_emb.weight.dtype)

        # Unigrams
        h1 = (low_t * 1315423911) % self.n_buckets
        e1 = self.ngram_emb(h1) * valid.unsqueeze(-1).to(feats.dtype)
        feats = feats + e1.sum(dim=1)
        counts = counts + valid.sum(dim=1, keepdim=True).to(feats.dtype)

        # Bigrams, trigrams, 4-grams
        for n_g, mult1, mult2, mult3 in ((2, 2654435761, 2246822519, 0), (3, 2654435761, 2246822519, 3266489917), (4, 2654435761, 2246822519, 3266489917)):
            if seq_len >= n_g:
                m_g = valid[:, : seq_len - n_g + 1]
                h_g = low_t[:, : seq_len - n_g + 1] * mult1 + low_t[:, 1 : seq_len - n_g + 2] * mult2
                if n_g >= 3:
                    h_g = h_g + low_t[:, 2 : seq_len - n_g + 3] * mult3
                if n_g >= 4:
                    h_g = h_g + low_t[:, 3 : seq_len - n_g + 4] * 668265263
                m_g = m_g & valid[:, n_g - 1 :]
                h_g = (h_g % self.n_buckets).long()
                e_g = self.ngram_emb(h_g) * m_g.unsqueeze(-1).to(feats.dtype)
                feats = feats + e_g.sum(dim=1)
                counts = counts + m_g.sum(dim=1, keepdim=True).to(feats.dtype)

        return feats / counts.clamp(min=1.0)

    def forward(self, base_emb: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        ng = self._ngram_features(token_ids)
        delta = self.mlp(torch.cat([base_emb, ng], dim=-1))
        return F.normalize(base_emb + self.alpha * delta, dim=-1)


class BitLinear158(nn.Module):
    """1.58-bit base linear layer with stage-routed frozen + active C-LoRA blocks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quantize: bool = True,
        lora_rank: int = 0,
        lora_subspaces: int = 4,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quantize = quantize
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.norm = RMSNorm(in_features)

        self.frozen_adapters = nn.ModuleList()
        self.active_adapter: Optional[CLoRAModule] = None
        self.routed_stage_key: Optional[str] = None

    def set_routed_stage(self, stage_key: Optional[str]) -> None:
        self.routed_stage_key = stage_key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        if self.quantize:
            w = absmean_ternary_ste(self.weight)
            x_q = absmax_int8_ste(x_norm)
            out = F.linear(x_q, w)
        else:
            out = F.linear(x_norm, self.weight)

        for mod in self.frozen_adapters:
            if self.routed_stage_key is None or mod.stage_key == self.routed_stage_key:
                out = out + mod(x_norm)

        if self.active_adapter is not None:
            if self.routed_stage_key is None or self.active_adapter.stage_key == self.routed_stage_key:
                out = out + self.active_adapter(x_norm)
        return out

    def expand_modular_adapter(self, rank: int, stage_key: str, stage_tag: str, dropout: float = 0.1) -> None:
        if self.active_adapter is not None:
            self.active_adapter.freeze()
            self.frozen_adapters.append(self.active_adapter)
            self.active_adapter = None

        same_unit_frozen = [m.A.detach() for m in self.frozen_adapters if m.stage_key == stage_key]
        prior_A = (
            torch.cat(same_unit_frozen, dim=0)
            if len(same_unit_frozen) > 0
            else None
        )
        self.active_adapter = CLoRAModule(
            self.in_features,
            self.out_features,
            rank=rank,
            stage_key=stage_key,
            stage_tag=stage_tag,
            prior_A=prior_A,
            dropout=dropout,
        ).to(self.weight.device)

    def freeze_active_adapter(self) -> None:
        if self.active_adapter is not None:
            self.active_adapter.freeze()
            self.frozen_adapters.append(self.active_adapter)
            self.active_adapter = None

    def orthogonality_loss(self) -> torch.Tensor:
        if self.active_adapter is None or len(self.frozen_adapters) == 0:
            return self.weight.new_zeros(())
        active_key = self.active_adapter.stage_key
        same_unit_frozen = [m.A.detach() for m in self.frozen_adapters if m.stage_key == active_key]
        if len(same_unit_frozen) == 0:
            return self.weight.new_zeros(())
        prior_A = torch.cat(same_unit_frozen, dim=0)
        cross = self.active_adapter.A @ prior_A.t()
        return (cross * cross).sum()


@dataclass
class StemState:
    conv_state: Optional[torch.Tensor] = None
    assoc_state: Optional[torch.Tensor] = None
    kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    kv_pos: int = 0


class KVCachelessRetrievalBlock(nn.Module):
    """
    Attention DNA (Layers 1, 3, 5):
      - Keeps: Exact token-to-token retrieval (RoPE Q @ K^T) + gated output + BitLinear FFN.
      - Strips out: Persistent KV Cache (stateless per-window retrieval, K/V discarded after pass).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_mult: int = 3,
        quantize: bool = True,
        lora_rank: int = 0,
        lora_subspaces: int = 4,
        kv_window: int = 7,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.kv_window = max(2, int(kv_window))
        self.use_vsa_binding: bool = False
        self.vsa_alpha = nn.Parameter(torch.zeros(()))
        self.vsa_alpha.requires_grad = False
        self.last_vsa_decorr: Optional[torch.Tensor] = None

        self.q_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.k_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.v_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.gate_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.out_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)

        d_ffn = d_model * ffn_mult
        self.ffn_in = BitLinear158(d_model, d_ffn, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.ffn_out = BitLinear158(d_ffn, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)

    def forward(self, x: torch.Tensor, state: Optional[StemState] = None) -> Tuple[torch.Tensor, StemState]:
        b, t, d = x.shape
        q_raw = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k_raw = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_vsa_binding:
            # Zero-initialized VSA Slot-Content Binding: starts at 0.0 (identity),
            # then smoothly learns role-filler binding with decorrelation loss.
            alpha = torch.tanh(self.vsa_alpha)
            v_eff = v + alpha * (v * torch.tanh(k_raw))
            q_n = l2norm(q_raw, dim=-1)
            v_n = l2norm(v, dim=-1)
            self.last_vsa_decorr = (q_n * v_n).sum(dim=-1).pow(2).mean()
        else:
            v_eff = v
            self.last_vsa_decorr = None

        pos_offset = state.kv_pos if (state is not None and state.kv_cache is not None) else 0
        q = apply_rope(q_raw, pos_offset=pos_offset)
        k_new = apply_rope(k_raw, pos_offset=pos_offset)

        if state is not None and state.kv_cache is not None:
            k_prev, v_prev = state.kv_cache
            k_all = torch.cat([k_prev, k_new], dim=2)
            v_all = torch.cat([v_prev, v_eff], dim=2)
            t_prev = k_prev.size(2)
        else:
            k_all = k_new
            v_all = v_eff
            t_prev = 0

        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Query i (0..t-1) can attend to all cached keys (0..t_prev-1) + causal current keys (..t_prev+i)
        causal_mask = torch.triu(
            torch.ones(t, t_prev + t, device=x.device, dtype=torch.bool), diagonal=t_prev + 1
        )
        scores = scores.masked_fill(causal_mask.view(1, 1, t, t_prev + t), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(b, t, d)

        out_gate = F.silu(self.gate_proj(x))
        x = x + self.out_proj(y * out_gate)
        x = x + self.ffn_out(F.relu(self.ffn_in(x)).pow(2))

        # 90%-capped (10% sliding-window) KV Cache: strictly O(1) memory retention
        k_keep = k_all[:, :, -self.kv_window:].detach()
        v_keep = v_all[:, :, -self.kv_window:].detach()
        return x, StemState(
            conv_state=None,
            assoc_state=None,
            kv_cache=(k_keep, v_keep),
            kv_pos=pos_offset + t,
        )


class DecayFreeSurpriseSSMBlock(nn.Module):
    """
    SSM DNA (Layers 2, 4):
      - Keeps: O(1) linear sequence processing, causal conv1d, compact fixed-size associative state S.
      - Strips out: Blind exponential decay / forgetfulness. Baseline retention is 1.0 (decay-free);
        updates are governed strictly by prediction-error surprise (err = v_t - S @ k_t).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        d_conv: int = 4,
        ffn_mult: int = 3,
        quantize: bool = True,
        lora_rank: int = 0,
        lora_subspaces: int = 4,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.d_conv = d_conv

        self.q_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.k_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.v_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)

        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=d_conv,
            groups=d_model,
            padding=d_conv - 1,
            bias=False,
        )

        self.beta_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.gate_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.surprise_scale = nn.Parameter(torch.ones(num_heads) * 0.5)

        self.head_norm = RMSNorm(self.head_dim)
        self.out_proj = BitLinear158(d_model, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)

        d_ffn = d_model * ffn_mult
        self.ffn_in = BitLinear158(d_model, d_ffn, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)
        self.ffn_out = BitLinear158(d_ffn, d_model, quantize=quantize, lora_rank=lora_rank, lora_subspaces=lora_subspaces)

    def forward(self, x: torch.Tensor, state: Optional[StemState] = None) -> Tuple[torch.Tensor, StemState]:
        b, t, d = x.shape
        residual = x

        x_conv_in = x.transpose(1, 2)
        if state is not None and state.conv_state is not None:
            x_cat = torch.cat([state.conv_state, x_conv_in], dim=-1)
            new_conv_state = x_cat[:, :, -(self.d_conv - 1):].detach()
            x_conv = F.conv1d(x_cat, self.conv1d.weight, groups=self.d_model)[..., :t]
        else:
            x_conv = self.conv1d(x_conv_in)[..., :t]
            pad_len = max(0, (self.d_conv - 1) - t)
            tail = x_conv_in[:, :, -(self.d_conv - 1):]
            if pad_len > 0:
                tail = F.pad(tail, (pad_len, 0))
            new_conv_state = tail.detach()

        x_mix = F.silu(x_conv.transpose(1, 2))
        q = l2norm(self.q_proj(x_mix).view(b, t, self.num_heads, self.head_dim), dim=-1) / math.sqrt(self.head_dim)
        k = l2norm(self.k_proj(x_mix).view(b, t, self.num_heads, self.head_dim), dim=-1)
        v = self.v_proj(x_mix).view(b, t, self.num_heads, self.head_dim)

        beta = torch.sigmoid(self.beta_proj(x_mix)).view(b, t, self.num_heads, self.head_dim)
        out_gate = F.silu(self.gate_proj(x_mix)).view(b, t, self.num_heads, self.head_dim)

        S = (
            state.assoc_state.clone()
            if (state is not None and state.assoc_state is not None)
            else x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
        )
        outs: List[torch.Tensor] = []
        s_scale = F.softplus(self.surprise_scale).view(1, self.num_heads, 1)

        for step in range(t):
            k_t, q_t, v_t = k[:, step], q[:, step], v[:, step]
            b_t = beta[:, step]

            # Decay-free associative delta update: unrelated directions in S stay untouched (retention = 1.0)
            kv_pred = torch.einsum("bhij,bhj->bhi", S, k_t)
            err = v_t - kv_pred
            surprise = torch.tanh(err.pow(2).mean(dim=-1, keepdim=True) * s_scale)
            delta = err * b_t * (1.0 + surprise)
            S = S + torch.einsum("bhi,bhj->bhij", delta, k_t)
            s_norm = S.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            S = torch.where(s_norm > 16.0, S * (16.0 / s_norm), S)
            outs.append(torch.einsum("bhij,bhj->bhi", S, q_t))

        y = self.head_norm(torch.stack(outs, dim=1)) * out_gate
        x = residual + self.out_proj(y.reshape(b, t, d))
        x = x + self.ffn_out(F.relu(self.ffn_in(x)).pow(2))
        return x, StemState(conv_state=new_conv_state, assoc_state=S.detach())


class MultimodalStem(nn.Module):
    def __init__(
        self,
        d_model: int,
        vocab_size: int = 2048,
        image_channels: int = 3,
        patch_size: int = 16,
        audio_bins: int = 40,
        video_tubelet_t: int = 2,
    ):
        super().__init__()
        self.modality_embed = nn.Embedding(4, d_model)
        self.text_embed = nn.Embedding(vocab_size, d_model)
        self.image_proj = nn.Conv2d(image_channels, d_model, kernel_size=patch_size, stride=patch_size, bias=False)
        self.audio_proj = nn.Linear(audio_bins, d_model, bias=False)
        self.video_proj = nn.Conv3d(
            image_channels,
            d_model,
            kernel_size=(video_tubelet_t, patch_size, patch_size),
            stride=(video_tubelet_t, patch_size, patch_size),
            bias=False,
        )

        self.img_pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.aud_pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.vid_pos_embed = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)

    def encode_text(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.text_embed(token_ids) + self.modality_embed.weight[0].view(1, 1, -1)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        x = self.image_proj(images).flatten(2).transpose(1, 2)
        n = x.size(1)
        return x + self.img_pos_embed[:, :n, :] + self.modality_embed.weight[1].view(1, 1, -1)

    def encode_audio(self, spectrograms: torch.Tensor) -> torch.Tensor:
        x = self.audio_proj(spectrograms)
        n = x.size(1)
        return x + self.aud_pos_embed[:, :n, :] + self.modality_embed.weight[2].view(1, 1, -1)

    def encode_video(self, videos: torch.Tensor) -> torch.Tensor:
        x = self.video_proj(videos).flatten(2).transpose(1, 2)
        n = x.size(1)
        return x + self.vid_pos_embed[:, :n, :] + self.modality_embed.weight[3].view(1, 1, -1)


@dataclass
class StemDNAConfig:
    d_model: int = 128
    n_layers: int = 7
    layer_pattern: str = "attn,ssm,attn,ssm,attn,ssm,attn"
    num_heads: int = 4
    vocab_size: int = 2048
    num_classes: int = 8
    patch_size: int = 16
    audio_bins: int = 40
    quantize: bool = True
    lora_rank: int = 0
    lora_subspaces: int = 4
    kv_cache_ratio: float = 0.10
    max_context_len: int = 64
    vae_latent_dim: int = 16


class CFMVelocityHead(nn.Module):
    """
    Lightweight Conditional Flow Matching (L_CFM) velocity head for
    continuous patch / spectrogram / tubelet generation with SynthID-style
    deterministic provenance watermark hook.
    """

    def __init__(
        self,
        d_model: int,
        out_dim: int,
        max_tokens: int = 16,
        in_dim: Optional[int] = None,
        use_spatial_cross: bool = False,
        use_multiscale_spatial: bool = False,
        latent_patch: int = 1,
        hidden_dim: Optional[int] = None,
        lightweight_mlp: bool = False,
    ):
        super().__init__()
        h_dim = int(hidden_dim) if hidden_dim is not None else d_model
        self.d_model = d_model
        self.h_dim = h_dim
        self.raw_out_dim = out_dim
        self.latent_patch = max(1, int(latent_patch))
        p_mult = self.latent_patch * self.latent_patch
        self.out_dim = out_dim * p_mult
        self.in_dim = (in_dim if in_dim is not None else out_dim) * p_mult
        self.max_tokens = max_tokens
        self.use_spatial_cross = use_spatial_cross
        self.use_multiscale_spatial = use_multiscale_spatial
        self.spatial_ch = 24 if use_multiscale_spatial else 16
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, h_dim))
        if h_dim != d_model:
            self.c_proj = nn.Linear(d_model, h_dim, bias=False)
        if use_spatial_cross:
            self.cond_mlp = nn.Sequential(
                nn.Linear(d_model, h_dim * 2, bias=False),
                nn.SiLU(),
                nn.Linear(h_dim * 2, h_dim, bias=False),
            )
            self.cond_spatial = nn.Linear(h_dim, max_tokens * self.spatial_ch, bias=False)
            self.spatial_gate = nn.Linear(self.spatial_ch, h_dim, bias=False)
            self.token_mix = nn.Conv2d(h_dim, h_dim, kernel_size=3, padding=1, groups=4, bias=False)
            self.mix_norm = RMSNorm(h_dim)
            if self.latent_patch >= 2:
                self.token_pw1 = nn.Conv2d(h_dim, h_dim, kernel_size=1, bias=False)
            if use_multiscale_spatial:
                self.film_mod = nn.Linear(h_dim, h_dim * 2, bias=False)
                self.token_mix2 = nn.Conv2d(h_dim, h_dim, kernel_size=3, padding=2, dilation=2, groups=4, bias=False)
                self.mix_norm2 = RMSNorm(h_dim)
                if self.latent_patch >= 2:
                    self.token_pw2 = nn.Conv2d(h_dim, h_dim, kernel_size=1, bias=False)
        self.x_proj = nn.Linear(self.in_dim, h_dim, bias=False)
        self.t_proj = nn.Sequential(
            nn.Linear(2, h_dim, bias=False),
            nn.SiLU(),
            nn.Linear(h_dim, h_dim, bias=False),
        )
        if self.latent_patch >= 2:
            if lightweight_mlp:
                self.net = nn.Sequential(
                    RMSNorm(h_dim),
                    nn.Linear(h_dim, h_dim * 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(h_dim * 2, self.out_dim, bias=False),
                )
            else:
                self.net = nn.Sequential(
                    RMSNorm(h_dim),
                    nn.Linear(h_dim, h_dim * 3, bias=False),
                    nn.SiLU(),
                    nn.Linear(h_dim * 3, h_dim * 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(h_dim * 2, self.out_dim, bias=False),
                )
            self.x_skip = nn.Linear(self.in_dim, self.out_dim, bias=False)
        else:
            self.net = nn.Sequential(
                RMSNorm(h_dim),
                nn.Linear(h_dim, h_dim * 2, bias=False),
                nn.SiLU(),
                nn.Linear(h_dim * 2, self.out_dim, bias=False),
            )

    def _patchify_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        p = getattr(self, "latent_patch", 1)
        if p <= 1:
            return x, x.size(1)
        b, n, d = x.shape
        side = int(round(math.sqrt(n)))
        assert side * side == n and side % p == 0, f"Cannot patchify n={n} by p={p}"
        pside = side // p
        x2d = x.view(b, side, side, d)
        x_p = x2d.view(b, pside, p, pside, p, d).permute(0, 1, 3, 2, 4, 5).contiguous()
        return x_p.view(b, pside * pside, d * p * p), side

    def _unpatchify_tokens(self, x_p: torch.Tensor, orig_side: int) -> torch.Tensor:
        p = getattr(self, "latent_patch", 1)
        if p <= 1:
            return x_p
        b, np_tok, dp = x_p.shape
        pside = orig_side // p
        d = dp // (p * p)
        x2d = x_p.view(b, pside, pside, p, p, d).permute(0, 1, 3, 2, 4, 5).contiguous()
        return x2d.view(b, orig_side * orig_side, d)

    def forward(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, ref_cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x_t_p, orig_side = self._patchify_tokens(x_t)
        if self.in_dim > self.out_dim:
            if ref_cond is not None:
                ref_in, _ = self._patchify_tokens(ref_cond)
            else:
                ref_in = torch.zeros(
                    x_t_p.size(0), x_t_p.size(1), self.in_dim - self.out_dim, device=x_t.device, dtype=x_t.dtype
                )
            x_in = torch.cat([x_t_p, ref_in], dim=-1)
        else:
            x_in = x_t_p
        ang = t * (2.0 * math.pi)
        t_feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        t_emb = self.t_proj(t_feat).unsqueeze(1)
        c_emb = cond.unsqueeze(1) if cond.dim() == 2 else cond
        if hasattr(self, "c_proj"):
            c_emb = self.c_proj(c_emb)
        n_tok = x_t_p.size(1)
        p_emb = self.pos_embed[:, :n_tok, :]
        h = self.x_proj(x_in) + t_emb + c_emb + p_emb
        if self.use_spatial_cross:
            c_vec = cond if cond.dim() == 2 else cond.mean(dim=1)
            c_amp = self.cond_mlp(c_vec)
            s_ch = getattr(self, "spatial_ch", 16)
            sc = self.cond_spatial(c_amp).view(c_vec.size(0), self.max_tokens, s_ch)[:, :n_tok, :]
            h = h + self.spatial_gate(F.silu(sc))
            side = int(round(math.sqrt(n_tok)))
            if side * side == n_tok:
                h_2d = h.transpose(1, 2).contiguous().view(h.size(0), h.size(2), side, side)
                if getattr(self, "use_multiscale_spatial", False) and hasattr(self, "film_mod"):
                    f_scale, f_shift = self.film_mod(c_amp + t_emb.squeeze(1)).chunk(2, dim=-1)
                    h_2d = h_2d * (1.0 + 0.25 * torch.tanh(f_scale).unsqueeze(-1).unsqueeze(-1)) + 0.25 * f_shift.unsqueeze(-1).unsqueeze(-1)
                h_mix_2d = self.token_mix(h_2d)
                if hasattr(self, "token_pw1"):
                    h_mix_2d = self.token_pw1(F.silu(h_mix_2d))
                h = h + self.mix_norm(h_mix_2d.flatten(2).transpose(1, 2))
                if getattr(self, "use_multiscale_spatial", False):
                    h_mix2_2d = self.token_mix2(F.silu(h_2d + h_mix_2d))
                    if hasattr(self, "token_pw2"):
                        h_mix2_2d = self.token_pw2(F.silu(h_mix2_2d))
                    h = h + self.mix_norm2(h_mix2_2d.flatten(2).transpose(1, 2))
        out_p = self.net(h)
        if hasattr(self, "x_skip"):
            out_p = out_p + 0.25 * self.x_skip(x_in)
        return self._unpatchify_tokens(out_p, orig_side)

    def _vel_cfg(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        cfg_scale: float = 1.0,
        ref_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if abs(cfg_scale - 1.0) < 1e-4:
            return self.forward(x, t, cond, ref_cond=ref_cond)
        x_both = torch.cat([x, x], dim=0)
        t_both = torch.cat([t, t], dim=0)
        c_both = torch.cat([cond, torch.zeros_like(cond)], dim=0)
        ref_both = torch.cat([ref_cond, ref_cond], dim=0) if ref_cond is not None else None
        v_cond, v_uncond = self.forward(x_both, t_both, c_both, ref_cond=ref_both).chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_tokens: int,
        steps: int = 12,
        watermark: bool = True,
        solver: str = "heun",
        cfg_scale: float = 1.0,
        latent_clamp: float = 0.0,
        norm_rescale: bool = False,
        ref_cond: Optional[torch.Tensor] = None,
        cfg_cutoff_t: float = 1.0,
    ) -> torch.Tensor:
        b = cond.size(0)
        raw_dim = getattr(self, "raw_out_dim", self.out_dim)
        x = torch.zeros(b, n_tokens, raw_dim, device=cond.device, dtype=cond.dtype)
        n_steps = max(1, steps)
        dt = 1.0 / n_steps
        if solver == "heun":
            for i in range(n_steps):
                t_scalar = i * dt
                t_next_scalar = min(1.0, (i + 1) * dt)
                t_val = torch.full((b, 1), t_scalar, device=cond.device, dtype=cond.dtype)
                t_next = torch.full((b, 1), t_next_scalar, device=cond.device, dtype=cond.dtype)
                eff_cfg1 = cfg_scale if t_scalar < cfg_cutoff_t else 1.0
                eff_cfg2 = cfg_scale if t_next_scalar < cfg_cutoff_t else 1.0
                v1 = self._vel_cfg(x, t_val, cond, cfg_scale=eff_cfg1, ref_cond=ref_cond)
                x_pred = x + dt * v1
                v2 = self._vel_cfg(x_pred, t_next, cond, cfg_scale=eff_cfg2, ref_cond=ref_cond)
                x = x + 0.5 * dt * (v1 + v2)
        else:
            for i in range(n_steps):
                t_val = torch.full((b, 1), (i + 0.5) * dt, device=cond.device, dtype=cond.dtype)
                v = self._vel_cfg(x, t_val, cond, cfg_scale=cfg_scale, ref_cond=ref_cond)
                x = x + dt * v
        if norm_rescale:
            cur_std = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
            scale = torch.where(cur_std > 1.15, 1.0 / cur_std, torch.ones_like(cur_std))
            x = x * scale
        if latent_clamp > 0.0:
            x = x.clamp(-latent_clamp, latent_clamp)
        if watermark:
            idx = torch.arange(raw_dim, device=cond.device, dtype=cond.dtype)
            sig = 0.015 * torch.sin(idx * 0.73 + 0.5).view(1, 1, -1)
            x = x + sig
        return x





class CausalConv2dBlock(nn.Module):
    """Lightweight CPU-friendly 2D residual conv block (causal top/left or symmetric padding)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, symmetric_pad: bool = False):
        super().__init__()
        self.stride = stride
        self.symmetric_pad = symmetric_pad
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=0, bias=False)
        self.norm1 = nn.GroupNorm(min(4, out_ch), out_ch)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=0, bias=False)
        self.norm2 = nn.GroupNorm(min(4, out_ch), out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.symmetric_pad:
            h = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
            h = self.act(self.norm1(self.conv1(h)))
            h = F.pad(h, (1, 1, 1, 1), mode="constant", value=0.0)
            h = self.norm2(self.conv2(h))
        else:
            h = F.pad(x, (2, 0, 2, 0), mode="replicate")
            h = self.act(self.norm1(self.conv1(h)))
            h = F.pad(h, (2, 0, 2, 0), mode="replicate")
            h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class CompactCausalVAE2D(nn.Module):
    """
    CPU-Trainable 2D Causal VAE:
      Compresses (B, 3, 32, 32) -> (B, latent_dim, 4, 4) [8x8 spatial compression, 16 latent tokens].
      Equipped with KL bottleneck and lightweight bilinear+conv decoder for CPU training & generation.
    """

    def __init__(self, latent_dim: int = 16, base_ch: int = 24, symmetric_pad: bool = False):
        super().__init__()
        self.latent_dim = latent_dim
        self.register_buffer("latent_mean", torch.zeros(1, latent_dim, 1, 1))
        self.register_buffer("latent_std", torch.ones(1, latent_dim, 1, 1))
        self.enc1 = CausalConv2dBlock(3, base_ch, stride=2, symmetric_pad=symmetric_pad)
        self.enc2 = CausalConv2dBlock(base_ch, base_ch * 2, stride=2, symmetric_pad=symmetric_pad)
        self.enc3 = CausalConv2dBlock(base_ch * 2, base_ch * 2, stride=2, symmetric_pad=symmetric_pad)
        self.to_mu = nn.Conv2d(base_ch * 2, latent_dim, kernel_size=1)
        self.to_logvar = nn.Conv2d(base_ch * 2, latent_dim, kernel_size=1)

        self.from_latent = nn.Conv2d(latent_dim, base_ch * 2, kernel_size=1)
        self.dec3 = CausalConv2dBlock(base_ch * 2, base_ch * 2, stride=1, symmetric_pad=symmetric_pad)
        self.dec2 = CausalConv2dBlock(base_ch * 2, base_ch, stride=1, symmetric_pad=symmetric_pad)
        self.dec1 = CausalConv2dBlock(base_ch, base_ch, stride=1, symmetric_pad=symmetric_pad)
        self.to_rgb = nn.Conv2d(base_ch, 3, kernel_size=1)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc3(self.enc2(self.enc1(x)))
        mu = self.to_mu(h)
        logvar = self.to_logvar(h).clamp(-6.0, 4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def normalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_mean) / self.latent_std.clamp(min=1e-4)

    def unnormalize_latent(self, z_norm: torch.Tensor) -> torch.Tensor:
        if z_norm.dim() == 3:
            b, n, d = z_norm.shape
            side = int(round(math.sqrt(n)))
            z_norm = z_norm.transpose(1, 2).contiguous().view(b, d, side, side)
        return z_norm * self.latent_std.clamp(min=1e-4) + self.latent_mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, latent_dim, 4, 4) or (B, 16, latent_dim)
        if z.dim() == 3:
            b, n, d = z.shape
            side = int(round(math.sqrt(n)))
            z = z.transpose(1, 2).contiguous().view(b, d, side, side)
        h = self.from_latent(z)
        h = self.dec3(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = self.dec2(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        h = self.dec1(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        return torch.sigmoid(self.to_rgb(h))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, z, mu, logvar



class AlphaGatedDecoderHead(nn.Module):
    """
    Stage 21+ HR-VAE final projection:
      Splits final decoder features into RGB texture + dedicated foreground alpha mask,
      composited over bg_value (1.0) so 3D textures cannot bleed/peel into the background.
    """

    def __init__(self, in_channels: int, img_channels: int = 3, bg_value: float = 1.0):
        super().__init__()
        self.bg_value = bg_value
        self.proj = nn.Conv2d(in_channels, img_channels + 1, kernel_size=3, padding=1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.proj(h)
        rgb = torch.sigmoid(raw[:, :-1])
        alpha = torch.sigmoid(raw[:, -1:])
        out = alpha * rgb + (1.0 - alpha) * self.bg_value
        return out, alpha, rgb


class EdgeAndAlphaLoss(nn.Module):
    """
    CPU-friendly Sobel edge-aware L1 + soft/hard foreground alpha mask loss.
    Preserves crisp 1-2px transparent wireframes while keeping 3D drop shadows attached.
    """

    def __init__(self, edge_weight: float = 1.2, alpha_weight: float = 1.5):
        super().__init__()
        self.edge_weight = edge_weight
        self.alpha_weight = alpha_weight
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
        self.register_buffer("kx", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("ky", sobel_y.view(1, 1, 3, 3))

    def _sobel_mag(self, img: torch.Tensor) -> torch.Tensor:
        gray = img.mean(dim=1, keepdim=True) if img.size(1) > 1 else img
        gx = F.conv2d(gray, self.kx.to(img.dtype), padding=1)
        gy = F.conv2d(gray, self.ky.to(img.dtype), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(
        self,
        pred_out: torch.Tensor,
        pred_alpha: torch.Tensor,
        target_img: torch.Tensor,
        target_alpha: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_edge = F.l1_loss(self._sobel_mag(pred_out), self._sobel_mag(target_img))
        if target_alpha is None:
            gray_tgt = target_img.mean(dim=1, keepdim=True)
            min_rgb = target_img.amin(dim=1, keepdim=True)
            soft_mask = (1.0 - min_rgb).clamp(0.0, 1.0)
            hard_mask = ((1.0 - gray_tgt) > 0.08).float()
            edge_boost = (self._sobel_mag(target_img) > 0.14).float()
            target_alpha = torch.maximum(0.35 * soft_mask + 0.65 * hard_mask, edge_boost * ((1.0 - gray_tgt) > 0.04).float())
        loss_alpha = F.binary_cross_entropy(pred_alpha.clamp(1e-4, 1.0 - 1e-4), target_alpha)
        total = self.edge_weight * loss_edge + self.alpha_weight * loss_alpha
        return total, {"edge": float(loss_edge.item()), "alpha": float(loss_alpha.item())}


class CompactPixelShuffleVAE64(nn.Module):
    """
    High-Resolution VAE supporting 4x or 8x spatial compression and either
    PixelShuffle(2) or CPU-friendly Hybrid Bilinear (inner) + Nearest (final) upsampling.
    """

    def __init__(
        self,
        latent_dim: int = 16,
        base_ch: int = 24,
        use_alpha_head: bool = False,
        use_hybrid_upsample: bool = False,
        downsample_factor: int = 4,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_alpha_head = use_alpha_head
        self.use_hybrid_upsample = use_hybrid_upsample
        self.downsample_factor = downsample_factor
        self.register_buffer("latent_mean", torch.zeros(1, latent_dim, 1, 1))
        self.register_buffer("latent_std", torch.ones(1, latent_dim, 1, 1))

        self.enc1 = CausalConv2dBlock(3, base_ch, stride=2, symmetric_pad=True)          # 128 -> 64
        self.enc2 = CausalConv2dBlock(base_ch, base_ch * 2, stride=2, symmetric_pad=True)  # 64 -> 32
        if downsample_factor == 8:
            self.enc3 = CausalConv2dBlock(base_ch * 2, base_ch * 2, stride=2, symmetric_pad=True)  # 32 -> 16
        self.enc_mid = CausalConv2dBlock(base_ch * 2, base_ch * 2, stride=1, symmetric_pad=True)
        self.to_mu = nn.Conv2d(base_ch * 2, latent_dim, kernel_size=1)
        self.to_logvar = nn.Conv2d(base_ch * 2, latent_dim, kernel_size=1)

        self.from_latent = nn.Conv2d(latent_dim, base_ch * 2, kernel_size=1)
        self.dec_mid = CausalConv2dBlock(base_ch * 2, base_ch * 2, stride=1, symmetric_pad=True)

        if use_hybrid_upsample:
            if downsample_factor == 8:
                self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
                self.up3_conv = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=3, padding=1, bias=False)
                self.dec3 = CausalConv2dBlock(base_ch * 2, base_ch * 2, stride=1, symmetric_pad=True)
            self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.up2_conv = nn.Conv2d(base_ch * 2, base_ch, kernel_size=3, padding=1, bias=False)
            self.dec2 = CausalConv2dBlock(base_ch, base_ch, stride=1, symmetric_pad=True)
            self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
            self.up1_conv = nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False)
            self.dec1 = CausalConv2dBlock(base_ch, base_ch, stride=1, symmetric_pad=True)
        else:
            self.up2_conv = nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, padding=1, bias=False)
            self.ps2 = nn.PixelShuffle(2)
            self.dec2 = CausalConv2dBlock(base_ch, base_ch, stride=1, symmetric_pad=True)
            self.up1_conv = nn.Conv2d(base_ch, base_ch * 4, kernel_size=3, padding=1, bias=False)
            self.ps1 = nn.PixelShuffle(2)
            self.dec1 = CausalConv2dBlock(base_ch, base_ch, stride=1, symmetric_pad=True)

        if use_alpha_head:
            self.alpha_head = AlphaGatedDecoderHead(base_ch, img_channels=3, bg_value=1.0)
        else:
            self.to_rgb = nn.Conv2d(base_ch, 3, kernel_size=1)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc2(self.enc1(x))
        if getattr(self, "downsample_factor", 4) == 8 and hasattr(self, "enc3"):
            h = self.enc3(h)
        h = self.enc_mid(h)
        mu = self.to_mu(h)
        logvar = self.to_logvar(h).clamp(-6.0, 4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def normalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_mean) / self.latent_std.clamp(min=1e-4)

    def unnormalize_latent(self, z_norm: torch.Tensor) -> torch.Tensor:
        if z_norm.dim() == 3:
            b, n, d = z_norm.shape
            side = int(round(math.sqrt(n)))
            z_norm = z_norm.transpose(1, 2).contiguous().view(b, d, side, side)
        return z_norm * self.latent_std.clamp(min=1e-4) + self.latent_mean

    def decode_with_alpha(self, z: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if z.dim() == 3:
            b, n, d = z.shape
            side = int(round(math.sqrt(n)))
            z = z.transpose(1, 2).contiguous().view(b, d, side, side)
        h = self.dec_mid(self.from_latent(z))
        if getattr(self, "use_hybrid_upsample", False):
            if getattr(self, "downsample_factor", 4) == 8 and hasattr(self, "up3"):
                h = self.dec3(self.up3_conv(self.up3(h)))
            h = self.dec2(self.up2_conv(self.up2(h)))
            h = self.dec1(self.up1_conv(self.up1(h)))
        else:
            h = self.dec2(self.ps2(self.up2_conv(h)))
            h = self.dec1(self.ps1(self.up1_conv(h)))
        if getattr(self, "use_alpha_head", False):
            return self.alpha_head(h)
        rgb = torch.sigmoid(self.to_rgb(h))
        return rgb, None, rgb

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.decode_with_alpha(z)
        return out

    def forward_with_alpha(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon, alpha, rgb = self.decode_with_alpha(z)
        return recon, alpha, rgb, z, mu, logvar

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, z, mu, logvar


class FactorizedSlotReadout(nn.Module):
    """
    Stage-routed Factorized Slot-Content Readout for Compositional Generalization:
      - Unbinds 3 content-addressed slots from backbone hidden states:
          Slot 0 (z_a): minuend / total (0..14)
          Slot 1 (z_b): subtrahend / known addend (0..7)
          Slot 2 (z_op): template / operator role (sub vs inv_add)
      - Computes relational composition [z_a - z_b, z_a * z_b, z_op] -> d_model embedding.
      - Provides auxiliary operand heads (a, b, op) to enforce structural alignment.
    """

    def __init__(self, d_model: int, max_a: int = 15, max_b: int = 8):
        super().__init__()
        self.d_model = d_model
        self.slot_queries = nn.Parameter(torch.randn(3, d_model) * 0.02)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.rel_proj = nn.Linear(d_model * 3, d_model, bias=False)
        self.rel_norm = RMSNorm(d_model)

        self.head_a = nn.Linear(d_model, max_a, bias=False)
        self.head_b = nn.Linear(d_model, max_b, bias=False)
        self.head_op = nn.Linear(d_model, 2, bias=False)

    def forward(
        self, hidden: torch.Tensor, token_ids: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        b, t, d = hidden.shape
        k = l2norm(self.k_proj(hidden), dim=-1)  # (B, T, D)
        v = self.v_proj(hidden)  # (B, T, D)
        q = l2norm(self.slot_queries, dim=-1).unsqueeze(0).expand(b, -1, -1)  # (B, 3, D)

        scores = torch.matmul(q, k.transpose(1, 2)) * 8.0  # (B, 3, T) sharp cosine temperature for L2-normalized q/k
        valid_mask = (token_ids != PAD_ID).unsqueeze(1)  # (B, 1, T)
        scores = scores.masked_fill(~valid_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)  # (B, 3, T)
        slots = torch.matmul(attn, v)  # (B, 3, D)

        z_a, z_b, z_op = slots[:, 0], slots[:, 1], slots[:, 2]
        rel = torch.cat([z_a - z_b, z_a * z_b, z_op], dim=-1)
        emb = l2norm(self.rel_norm(self.rel_proj(rel)), dim=-1)

        return {
            "embedding": emb,
            "logits_a": self.head_a(l2norm(z_a, dim=-1)),
            "logits_b": self.head_b(l2norm(z_b, dim=-1)),
            "logits_op": self.head_op(l2norm(z_op, dim=-1)),
            "slot_energy": slots.pow(2).mean(),
        }

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = False


SLOT_CONTENT_UNITS = {"comp_gen", "math_l2_subtraction"}


def parse_comp_operands(prompt: str) -> Optional[Tuple[int, int, int]]:
    s = " ".join(prompt.strip().split())
    if s.startswith("S4 L2 SUB "):
        # S4 L2 SUB {a} - {b} =
        parts = s[len("S4 L2 SUB "):].split()
        if len(parts) >= 4 and parts[1] == "-":
            try:
                return int(parts[0]), int(parts[2]), 0
            except ValueError:
                return None
        return None
    if not s.startswith("S3.5 COMP "):
        return None
    rest = s[len("S3.5 COMP "):]
    if rest.startswith("inv "):
        # S3.5 COMP inv {b} + ? = {a}
        parts = rest.split()
        if len(parts) >= 6:
            try:
                return int(parts[5]), int(parts[1]), 1
            except ValueError:
                return None
    else:
        # S3.5 COMP {a} - {b} =
        parts = rest.split()
        if len(parts) >= 4 and parts[1] == "-":
            try:
                return int(parts[0]), int(parts[2]), 0
            except ValueError:
                return None
    return None


class GutenbergStemDNA(nn.Module):
    def __init__(self, config: StemDNAConfig):
        super().__init__()
        self.config = config
        self.stem = MultimodalStem(
            d_model=config.d_model,
            vocab_size=config.vocab_size,
            patch_size=config.patch_size,
            audio_bins=config.audio_bins,
        )
        pattern = [p.strip().lower() for p in config.layer_pattern.split(",") if p.strip()]
        if len(pattern) != config.n_layers:
            raise ValueError(f"layer_pattern length ({len(pattern)}) must match n_layers ({config.n_layers})")

        blocks: List[nn.Module] = []
        for ltype in pattern:
            if ltype == "attn":
                kv_win = max(4, math.ceil(config.max_context_len * config.kv_cache_ratio))
                blocks.append(
                    KVCachelessRetrievalBlock(
                        d_model=config.d_model,
                        num_heads=config.num_heads,
                        quantize=config.quantize,
                        lora_rank=config.lora_rank,
                        lora_subspaces=config.lora_subspaces,
                        kv_window=kv_win,
                    )
                )
            elif ltype == "ssm":
                blocks.append(
                    DecayFreeSurpriseSSMBlock(
                        d_model=config.d_model,
                        num_heads=config.num_heads,
                        quantize=config.quantize,
                        lora_rank=config.lora_rank,
                        lora_subspaces=config.lora_subspaces,
                    )
                )
            else:
                raise ValueError(f"Unknown layer type '{ltype}' in layer_pattern")

        self.layers = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(config.d_model)
        self.id_proj = BitLinear158(
            config.d_model,
            config.d_model,
            quantize=config.quantize,
            lora_rank=config.lora_rank,
            lora_subspaces=config.lora_subspaces,
        )
        self.id_classifier = nn.Linear(config.d_model, config.num_classes, bias=False)
        self.stage_id_heads = nn.ModuleDict()
        self.stage_embed_deltas = nn.ModuleDict()
        self.stage_cond_adapters = nn.ModuleDict()
        self.stage_slot_readouts = nn.ModuleDict()
        self.stage_pooling: Dict[str, str] = {}
        self.stage_active_layers: Dict[str, int] = {}

        self.text_gen_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.image_gen_head = nn.Linear(config.d_model, 3 * config.patch_size * config.patch_size, bias=False)
        self.audio_gen_head = nn.Linear(config.d_model, config.audio_bins, bias=False)
        self.video_gen_head = nn.Linear(config.d_model, 3 * 2 * config.patch_size * config.patch_size, bias=False)

        self.cfm_image_head = CFMVelocityHead(config.d_model, 3 * config.patch_size * config.patch_size)
        self.cfm_audio_head = CFMVelocityHead(config.d_model, config.audio_bins)
        self.cfm_video_head = CFMVelocityHead(config.d_model, 3 * 2 * config.patch_size * config.patch_size)
        self.vae_2d = CompactCausalVAE2D(latent_dim=config.vae_latent_dim, base_ch=24)
        self.cfm_latent_head = CFMVelocityHead(config.d_model, config.vae_latent_dim, max_tokens=16)
        self.vae_2d_64 = CompactCausalVAE2D(latent_dim=config.vae_latent_dim, base_ch=24, symmetric_pad=True)
        self.cfm_latent_64_head = CFMVelocityHead(
            config.d_model, config.vae_latent_dim, max_tokens=64, in_dim=config.vae_latent_dim * 2, use_spatial_cross=True
        )
        self.vae_2d_64_hr = CompactPixelShuffleVAE64(latent_dim=config.vae_latent_dim, base_ch=24)
        self.cfm_latent_64_hr_head = CFMVelocityHead(
            config.d_model, config.vae_latent_dim, max_tokens=256, in_dim=config.vae_latent_dim * 2, use_spatial_cross=True
        )
        self.vae_2d_96_hr = CompactPixelShuffleVAE64(latent_dim=config.vae_latent_dim, base_ch=24)
        self.cfm_latent_96_hr_head = CFMVelocityHead(
            config.d_model, config.vae_latent_dim, max_tokens=576, in_dim=config.vae_latent_dim * 2, use_spatial_cross=True
        )
        self.vae_2d_128_hr = CompactPixelShuffleVAE64(
            latent_dim=config.vae_latent_dim, base_ch=32, use_alpha_head=True, use_hybrid_upsample=True, downsample_factor=4
        )
        self.cfm_latent_128_hr_head = CFMVelocityHead(
            config.d_model, config.vae_latent_dim, max_tokens=256, in_dim=config.vae_latent_dim * 2,
            use_spatial_cross=True, use_multiscale_spatial=True, latent_patch=2
        )
        self.vae_2d_256_hr = HRVAE256(
            img_channels=3, latent_dim=32, ch_256=16, ch_128=32, ch_64=48, ch_32=48, norm_groups=8, use_alpha_head=True
        )
        self.cfm_latent_256_hr_head = CFMVelocityHead(
            config.d_model, 32, max_tokens=256, in_dim=32 * 2,
            use_spatial_cross=True, use_multiscale_spatial=True, latent_patch=2
        )
        self.vae_2d_384_hr = HRVAE256(
            img_channels=3, latent_dim=32, ch_256=16, ch_128=32, ch_64=48, ch_32=48, norm_groups=8, use_alpha_head=True
        )
        self.cfm_latent_384_hr_head = CFMVelocityHead(
            config.d_model, 32, max_tokens=256, in_dim=32 * 2,
            use_spatial_cross=True, use_multiscale_spatial=True, latent_patch=3
        )
        self.vae_2d_512_hr = HRVAE256(
            img_channels=3, latent_dim=32, ch_256=16, ch_128=32, ch_64=48, ch_32=48, norm_groups=8, use_alpha_head=True
        )
        self.cfm_latent_512_hr_head = CFMVelocityHead(
            config.d_model, 32, max_tokens=256, in_dim=32 * 2,
            use_spatial_cross=True, use_multiscale_spatial=True, latent_patch=4
        )
        self.vae_2d_768_hr = HRVAE256(
            img_channels=3, latent_dim=32, ch_256=16, ch_128=32, ch_64=48, ch_32=48, norm_groups=8, use_alpha_head=True
        )
        self.cfm_latent_768_hr_head = CFMVelocityHead(
            config.d_model, 32, max_tokens=2304, in_dim=32 * 2,
            use_spatial_cross=True, use_multiscale_spatial=True, latent_patch=2,
            hidden_dim=256, lightweight_mlp=True,
        )

    def ensure_stage_head(
        self, stage_key: str, pooling_mode: str = "content_eq", warm_start_from: Optional[str] = None
    ) -> nn.Linear:
        if stage_key not in self.stage_id_heads:
            head = nn.Linear(self.config.d_model, self.config.num_classes, bias=False)
            with torch.no_grad():
                if warm_start_from is not None and warm_start_from in self.stage_id_heads:
                    head.weight.copy_(self.stage_id_heads[warm_start_from].weight)
                else:
                    head.weight.copy_(self.id_classifier.weight)
            self.stage_id_heads[stage_key] = head
        if stage_key not in self.stage_pooling:
            self.stage_pooling[stage_key] = pooling_mode
        return self.stage_id_heads[stage_key]

    def ensure_stage_cond_adapter(self, stage_key: str) -> TextCondAdapter:
        if stage_key not in self.stage_cond_adapters:
            ad = TextCondAdapter(self.config.d_model).to(self.stem.text_embed.weight.device)
            self.stage_cond_adapters[stage_key] = ad
        return self.stage_cond_adapters[stage_key]

    def encode_cfm_text_cond(self, token_ids: torch.Tensor, stage_key: Optional[str] = None) -> torch.Tensor:
        emb = self.identify("text", token_ids, stage_key=stage_key)["embedding"]
        if stage_key is not None and stage_key in self.stage_cond_adapters:
            emb = self.stage_cond_adapters[stage_key](emb, token_ids)
        return emb

    def ensure_stage_embed_delta(
        self, stage_key: str, rank: int = 8, warm_start_from: Optional[str] = None
    ) -> StageEmbedDelta:
        if stage_key not in self.stage_embed_deltas:
            delta = StageEmbedDelta(self.config.vocab_size, self.config.d_model, rank=rank).to(
                self.stem.text_embed.weight.device
            )
            if warm_start_from is not None and warm_start_from in self.stage_embed_deltas:
                with torch.no_grad():
                    src_delta = self.stage_embed_deltas[warm_start_from]
                    delta.embed.weight.copy_(src_delta.embed.weight)
                    delta.proj.weight.copy_(src_delta.proj.weight)
            self.stage_embed_deltas[stage_key] = delta
        return self.stage_embed_deltas[stage_key]

    def ensure_stage_slot_readout(
        self, stage_key: str, warm_start_from: Optional[str] = None
    ) -> FactorizedSlotReadout:
        if stage_key not in self.stage_slot_readouts:
            ro = FactorizedSlotReadout(self.config.d_model).to(
                self.stem.text_embed.weight.device
            )
            if warm_start_from is not None and warm_start_from in self.stage_slot_readouts:
                with torch.no_grad():
                    ro.load_state_dict(self.stage_slot_readouts[warm_start_from].state_dict())
            self.stage_slot_readouts[stage_key] = ro
        return self.stage_slot_readouts[stage_key]

    def set_routed_stage(self, stage_key: Optional[str]) -> None:
        vsa_active = stage_key is not None and (
            stage_key == "comp_gen" or (stage_key.startswith("math_") and stage_key != "math_l1_addition")
        )
        for module in self.modules():
            if isinstance(module, BitLinear158):
                module.set_routed_stage(stage_key)
            elif isinstance(module, KVCachelessRetrievalBlock):
                module.use_vsa_binding = vsa_active

    def _encode_modality(self, modality: str, x: torch.Tensor, stage_key: Optional[str] = None) -> torch.Tensor:
        if modality == "text":
            tok = self.stem.encode_text(x)
            if stage_key is not None and stage_key in self.stage_embed_deltas:
                tok = tok + self.stage_embed_deltas[stage_key](x)
            return tok
        if modality == "image":
            return self.stem.encode_image(x)
        if modality == "audio":
            return self.stem.encode_audio(x)
        if modality == "video":
            return self.stem.encode_video(x)
        raise ValueError(f"Unsupported modality: {modality}")

    def forward_backbone(
        self,
        tokens: torch.Tensor,
        states: Optional[List[StemState]] = None,
        max_layers: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[StemState]]:
        new_states: List[StemState] = []
        h = tokens
        limit = len(self.layers) if max_layers is None else min(len(self.layers), max_layers)
        for idx in range(limit):
            layer = self.layers[idx]
            layer_state = states[idx] if states is not None else None
            h, next_state = layer(h, layer_state)
            new_states.append(next_state)
        return self.final_norm(h), new_states

    def identify(
        self, modality: str, x: torch.Tensor, stage_key: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        self.set_routed_stage(stage_key)
        tokens = self._encode_modality(modality, x, stage_key=stage_key)
        n_active = self.stage_active_layers.get(stage_key, self.config.n_layers) if stage_key is not None else self.config.n_layers
        hidden, _ = self.forward_backbone(tokens, max_layers=n_active)
        if modality == "text":
            pool_mode = self.stage_pooling.get(stage_key, "content_eq") if stage_key is not None else "content_eq"
            if pool_mode == "slot_content" and stage_key is not None and stage_key in self.stage_slot_readouts:
                slot_out = self.stage_slot_readouts[stage_key](hidden, x)
                emb = slot_out["embedding"]
                head = (
                    self.stage_id_heads[stage_key]
                    if stage_key in self.stage_id_heads
                    else self.id_classifier
                )
                logits = head(emb)
                return {
                    "embedding": emb,
                    "logits": logits,
                    "repr_energy": slot_out["slot_energy"],
                    "logits_a": slot_out["logits_a"],
                    "logits_b": slot_out["logits_b"],
                    "logits_op": slot_out["logits_op"],
                }
            if pool_mode == "mean":
                mask = (x != PAD_ID).unsqueeze(-1).to(hidden.dtype)
                denom = mask.sum(dim=1).clamp(min=1.0)
                pooled = (hidden * mask).sum(dim=1) / denom
            elif pool_mode == "mean_last":
                c_mask = ((x != PAD_ID) & (x != BOS_ID) & (x != EOS_ID)).unsqueeze(-1).to(hidden.dtype)
                mean_h = (hidden * c_mask).sum(dim=1) / c_mask.sum(dim=1).clamp(min=1.0)
                non_pad_counts = (x != PAD_ID).long().sum(dim=1).clamp(min=2)
                last_idx = non_pad_counts - 2
                batch_idx = torch.arange(hidden.size(0), device=hidden.device)
                last_h = hidden[batch_idx, last_idx]
                pooled = 0.5 * mean_h + 0.5 * last_h
            elif pool_mode == "content_eq":
                non_pad_counts = (x != PAD_ID).long().sum(dim=1).clamp(min=2)
                eq_idx = non_pad_counts - 2
                batch_idx = torch.arange(hidden.size(0), device=hidden.device)
                last_h = hidden[batch_idx, eq_idx]
                c_mask = ((x != PAD_ID) & (x != BOS_ID) & (x != EOS_ID)).unsqueeze(-1).to(hidden.dtype)
                mean_h = (hidden * c_mask).sum(dim=1) / c_mask.sum(dim=1).clamp(min=1.0)
                pooled = last_h + 0.5 * mean_h
            else:
                non_pad_counts = (x != PAD_ID).long().sum(dim=1).clamp(min=1)
                last_idx = non_pad_counts - 1
                batch_idx = torch.arange(hidden.size(0), device=hidden.device)
                pooled = hidden[batch_idx, last_idx]
        else:
            pooled = 0.5 * hidden.mean(dim=1) + 0.5 * hidden[:, -1, :]

        if modality == "text" and (stage_key is None or self.stage_pooling.get(stage_key, "content_eq") in {"content_eq", "mean_last"}):
            emb = l2norm(pooled + self.id_proj(pooled), dim=-1)
        else:
            emb = l2norm(self.id_proj(pooled), dim=-1)
        head = (
            self.stage_id_heads[stage_key]
            if stage_key is not None and stage_key in self.stage_id_heads
            else self.id_classifier
        )
        logits = head(emb)
        repr_energy = pooled.pow(2).mean()
        return {"embedding": emb, "logits": logits, "repr_energy": repr_energy}

    def generate_step(
        self,
        modality: str,
        x: torch.Tensor,
        states: Optional[List[StemState]] = None,
        stage_key: Optional[str] = None,
    ) -> Tuple[torch.Tensor, List[StemState]]:
        self.set_routed_stage(stage_key)
        tokens = self._encode_modality(modality, x, stage_key=stage_key)
        n_active = self.stage_active_layers.get(stage_key, self.config.n_layers) if stage_key is not None else self.config.n_layers
        hidden, new_states = self.forward_backbone(tokens, states=states, max_layers=n_active)
        if modality == "text":
            return self.text_gen_head(hidden), new_states
        if modality == "image":
            return self.image_gen_head(hidden), new_states
        if modality == "audio":
            return self.audio_gen_head(hidden), new_states
        if modality == "video":
            return self.video_gen_head(hidden), new_states
        raise ValueError(f"Unsupported modality: {modality}")

    def expand_for_stage(
        self,
        stage_key: str,
        rank: int = 16,
        stage_tag: str = "init",
        allow_text_embed: bool = False,
        allow_embed_delta: bool = True,
        freeze_stage_head: bool = False,
        pooling_mode: str = "content_eq",
        dropout: float = 0.1,
        warm_start_from: Optional[str] = None,
    ) -> None:
        for param in self.parameters():
            param.requires_grad = False

        num_blocks = 0
        total_rank = 0
        vsa_trainable = stage_key == "comp_gen" or (stage_key.startswith("math_") and stage_key != "math_l1_addition")
        for module in self.modules():
            if isinstance(module, BitLinear158):
                module.expand_modular_adapter(
                    rank=rank, stage_key=stage_key, stage_tag=stage_tag, dropout=dropout
                )
                num_blocks = len(module.frozen_adapters) + (1 if module.active_adapter else 0)
                total_rank = sum(a.rank for a in module.frozen_adapters) + (
                    module.active_adapter.rank if module.active_adapter else 0
                )
            elif isinstance(module, KVCachelessRetrievalBlock):
                module.vsa_alpha.requires_grad = vsa_trainable

        if allow_text_embed:
            self.stem.text_embed.weight.requires_grad = True
            self.text_gen_head.weight.requires_grad = True

        mm_mod = MULTIMODAL_UNIT_MODALITY.get(stage_key)
        if mm_mod == "image":
            self.stem.image_proj.weight.requires_grad = True
            self.stem.img_pos_embed.requires_grad = True
            self.stem.modality_embed.weight.requires_grad = True
            self.image_gen_head.weight.requires_grad = True
            for p in self.cfm_image_head.parameters():
                p.requires_grad = True
        elif mm_mod == "audio":
            self.stem.audio_proj.weight.requires_grad = True
            self.stem.aud_pos_embed.requires_grad = True
            self.stem.modality_embed.weight.requires_grad = True
            self.audio_gen_head.weight.requires_grad = True
            for p in self.cfm_audio_head.parameters():
                p.requires_grad = True
        elif mm_mod == "video":
            self.stem.video_proj.weight.requires_grad = True
            self.stem.vid_pos_embed.requires_grad = True
            self.stem.modality_embed.weight.requires_grad = True
            self.video_gen_head.weight.requires_grad = True
            for p in self.cfm_video_head.parameters():
                p.requires_grad = True

        if stage_key == "drama_director":
            for h in (self.cfm_image_head, self.cfm_audio_head, self.cfm_video_head):
                h.pos_embed.requires_grad = True
        elif stage_key == "vae_latent_bridge":
            for p in self.vae_2d.parameters():
                p.requires_grad = True
            for p in self.cfm_latent_head.parameters():
                p.requires_grad = True
        elif stage_key == "real_image_prep":
            for p in self.vae_2d_64.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_64_head.parameters():
                p.requires_grad = True
        elif stage_key == "native_96_cfm":
            for p in self.vae_2d_96_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_96_hr_head.parameters():
                p.requires_grad = False
        elif stage_key == "native_128_cfm":
            for p in self.vae_2d_128_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_128_hr_head.parameters():
                p.requires_grad = False
        elif stage_key == "native_256_cfm":
            for p in self.vae_2d_256_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_256_hr_head.parameters():
                p.requires_grad = False
        elif stage_key == "native_384_cfm":
            for p in self.vae_2d_384_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_384_hr_head.parameters():
                p.requires_grad = False
        elif stage_key == "native_512_cfm":
            for p in self.vae_2d_512_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_512_hr_head.parameters():
                p.requires_grad = False
        elif stage_key == "native_768_cfm":
            for p in self.vae_2d_768_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_768_hr_head.parameters():
                p.requires_grad = False
        elif stage_key in {"real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"}:
            for p in self.vae_2d_64_hr.parameters():
                p.requires_grad = False
            for p in self.cfm_latent_64_hr_head.parameters():
                p.requires_grad = False

        if allow_embed_delta and mm_mod is None:
            delta = self.ensure_stage_embed_delta(stage_key, warm_start_from=warm_start_from)
            delta.embed.weight.requires_grad = True
            delta.proj.weight.requires_grad = True

        if pooling_mode == "slot_content":
            ro = self.ensure_stage_slot_readout(stage_key, warm_start_from=warm_start_from)
            for p in ro.parameters():
                p.requires_grad = True

        head = self.ensure_stage_head(
            stage_key, pooling_mode=pooling_mode, warm_start_from=warm_start_from
        )
        head.weight.requires_grad = not freeze_stage_head
        if stage_key not in self.stage_active_layers:
            self.stage_active_layers[stage_key] = self.config.n_layers

        self.config.lora_rank = total_rank
        self.config.lora_subspaces = num_blocks

    def combine_and_freeze_stage(self, stage_key: str) -> None:
        for module in self.modules():
            if isinstance(module, BitLinear158):
                module.freeze_active_adapter()
            elif isinstance(module, KVCachelessRetrievalBlock):
                module.vsa_alpha.requires_grad = False
        if stage_key in self.stage_id_heads:
            self.stage_id_heads[stage_key].weight.requires_grad = False
        if stage_key in self.stage_embed_deltas:
            self.stage_embed_deltas[stage_key].freeze()
        if stage_key in self.stage_slot_readouts:
            self.stage_slot_readouts[stage_key].freeze()
        for p in self.stem.parameters():
            p.requires_grad = False
        self.text_gen_head.weight.requires_grad = False
        self.image_gen_head.weight.requires_grad = False
        self.audio_gen_head.weight.requires_grad = False
        self.video_gen_head.weight.requires_grad = False
        for h in (self.cfm_image_head, self.cfm_audio_head, self.cfm_video_head, self.cfm_latent_head, self.cfm_latent_64_head, self.cfm_latent_64_hr_head, self.cfm_latent_96_hr_head, self.cfm_latent_128_hr_head, self.cfm_latent_256_hr_head, self.cfm_latent_384_hr_head, self.cfm_latent_512_hr_head, self.cfm_latent_768_hr_head):
            for p in h.parameters():
                p.requires_grad = False
        for p in self.vae_2d.parameters():
            p.requires_grad = False
        for p in self.vae_2d_64.parameters():
            p.requires_grad = False
        for p in self.vae_2d_64_hr.parameters():
            p.requires_grad = False
        for p in self.vae_2d_96_hr.parameters():
            p.requires_grad = False
        for p in self.vae_2d_128_hr.parameters():
            p.requires_grad = False
        for p in self.vae_2d_256_hr.parameters():
            p.requires_grad = False
        for p in self.vae_2d_384_hr.parameters():
            p.requires_grad = False
        for p in self.vae_2d_512_hr.parameters():
            p.requires_grad = False
        for p in self.vae_2d_768_hr.parameters():
            p.requires_grad = False

    def total_orthogonality_loss(self) -> torch.Tensor:
        loss = next(self.parameters()).new_zeros(())
        for module in self.modules():
            if isinstance(module, BitLinear158):
                loss = loss + module.orthogonality_loss()
        return loss

    def total_vsa_decorr_loss(self) -> torch.Tensor:
        loss = next(self.parameters()).new_zeros(())
        count = 0
        for module in self.modules():
            if isinstance(module, KVCachelessRetrievalBlock) and module.last_vsa_decorr is not None:
                loss = loss + module.last_vsa_decorr
                count += 1
        return loss / max(1, count)


# ---------------------------------------------------------------------------
# 2. Small-Chunk Curriculum Dataset Generator (with 7 Arithmetic Levels)
# ---------------------------------------------------------------------------

def encode_text_chunk(text: str, seq_len: int = FULL_SEQ_LEN, vocab_size: int = 2048) -> List[int]:
    ids = [BOS_ID] + [((ord(ch) & 0xFF) + OFFSET) % vocab_size for ch in text[: seq_len - 2]] + [EOS_ID]
    if len(ids) < seq_len:
        ids.extend([PAD_ID] * (seq_len - len(ids)))
    return ids[:seq_len]


def encode_text_utf8_chunk(text: str, seq_len: int = FULL_SEQ_LEN, vocab_size: int = 2048) -> List[int]:
    """Lossless UTF-8 byte-level encoding supporting Tagalog, Japanese, Chinese, Spanish, French, English, and all Unicode."""
    raw_bytes = list(text.encode("utf-8"))[: max(1, seq_len - 2)]
    ids = [BOS_ID] + [((b + OFFSET) % vocab_size) for b in raw_bytes] + [EOS_ID]
    if len(ids) < seq_len:
        ids.extend([PAD_ID] * (seq_len - len(ids)))
    return ids[:seq_len]


MULTILINGUAL_CONCEPTS: Dict[str, Dict[str, List[str]]] = {
    "en": {
        "shapes": ["point", "horizontal line", "vertical line", "diagonal", "square", "triangle", "cross", "frame"],
        "nums": ["zero", "one", "two", "three", "four", "five", "six", "seven"],
        "tpl": ["LANG=en shape={s} num={n}", "LANG=en identify {s} ({n})"],
    },
    "tl": {
        "shapes": ["tuldok", "pahalang na linya", "patayong linya", "dayagonal", "parisukat", "tatsulok", "krus", "kuwadro"],
        "nums": ["wala", "isa", "dalawa", "tatlo", "apat", "lima", "anim", "pito"],
        "tpl": ["LANG=tl hugis={s} bilang={n}", "LANG=tl tukuyin {s} ({n})"],
    },
    "es": {
        "shapes": ["punto", "línea horizontal", "línea vertical", "diagonal", "cuadrado", "triángulo", "cruz", "marco"],
        "nums": ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete"],
        "tpl": ["LANG=es forma={s} número={n}", "LANG=es identifica {s} ({n})"],
    },
    "fr": {
        "shapes": ["point", "ligne horizontale", "ligne verticale", "diagonale", "carré", "triangle", "croix", "cadre"],
        "nums": ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept"],
        "tpl": ["LANG=fr forme={s} nombre={n}", "LANG=fr identifie {s} ({n})"],
    },
    "ja": {
        "shapes": ["点", "横線", "縦線", "斜線", "正方形", "三角形", "十字", "枠"],
        "nums": ["ゼロ", "一", "二", "三", "四", "五", "六", "七"],
        "tpl": ["LANG=ja 形={s} 数={n}", "LANG=ja {s}を識別 ({n})"],
    },
    "zh": {
        "shapes": ["点", "横线", "竖线", "斜线", "正方形", "三角形", "十字", "框"],
        "nums": ["零", "一", "二", "三", "四", "五", "六", "七"],
        "tpl": ["LANG=zh 形状={s} 数字={n}", "LANG=zh 识别{s} ({n})"],
    },
}

MULTILINGUAL_GLOBAL_CONCEPTS: Dict[str, Dict[str, List[str]]] = {
    "en": {
        "shapes": ["point", "hline", "vline", "diag", "square", "triangle", "cross", "frame"],
        "nums": ["zero", "one", "two", "three", "four", "five", "six", "seven"],
        "tpl": ["L=en {s} {n}", "L=en id {s} ({n})"],
    },
    "zh": {
        "shapes": ["点", "横线", "竖线", "斜线", "正方形", "三角形", "十字", "框"],
        "nums": ["零", "一", "二", "三", "四", "五", "六", "七"],
        "tpl": ["L=zh {s} {n}", "L=zh 识别 {s} ({n})"],
    },
    "es": {
        "shapes": ["punto", "línea h", "línea v", "diagonal", "cuadrado", "triángulo", "cruz", "marco"],
        "nums": ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete"],
        "tpl": ["L=es {s} {n}", "L=es id {s} ({n})"],
    },
    "ko": {
        "shapes": ["점", "가로선", "세로선", "대각선", "사각형", "삼각형", "십자", "틀"],
        "nums": ["영", "일", "이", "삼", "사", "오", "육", "칠"],
        "tpl": ["L=ko {s} {n}", "L=ko 식별 {s} ({n})"],
    },
    "ja": {
        "shapes": ["点", "横線", "縦線", "斜線", "正方形", "三角形", "十字", "枠"],
        "nums": ["ゼロ", "一", "二", "三", "四", "五", "六", "七"],
        "tpl": ["L=ja {s} {n}", "L=ja 識別 {s} ({n})"],
    },
    "fil": {
        "shapes": ["tuldok", "pahalang", "patayo", "dayagonal", "parisukat", "tatsulok", "krus", "kuwadro"],
        "nums": ["wala", "isa", "dalawa", "tatlo", "apat", "lima", "anim", "pito"],
        "tpl": ["L=fil {s} {n}", "L=fil tukoy {s} ({n})"],
    },
    "ru": {
        "shapes": ["точка", "гориз", "верт", "диаг", "квадрат", "треуг", "крест", "рамка"],
        "nums": ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь"],
        "tpl": ["L=ru {s} {n}", "L=ru вид {s} ({n})"],
    },
    "fr": {
        "shapes": ["point", "ligne h", "ligne v", "diagonale", "carré", "triangle", "croix", "cadre"],
        "nums": ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept"],
        "tpl": ["L=fr {s} {n}", "L=fr id {s} ({n})"],
    },
    "de": {
        "shapes": ["Punkt", "Horiz", "Vert", "Diagonale", "Quadrat", "Dreieck", "Kreuz", "Rahmen"],
        "nums": ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben"],
        "tpl": ["L=de {s} {n}", "L=de Form {s} ({n})"],
    },
    "ar": {
        "shapes": ["نقطة", "أفقي", "عمودي", "قطري", "مربع", "مثلث", "صليب", "إطار"],
        "nums": ["صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة"],
        "tpl": ["L=ar {s} {n}", "L=ar شكل {s} ({n})"],
    },
    "th": {
        "shapes": ["จุด", "แนวนอน", "แนวตั้ง", "ทแยง", "สี่เหลี่ยม", "สามเหลี่ยม", "กากบาท", "กรอบ"],
        "nums": ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด"],
        "tpl": ["L=th {s} {n}", "L=th รูป {s} ({n})"],
    },
    "hi": {
        "shapes": ["बिंदु", "क्षैतिज", "लंबवत", "विकर्ण", "वर्ग", "त्रिभुज", "क्रॉस", "फ्रेम"],
        "nums": ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात"],
        "tpl": ["L=hi {s} {n}", "L=hi रूप {s} ({n})"],
    },
}


def render_audio_spectrogram(
    class_id: int, frames: int = 16, bins: int = 40, jitter: float = 0.0, rng: Optional[random.Random] = None
) -> List[List[float]]:
    """Deterministic 8-class harmonic/chirp/pulse spectrogram (T=16, F=40) with optional RealComm channel noise."""
    spec = [[0.0 for _ in range(bins)] for _ in range(frames)]
    base_f = 4 + (class_id * 4) % 28
    slope = (class_id % 3) - 1  # -1 down-chirp, 0 flat, +1 up-chirp
    pulse_mod = 2 if (class_id % 2 == 0) else 3
    for t in range(frames):
        env = 1.0 if (t % pulse_mod != 0 or class_id < 4) else 0.35
        center = max(1, min(bins - 2, base_f + slope * (t // 3)))
        for f in range(bins):
            d1 = abs(f - center)
            d2 = abs(f - min(bins - 1, center + 6))
            val = env * (math.exp(-0.5 * (d1 ** 2)) + 0.55 * math.exp(-0.5 * (d2 ** 2)))
            if jitter > 0.0 and rng is not None:
                val += rng.gauss(0.0, jitter)
            spec[t][f] = round(val, 4)
    return spec


def render_video_clip(
    class_id: int, frames: int = 8, size: int = 32, jitter: float = 0.0, rng: Optional[random.Random] = None
) -> List[List[List[List[float]]]]:
    """Deterministic 8-class spatiotemporal clip (3, T=8, H=32, W=32) with directional motion."""
    clip = [[[[0.0 for _ in range(size)] for _ in range(size)] for _ in range(frames)] for _ in range(3)]
    c_idx = class_id % 3
    mode = class_id % 4
    for t in range(frames):
        shift = (t * 2) % 16
        for y in range(size):
            for x in range(size):
                val = 0.0
                if mode == 0:  # horizontal moving bar
                    if abs(x - (6 + shift)) <= 2 and 6 <= y <= 25:
                        val = 1.0
                elif mode == 1:  # vertical moving bar
                    if abs(y - (6 + shift)) <= 2 and 6 <= x <= 25:
                        val = 1.0
                elif mode == 2:  # expanding/contracting box
                    rad = 3 + (t if class_id < 4 else (7 - t))
                    if max(abs(x - 16), abs(y - 16)) <= rad:
                        val = 1.0
                else:  # diagonal moving dot
                    cx, cy = 6 + shift, 6 + shift
                    if abs(x - cx) <= 2 and abs(y - cy) <= 2:
                        val = 1.0
                if jitter > 0.0 and rng is not None:
                    val += rng.gauss(0.0, jitter)
                clip[c_idx][t][y][x] = round(val, 4)
                if class_id >= 4:
                    clip[(c_idx + 1) % 3][t][y][x] = round(0.5 * val, 4)
    return clip


def patchify_image_batch(imgs: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    # (B, 3, H, W) -> (B, N_patches, 3*P*P)
    b, c, h, w = imgs.shape
    nh, nw = h // patch_size, w // patch_size
    x = imgs.view(b, c, nh, patch_size, nw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.view(b, nh * nw, c * patch_size * patch_size)


def tubeletify_video_batch(vids: torch.Tensor, t_step: int = 2, patch_size: int = 16) -> torch.Tensor:
    # (B, 3, T, H, W) -> (B, N_tubelets, 3*t_step*P*P)
    b, c, t, h, w = vids.shape
    nt, nh, nw = t // t_step, h // patch_size, w // patch_size
    x = vids.view(b, c, nt, t_step, nh, patch_size, nw, patch_size)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return x.view(b, nt * nh * nw, c * t_step * patch_size * patch_size)


def unpatchify_image_batch(patches: torch.Tensor, patch_size: int = 16, size: int = 32) -> torch.Tensor:
    # (B, N_patches, 3*P*P) -> (B, 3, H, W)
    b = patches.size(0)
    nh = nw = size // patch_size
    x = patches.view(b, nh, nw, 3, patch_size, patch_size)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.view(b, 3, size, size).clamp(0.0, 1.0)


def untubeletify_video_batch(
    tubelets: torch.Tensor, t_step: int = 2, patch_size: int = 16, frames: int = 8, size: int = 32
) -> torch.Tensor:
    # (B, N_tubelets, 3*t_step*P*P) -> (B, 3, T, H, W)
    b = tubelets.size(0)
    nt = frames // t_step
    nh = nw = size // patch_size
    x = tubelets.view(b, nt, nh, nw, 3, t_step, patch_size, patch_size)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return x.view(b, 3, frames, size, size).clamp(0.0, 1.0)


def _deblock_patch_seams_chw(img: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """Smooths 16px patch-grid seams without blurring interior edges."""
    out = img.clone()
    _, h, w = out.shape
    for seam in range(patch_size, h, patch_size):
        if 1 <= seam < h - 1:
            r_prev = out[:, seam - 1, :].clone()
            r_curr = out[:, seam, :].clone()
            out[:, seam - 1, :] = 0.65 * r_prev + 0.35 * r_curr
            out[:, seam, :] = 0.35 * r_prev + 0.65 * r_curr
    for seam in range(patch_size, w, patch_size):
        if 1 <= seam < w - 1:
            c_prev = out[:, :, seam - 1].clone()
            c_curr = out[:, :, seam].clone()
            out[:, :, seam - 1] = 0.65 * c_prev + 0.35 * c_curr
            out[:, :, seam] = 0.35 * c_prev + 0.65 * c_curr
    return out


def _unsharp_mask_chw(img: torch.Tensor, alpha: float = 0.45) -> torch.Tensor:
    """3x3 Gaussian-guided unsharp mask for crisp shape boundaries."""
    kernel = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=img.dtype,
        device=img.device,
    ) / 16.0
    k = kernel.view(1, 1, 3, 3).repeat(img.size(0), 1, 1, 1)
    padded = F.pad(img.unsqueeze(0), (1, 1, 1, 1), mode="replicate")
    blur = F.conv2d(padded, k, groups=img.size(0)).squeeze(0)
    return (img + alpha * (img - blur)).clamp(0.0, 1.0)


def _percentile_contrast_norm(x: torch.Tensor, low_q: float = 0.02, high_q: float = 0.98, gamma: float = 0.88) -> torch.Tensor:
    flat = x.reshape(-1)
    lo = torch.quantile(flat, low_q)
    hi = torch.quantile(flat, high_q)
    if float((hi - lo).item()) > 1e-4:
        x = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    else:
        x = x.clamp(0.0, 1.0)
    if gamma != 1.0:
        x = x.clamp(1e-6, 1.0).pow(gamma)
    return x.clamp(0.0, 1.0)


def dtw_align_spectrogram(
    src_spec: torch.Tensor, target_frames: int
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Dynamic Time Warping (DTW) periodic temporal alignment for multilingual dubbing
    and shot-to-audio synchronization (CPU-native, zero external deps).
    src_spec: (T_src, F) -> returns aligned (target_frames, F) + alignment telemetry.
    """
    t_src, n_bins = src_spec.shape
    t_tgt = max(2, int(target_frames))
    if t_src == t_tgt:
        return src_spec.clone(), {"src_frames": t_src, "tgt_frames": t_tgt, "stretch_ratio": 1.0, "dtw_cost": 0.0}

    # Build normalized temporal energy profile for DTW path cost
    src_e = src_spec.mean(dim=-1)
    idx_grid = torch.linspace(0, t_src - 1, steps=t_tgt)
    lo = idx_grid.floor().long().clamp(0, t_src - 1)
    hi = (lo + 1).clamp(0, t_src - 1)
    frac = (idx_grid - lo.float()).unsqueeze(-1)
    lin_spec = (1.0 - frac) * src_spec[lo] + frac * src_spec[hi]

    # Compute DTW distance matrix between src_e and resampled energy
    tgt_e = lin_spec.mean(dim=-1)
    dp = torch.full((t_tgt + 1, t_src + 1), float("inf"))
    dp[0, 0] = 0.0
    for i in range(1, t_tgt + 1):
        for j in range(1, t_src + 1):
            cost = float(abs(tgt_e[i - 1] - src_e[j - 1]).item())
            dp[i, j] = cost + min(dp[i - 1, j].item(), dp[i, j - 1].item(), dp[i - 1, j - 1].item())

    # Backtrack optimal warp path
    i, j = t_tgt, t_src
    path: Dict[int, List[int]] = {}
    while i > 0 and j > 0:
        path.setdefault(i - 1, []).append(j - 1)
        choices = [
            (dp[i - 1, j - 1].item(), i - 1, j - 1),
            (dp[i - 1, j].item(), i - 1, j),
            (dp[i, j - 1].item(), i, j - 1),
        ]
        _, i, j = min(choices, key=lambda x: x[0])
    aligned = torch.zeros(t_tgt, n_bins, dtype=src_spec.dtype)
    for ti in range(t_tgt):
        js = path.get(ti, [min(t_src - 1, int(round(ti * (t_src - 1) / max(1, t_tgt - 1))))])
        aligned[ti] = src_spec[js].mean(dim=0)

    return aligned, {
        "src_frames": t_src,
        "tgt_frames": t_tgt,
        "stretch_ratio": round(t_tgt / max(1, t_src), 3),
        "dtw_cost": round(float(dp[t_tgt, t_src].item()) / t_tgt, 4),
    }


def refine_image_tensor(
    img_chw: torch.Tensor, patch_size: int = 16, sharpen_alpha: float = 0.45, gamma: float = 0.88
) -> torch.Tensor:
    x = _deblock_patch_seams_chw(img_chw, patch_size=patch_size)
    x = _percentile_contrast_norm(x, low_q=0.02, high_q=0.98, gamma=gamma)
    x = _unsharp_mask_chw(x, alpha=sharpen_alpha)
    return x


def _edge_preserving_smooth_chw(img_chw: torch.Tensor, sigma_r: float = 0.08) -> torch.Tensor:
    """Lightweight 3x3 CPU-native bilateral-style filter to smooth latent grain on 3D faces while keeping edges crisp."""
    c, h, w = img_chw.shape
    pad = F.pad(img_chw.unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0]
    acc = torch.zeros_like(img_chw)
    w_sum = torch.zeros((1, h, w), device=img_chw.device, dtype=img_chw.dtype)
    inv_2s2 = 1.0 / (2.0 * sigma_r * sigma_r)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb = pad[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            diff2 = (nb - img_chw).pow(2).mean(dim=0, keepdim=True)
            wt = torch.exp(-diff2 * inv_2s2)
            acc = acc + wt * nb
            w_sum = w_sum + wt
    return (acc / w_sum.clamp(min=1e-6)).clamp(0.0, 1.0)


def _smooth_3d_edges_only_chw(
    img_chw: torch.Tensor, grad_thresh: float = 0.032, blend: float = 0.70, rim_radius: int = 6, sigma_r: float = 0.075
) -> torch.Tensor:
    """7x7 foreground-only bilateral smoothing on the 6px inner rim band, keeping outer anti-aliased edges and smooth interiors intact."""
    x = img_chw.clamp(0.0, 1.0)
    c, h, w = x.shape
    lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
    dx = F.pad(torch.abs(x[:, :, 1:] - x[:, :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(x[:, 1:, :] - x[:, :-1, :]), (0, 0, 0, 1))
    grad = torch.maximum(dx, dy).amax(dim=0, keepdim=True)
    edge_mask = (grad > grad_thresh).float()
    r_rim = max(1, int(rim_radius))
    rim_mask = F.max_pool2d(edge_mask.unsqueeze(0), kernel_size=2 * r_rim + 1, stride=1, padding=r_rim).squeeze(0)
    # Restrict smoothing strictly to the foreground (lum < 0.92) so it never blurs across the white background edge
    fg_rim = rim_mask * (lum < 0.92).to(x.dtype)
    r = 3  # 7x7 spatial neighborhood
    pad = F.pad(x.unsqueeze(0), (r, r, r, r), mode="replicate")[0]
    acc = torch.zeros_like(x)
    w_sum = torch.zeros((1, h, w), device=x.device, dtype=x.dtype)
    inv_2s2 = 1.0 / (2.0 * sigma_r * sigma_r)
    inv_2sp2 = 1.0 / (2.0 * (1.8 * 1.8))
    for dy_i in range(-r, r + 1):
        for dx_i in range(-r, r + 1):
            sp_wt = math.exp(-(dx_i * dx_i + dy_i * dy_i) * inv_2sp2)
            nb = pad[:, r + dy_i : r + dy_i + h, r + dx_i : r + dx_i + w]
            diff2 = (nb - x).pow(2).mean(dim=0, keepdim=True)
            wt = sp_wt * torch.exp(-diff2 * inv_2s2)
            acc = acc + wt * nb
            w_sum = w_sum + wt
    bilat = (acc / w_sum.clamp(min=1e-6)).clamp(0.0, 1.0)
    alpha = blend * fg_rim
    return (x * (1.0 - alpha) + bilat * alpha).clamp(0.0, 1.0)


def refine_line_art_tensor(
    img_chw: torch.Tensor, sharpen_alpha: float = 0.55, upscale_factor: int = 1
) -> torch.Tensor:
    """Wireframe-safe line-art refiner: preserves faint 0.94-0.98 back-face arcs without unsharp-mask halos or contrast clipping."""
    x = img_chw.clamp(0.0, 1.0)
    if upscale_factor > 1:
        x = F.interpolate(
            x.unsqueeze(0), scale_factor=upscale_factor, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)[0]
    border = torch.cat([x[:, 0, :], x[:, -1, :], x[:, :, 0], x[:, :, -1]], dim=-1)
    bg_med = float(border.median().item())
    bg_chroma = float((border.max(dim=0).values - border.min(dim=0).values).median().item())
    if bg_med > 0.70 and bg_chroma < 0.18:
        lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
        mean_sat = float((x.max(dim=0).values - x.min(dim=0).values).mean().item())
        if mean_sat < 0.16:
            # Clamp neutral line-art to pure grayscale so green/purple decoder fringes vanish
            x = lum.expand_as(x)
        # Gated 3x3 local-minimum bridge strictly on faint broken wireframe neighborhoods (0.72 < min_nb < 0.980)
        min_nb = -F.max_pool2d(-x.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        faint_gap = (lum > 0.72) & (min_nb > 0.72) & (min_nb < 0.980) & (min_nb < (x - 0.03))
        x = torch.where(faint_gap, 0.50 * min_nb + 0.50 * x, x)
        lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
        # Gently darken faint mid-gray wireframe strokes up to 0.980 before background lift (no contrast stretch or unsharp halo)
        stroke_w = ((0.980 - lum) / 0.430).clamp(0.0, 1.0) * (lum > 0.25).to(x.dtype)
        x = (x * (1.0 - 0.42 * stroke_w)).clamp(0.0, 1.0)
        lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
        # Preserve thin back-edges & internal wireframe curves while clearing >0.990 background haze
        x = torch.where(lum > 0.990, torch.ones_like(x), x)
        # Clean residual outer border noise
        m = 4 * max(1, upscale_factor)
        x[:, :m, :] = 1.0
        x[:, -m:, :] = 1.0
        x[:, :, :m] = 1.0
        x[:, :, -m:] = 1.0
    else:
        x = _unsharp_mask_chw(x, alpha=min(0.22, sharpen_alpha))
    return x


def refine_shaded_3d_tensor(
    img_chw: torch.Tensor, sharpen_alpha: float = 0.15, upscale_factor: int = 1
) -> torch.Tensor:
    """Shading-preserving 3D refiner: 7x7 foreground-only bilateral rim smoothing without hard edge clipping."""
    x = img_chw.clamp(0.0, 1.0)
    if upscale_factor > 1:
        x = F.interpolate(
            x.unsqueeze(0), scale_factor=upscale_factor, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)[0]
    is_hi_res = min(x.shape[1], x.shape[2]) >= 384
    if is_hi_res:
        x = _smooth_3d_edges_only_chw(x, grad_thresh=0.032, blend=0.70, rim_radius=6, sigma_r=0.075)
    else:
        x = _unsharp_mask_chw(x, alpha=sharpen_alpha)
    border = torch.cat([x[:, 0, :], x[:, -1, :], x[:, :, 0], x[:, :, -1]], dim=-1)
    bg_med = float(border.median().item())
    bg_chroma = float((border.max(dim=0).values - border.min(dim=0).values).median().item())
    if bg_med > 0.72 and bg_chroma < 0.16:
        lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
        mean_sat = float((x.max(dim=0).values - x.min(dim=0).values).mean().item())
        if mean_sat < 0.12:
            # Neutralize faint green/purple decoder tint while preserving grayscale shading
            x = lum.expand_as(x)
        if not is_hi_res:
            x = torch.where(lum > 0.985, torch.ones_like(x), x)
        x = ((x - 0.50) * 1.02 + 0.50).clamp(0.0, 1.0)
        m = (8 if is_hi_res else 4) * max(1, upscale_factor)
        x[:, :m, :] = 1.0
        x[:, -m:, :] = 1.0
        x[:, :, :m] = 1.0
        x[:, :, -m:] = 1.0
    return x


def refine_adaptive_tensor(
    img_chw: torch.Tensor, sharpen_alpha: float = 0.45, upscale_factor: int = 1
) -> torch.Tensor:
    """Auto-routes between wireframe-safe line-art refiner and crisp 3D refiner per image."""
    x = img_chw.clamp(0.0, 1.0)
    lum = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    mid_frac = float(((lum > 0.15) & (lum < 0.85)).float().mean().item())
    if mid_frac < 0.14:
        return refine_line_art_tensor(x, sharpen_alpha=max(0.55, sharpen_alpha), upscale_factor=upscale_factor)
    return refine_shaded_3d_tensor(x, sharpen_alpha=min(0.06, sharpen_alpha), upscale_factor=upscale_factor)


def refine_video_tensor(
    vid_cthw: torch.Tensor, patch_size: int = 16, sharpen_alpha: float = 0.45, gamma: float = 0.82
) -> torch.Tensor:
    # vid_cthw: (3, T, H, W)
    c, t_len, h, w = vid_cthw.shape
    # 1. Temporal consistency filter across adjacent frames
    if t_len >= 3:
        smoothed = vid_cthw.clone()
        for t in range(t_len):
            t_prev = max(0, t - 1)
            t_next = min(t_len - 1, t + 1)
            smoothed[:, t] = 0.15 * vid_cthw[:, t_prev] + 0.70 * vid_cthw[:, t] + 0.15 * vid_cthw[:, t_next]
    else:
        smoothed = vid_cthw
    # 2. Per-frame patch-seam deblocking
    deblocked = torch.stack([_deblock_patch_seams_chw(smoothed[:, t], patch_size=patch_size) for t in range(t_len)], dim=1)
    # 3. Clip-level percentile contrast normalization + gamma lift
    normed = _percentile_contrast_norm(deblocked, low_q=0.02, high_q=0.98, gamma=gamma)
    # 4. Per-frame unsharp mask
    refined = torch.stack([_unsharp_mask_chw(normed[:, t], alpha=sharpen_alpha) for t in range(t_len)], dim=1)
    return refined


def refine_audio_spectrogram(spec_tf: torch.Tensor) -> torch.Tensor:
    # spec_tf: (T, F)
    x = _percentile_contrast_norm(spec_tf, low_q=0.05, high_q=0.98, gamma=0.95)
    return x


def save_rgb_png(img_chw: torch.Tensor, out_path: Path, scale: int = 4, smooth: bool = False) -> None:
    """Zero-dependency pure-Python PNG writer for (3, H, W) float tensors in [0, 1]."""
    import struct
    import zlib

    t = img_chw.clamp(0.0, 1.0)
    if scale > 1 and smooth:
        t = F.interpolate(t.unsqueeze(0), scale_factor=scale, mode="bicubic", align_corners=False).clamp(0.0, 1.0)[0]
        c, h, w = t.shape
        img = (t * 255.0).byte()
    else:
        c, h, w = t.shape
        img = (t * 255.0).byte()
        if scale > 1:
            img = img.repeat_interleave(scale, dim=1).repeat_interleave(scale, dim=2)
            h *= scale
            w *= scale
    hwc = img.permute(1, 2, 0).contiguous().tolist()
    raw = bytearray()
    for row in hwc:
        raw.append(0)
        for r, g, b in row:
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    out_path.write_bytes(png_bytes)


def save_spec_wav(spec_tf: torch.Tensor, out_path: Path, sample_rate: int = 8000, frame_ms: int = 40) -> None:
    """Synthesizes an audible 16-bit PCM WAV from a (T, F) spectrogram."""
    import struct
    import wave

    t_frames, n_bins = spec_tf.shape
    n_samples_frame = max(1, int(sample_rate * frame_ms / 1000))
    samples: List[int] = []
    spec_pos = spec_tf.clamp(min=0.0)
    for t_idx in range(t_frames):
        row = spec_pos[t_idx]
        row_max = float(row.max().item()) + 1e-6
        for n in range(n_samples_frame):
            tt = (t_idx * n_samples_frame + n) / float(sample_rate)
            val = 0.0
            for f_idx in range(n_bins):
                amp = float(row[f_idx].item()) / row_max
                if amp > 0.12:
                    freq = 220.0 + f_idx * 45.0
                    val += amp * math.sin(2.0 * math.pi * freq * tt)
            val = max(-1.0, min(1.0, val / 3.0))
            samples.append(int(val * 32767.0))
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))


def render_spatial_grid(shape_id: int, size: int = 32) -> List[List[List[float]]]:
    img = torch.zeros(3, size, size)
    c = shape_id % 3
    if shape_id == 0:
        img[c, 12:20, 12:20] = 1.0
    elif shape_id == 1:
        img[c, 14:18, 4:28] = 1.0
    elif shape_id == 2:
        img[c, 4:28, 14:18] = 1.0
    elif shape_id == 3:
        for i in range(4, 28):
            img[c, i, i] = 1.0
    elif shape_id == 4:
        img[c, 6:26, 6:26] = 1.0
    elif shape_id == 5:
        for row in range(6, 26):
            half = (row - 6) // 2 + 1
            img[c, row, max(0, 16 - half) : min(size, 16 + half)] = 1.0
    elif shape_id == 6:
        img[c, 14:18, 4:28] = 1.0
        img[c, 4:28, 14:18] = 1.0
    else:
        img[c, 4:28, 4:28] = 1.0
        img[c, 10:22, 10:22] = 0.0
    return img.tolist()


def generate_unit_examples(unit_code: str, unit_key: str, count: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed + sum(ord(ch) for ch in unit_key) * 31)
    rows: List[Dict[str, Any]] = []

    for idx in range(count):
        label = idx % 8  # Target in 0..7
        if unit_key == "identity":
            glyphs = "*" * label if label > 0 else "0"
            prompt = f"S1 ID qty={glyphs} val={label}"
        elif unit_key == "sequence":
            step = rng.choice([1, 2])
            seq_full = [((label - 3 * step) % 8), ((label - 2 * step) % 8), ((label - step) % 8)]
            prompt = f"S2 SEQ next {seq_full}"
        elif unit_key == "matching_sorting":
            base = (label + 3) % 8
            arr = [base, base, base, base]
            arr[label % 4] = (base + 1) % 8
            prompt = f"S3 SORT odd {arr} val={label}"
        elif unit_key == "comp_gen":
            # Focused 2-template compositional generalization (decoupled from label = idx % 8)
            mode = (idx // 8) % 2
            b = rng.randint(0, 7)
            a = label + b
            pad_sp = " " * (idx % 2)
            if mode == 0:
                # Variable-spacing 1- and 2-digit subtraction binding
                prompt = f"S3.5 COMP{pad_sp} {a} -{pad_sp} {b} ="
            else:
                # Inverse addition relation: b + ? = a -> label
                prompt = f"S3.5 COMP inv {b} + ? = {a}"
        elif unit_key == "math_l1_addition":
            a = rng.randint(0, label)
            b = label - a
            prompt = f"S4 L1 ADD {a} + {b} ="
        elif unit_key == "math_l2_subtraction":
            b = rng.randint(0, 7)
            a = label + b
            prompt = f"S4 L2 SUB {a} - {b} ="
        elif unit_key == "math_l3_multiplication":
            if label == 0:
                a, b = rng.choice([(0, rng.randint(1, 7)), (rng.randint(1, 7), 0)])
            else:
                divs = [d for d in range(1, label + 1) if label % d == 0]
                a = rng.choice(divs)
                b = label // a
            prompt = f"S4 L3 MUL {a} * {b} ="
        elif unit_key == "math_l4_division":
            b = rng.randint(1, 5)
            a = label * b
            prompt = f"S4 L4 DIV {a} / {b} ="
        elif unit_key == "math_l5_fraction":
            denom = rng.choice([2, 3, 4])
            whole = label * denom
            prompt = f"S4 L5 FRAC 1/{denom} of {whole} ="
        elif unit_key == "math_l6_ratio":
            k = rng.randint(1, 3)
            base_a = rng.randint(1, 4)
            prompt = f"S4 L6 RATIO {base_a}:{label} = {base_a * k}:?"
        elif unit_key == "math_l7_decimal":
            frac = rng.choice([2, 4, 5, 6, 8])
            a_tenths = rng.randint(0, label * 10)
            b_tenths = label * 10 - a_tenths
            if a_tenths % 10 == 0 and label > 0:
                a_tenths = max(1, a_tenths - frac)
                b_tenths = label * 10 - a_tenths
            prompt = f"S4 L7 DEC {a_tenths / 10:.1f} + {b_tenths / 10:.1f} ="
        elif unit_key == "logic":
            a = rng.randint(0, 7)
            b = rng.randint(0, 7)
            if not (a > b):
                a, b = b + 1, b
            prompt = f"S5 LOGIC IF {a}>{b} THEN {label} ELSE {(label + 3) % 8}"
        elif unit_key == "spatial":
            shapes = ["point", "hline", "vline", "diag", "square", "triangle", "cross", "frame"]
            prompt = f"S6 SPATIAL shape={shapes[label]} id={label}"
        elif unit_key == "mm_image":
            shapes = ["point", "hline", "vline", "diag", "square", "triangle", "cross", "frame"]
            prompt = f"S7 MM_IMG shape={shapes[label]} id={label}"
        elif unit_key == "mm_audio":
            prompt = f"S8 MM_AUD tone_class={label}"
        elif unit_key == "mm_video":
            prompt = f"S9 MM_VID motion_class={label}"
        elif unit_key == "multilingual_core":
            langs = list(MULTILINGUAL_CONCEPTS.keys())
            lang = langs[(idx // 8) % len(langs)]
            spec = MULTILINGUAL_CONCEPTS[lang]
            tpl = spec["tpl"][(idx // (8 * len(langs))) % len(spec["tpl"])]
            prompt = tpl.format(s=spec["shapes"][label], n=spec["nums"][label])
        elif unit_key == "multilingual_global":
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            lang = langs[(idx // 8) % len(langs)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            tpl = spec["tpl"][(idx // (8 * len(langs))) % len(spec["tpl"])]
            prompt = tpl.format(s=spec["shapes"][label], n=spec["nums"][label])
        elif unit_key in {"cross_modal_cfm", "drama_director"}:
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            modes = ["T2I", "I2I", "T2A", "T2V", "I2V"]
            lang = langs[(idx // 8) % len(langs)]
            mode_tag = modes[(idx // (8 * len(langs))) % len(modes)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            prompt = f"{mode_tag} L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
        elif unit_key == "drama_director":
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            shot_types = ["ESTABLISH", "CLOSEUP", "ACTION", "DIALOGUE", "FOLEY"]
            cams = ["PAN", "DOLLY", "STATIC", "TILT"]
            lang = langs[(idx // 8) % len(langs)]
            st = shot_types[(idx // (8 * len(langs))) % len(shot_types)]
            cam = cams[(idx // (8 * len(langs) * len(shot_types))) % len(cams)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            prompt = f"SHOT={st} CAM={cam} L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
        elif unit_key == "vae_latent_bridge":
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            lang = langs[(idx // 8) % len(langs)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            prompt = f"VAE L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
        elif unit_key == "real_image_prep":
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            modes = ["T2I", "I2I"]
            lang = langs[(idx // 8) % len(langs)]
            mode_tag = modes[(idx // (8 * len(langs))) % len(modes)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            prompt = f"{mode_tag} IMG64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
        elif unit_key in {"real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}:
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            modes = ["T2I", "I2I"]
            lang = langs[(idx // 8) % len(langs)]
            mode_tag = modes[(idx // (8 * len(langs))) % len(modes)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            prompt = f"{mode_tag} REAL64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
        else:  # solid_3d_cfm
            langs = list(MULTILINGUAL_GLOBAL_CONCEPTS.keys())
            modes = ["T2I", "I2I"]
            lang = langs[(idx // 8) % len(langs)]
            mode_tag = modes[(idx // (8 * len(langs))) % len(modes)]
            spec = MULTILINGUAL_GLOBAL_CONCEPTS[lang]
            prompt = f"{mode_tag} SOLID64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"

        answer = f"-> {label}"
        full_text = f"{prompt} {answer}"
        is_utf8 = unit_key in {"multilingual_core", "multilingual_global", "cross_modal_cfm", "drama_director", "vae_latent_bridge", "real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}
        enc_fn = encode_text_utf8_chunk if is_utf8 else encode_text_chunk
        p_len = 56 if is_utf8 else PROMPT_SEQ_LEN
        f_len = 64 if is_utf8 else FULL_SEQ_LEN
        row_obj = {
            "unit_code": unit_code,
            "stage_key": unit_key,
            "split": ("eval" if (idx // 16) % 5 == 4 else "train") if unit_key == "comp_gen" else ("train" if idx < int(count * 0.8) else "eval"),
            "prompt": prompt,
            "answer": answer,
            "full_text": full_text,
            "label": label,
            "prompt_ids": enc_fn(prompt, seq_len=p_len),
            "token_ids": enc_fn(full_text, seq_len=f_len),
            "has_image": unit_key in {"identity", "spatial", "multilingual_core", "multilingual_global", "drama_director", "vae_latent_bridge", "real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"},
        }
        if unit_key == "cross_modal_cfm":
            row_obj["cm_mode"] = prompt.split(" ", 1)[0]
        rows.append(row_obj)
    if unit_key in {"native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}:
        rows = assign_stratified_splits(rows, eval_ratio=0.2, seed=seed)
    return rows


def assign_stratified_splits(
    examples: List[Dict[str, Any]],
    eval_ratio: float = 0.2,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Stratify train/eval by target label so eval never gets unseen classes."""
    split_rng = random.Random(seed)
    by_label: Dict[Any, List[Dict[str, Any]]] = {}
    for ex in examples:
        lbl = ex.get("label", ex.get("class", "default"))
        by_label.setdefault(lbl, []).append(ex)

    for _, group in by_label.items():
        split_rng.shuffle(group)
        if len(group) == 1:
            group[0]["split"] = "train"
            continue
        n_eval = max(1, int(round(len(group) * eval_ratio)))
        for i, ex in enumerate(group):
            ex["split"] = "eval" if i < n_eval else "train"
    return examples


def build_or_load_curriculum_chunks(
    datasets_dir: Path,
    samples_per_stage: int = 80,
    seed: int = 42,
    force_rebuild: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    chunks: Dict[str, List[Dict[str, Any]]] = {}
    for unit_code, unit_key, _, _ in CURRICULUM_UNITS:
        safe_code = unit_code.replace(".", "_")
        if unit_key == "comp_gen":
            chunk_file = datasets_dir / f"curriculum_chunk_v18_{safe_code}_{unit_key}.jsonl"
        else:
            chunk_file = datasets_dir / f"curriculum_chunk_v18_{safe_code}_{unit_key}.jsonl"
        if force_rebuild or not chunk_file.exists():
            rows = generate_unit_examples(unit_code, unit_key, count=samples_per_stage, seed=seed)
            with chunk_file.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        else:
            rows = []
            with chunk_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        chunks[unit_key] = rows
    return chunks


# ---------------------------------------------------------------------------
# 3. Stage-0 Pretraining, Stage-Gated Training, Evaluation & Persistence
# ---------------------------------------------------------------------------

def train_stage0_open_weights(
    cfg: StemDNAConfig,
    steps: int = 20,
    batch_size: int = 4,
    lr: float = 3e-3,
    seed: int = 42,
) -> GutenbergStemDNA:
    model = GutenbergStemDNA(cfg)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        gen = torch.Generator(device="cpu").manual_seed(seed + step)
        labels = torch.randint(0, cfg.num_classes, (batch_size,), generator=gen)
        base_tok = (labels * 37) % max(16, cfg.vocab_size - 32)
        noise_tok = torch.randint(0, 16, (batch_size, 16), generator=gen)
        txt = (base_tok.unsqueeze(1) + noise_tok) % cfg.vocab_size
        img = torch.randn(batch_size, 3, 32, 32, generator=gen) * 0.25
        for i in range(batch_size):
            img[i, int(labels[i].item()) % 3] += 0.8 * math.sin((labels[i].item() + 1) * 0.7)

        loss = F.cross_entropy(model.identify("text", txt)["logits"], labels)
        loss = loss + F.cross_entropy(model.identify("image", img)["logits"], labels)
        logits, _ = model.generate_step("text", txt[:, :-1])
        loss = loss + 0.25 * F.cross_entropy(
            logits.reshape(-1, cfg.vocab_size), txt[:, 1:].reshape(-1)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def build_comp_eval_signatures(all_rows: List[Dict[str, Any]]) -> set:
    sigs = set()
    for r in all_rows:
        if r.get("split") == "eval":
            sigs.add(r.get("prompt", "").replace("  ", " ").strip())
    return sigs


def sample_dynamic_comp_batch(
    batch_size: int,
    rng: random.Random,
    eval_sigs: set,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    chosen: List[Dict[str, Any]] = []
    for _ in range(batch_size):
        for _attempt in range(32):
            label = rng.randint(0, 7)
            mode = rng.randint(0, 1)
            b = rng.randint(0, 7)
            a = label + b
            pad_sp = " " * rng.randint(0, 1)
            if mode == 0:
                prompt = f"S3.5 COMP{pad_sp} {a} -{pad_sp} {b} ="
            else:
                prompt = f"S3.5 COMP inv {b} + ? = {a}"
            norm_sig = prompt.replace("  ", " ").strip()
            if norm_sig not in eval_sigs:
                break
        answer = f"-> {label}"
        full_text = f"{prompt} {answer}"
        chosen.append({
            "prompt_ids": encode_text_chunk(prompt, seq_len=PROMPT_SEQ_LEN),
            "token_ids": encode_text_chunk(full_text, seq_len=FULL_SEQ_LEN),
            "label": label,
            "op_a": a,
            "op_b": b,
            "op_mode": mode,
        })
    prompt_tokens = torch.tensor([r["prompt_ids"] for r in chosen], dtype=torch.long)
    full_tokens = torch.tensor([r["token_ids"] for r in chosen], dtype=torch.long)
    labels = torch.tensor([r["label"] for r in chosen], dtype=torch.long)
    op_a = torch.tensor([r["op_a"] for r in chosen], dtype=torch.long)
    op_b = torch.tensor([r["op_b"] for r in chosen], dtype=torch.long)
    op_mode = torch.tensor([r["op_mode"] for r in chosen], dtype=torch.long)
    return prompt_tokens, full_tokens, labels, None, (op_a, op_b, op_mode)


def sample_dynamic_decimal_batch(
    batch_size: int,
    rng: random.Random,
    eval_sigs: set,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    chosen: List[Dict[str, Any]] = []
    for _ in range(batch_size):
        for _attempt in range(32):
            label = rng.randint(0, 7)
            frac = rng.choice([2, 4, 5, 6, 8])
            a_tenths = rng.randint(0, label * 10)
            b_tenths = label * 10 - a_tenths
            if a_tenths % 10 == 0 and label > 0:
                a_tenths = max(1, a_tenths - frac)
                b_tenths = label * 10 - a_tenths
            prompt = f"S4 L7 DEC {a_tenths / 10:.1f} + {b_tenths / 10:.1f} ="
            norm_sig = " ".join(prompt.strip().split())
            if norm_sig not in eval_sigs:
                break
        answer = f"-> {label}"
        full_text = f"{prompt} {answer}"
        chosen.append({
            "prompt_ids": encode_text_chunk(prompt, seq_len=PROMPT_SEQ_LEN),
            "token_ids": encode_text_chunk(full_text, seq_len=FULL_SEQ_LEN),
            "label": label,
        })
    prompt_tokens = torch.tensor([r["prompt_ids"] for r in chosen], dtype=torch.long)
    full_tokens = torch.tensor([r["token_ids"] for r in chosen], dtype=torch.long)
    labels = torch.tensor([r["label"] for r in chosen], dtype=torch.long)
    return prompt_tokens, full_tokens, labels, None, None


def sample_chunk_batch(
    rows: List[Dict[str, Any]],
    batch_size: int,
    rng: random.Random,
    sample_weights: Optional[List[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    if sample_weights is not None and len(sample_weights) == len(rows):
        chosen = rng.choices(rows, weights=sample_weights, k=batch_size)
    else:
        chosen = [rng.choice(rows) for _ in range(batch_size)]
    prompt_tokens = torch.tensor([r["prompt_ids"] for r in chosen], dtype=torch.long)
    full_tokens = torch.tensor([r["token_ids"] for r in chosen], dtype=torch.long)
    labels = torch.tensor([r["label"] for r in chosen], dtype=torch.long)
    if any(r.get("has_image", False) for r in chosen):
        imgs = torch.tensor([render_spatial_grid(r["label"]) for r in chosen], dtype=torch.float32)
    else:
        imgs = None
    parsed_ops = [parse_comp_operands(r.get("prompt", "")) for r in chosen]
    if all(p is not None for p in parsed_ops):
        op_a = torch.tensor([p[0] for p in parsed_ops], dtype=torch.long)
        op_b = torch.tensor([p[1] for p in parsed_ops], dtype=torch.long)
        op_mode = torch.tensor([p[2] for p in parsed_ops], dtype=torch.long)
        ops_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (op_a, op_b, op_mode)
    else:
        ops_tuple = None
    return prompt_tokens, full_tokens, labels, imgs, ops_tuple


@torch.no_grad()
def compute_hard_example_weights(
    model: GutenbergStemDNA,
    train_rows: List[Dict[str, Any]],
    unit_key: str,
) -> List[float]:
    was_training = model.training
    model.eval()
    prompt_tokens = torch.tensor([r["prompt_ids"] for r in train_rows], dtype=torch.long)
    labels = torch.tensor([r["label"] for r in train_rows], dtype=torch.long)
    out = model.identify("text", prompt_tokens, stage_key=unit_key)
    losses = F.cross_entropy(out["logits"], labels, reduction="none")
    preds = out["logits"].argmax(dim=-1)
    weights: List[float] = []
    for i in range(len(train_rows)):
        l_val = float(losses[i].item())
        if int(preds[i].item()) != int(labels[i].item()):
            weights.append(min(12.0, 2.0 + 4.0 * l_val))
        else:
            weights.append(max(0.15, 0.25 + 0.5 * l_val))
    if was_training:
        model.train()
    return weights


@torch.no_grad()
def evaluate_single_unit(
    model: GutenbergStemDNA,
    rows: List[Dict[str, Any]],
    unit_key: str,
    skip_gen: bool = False,
) -> Tuple[float, float, float, Optional[float], float]:
    model.eval()
    eval_rows = [r for r in rows if r["split"] == "eval"] or rows[-16:]
    prompt_tokens = torch.tensor([r["prompt_ids"] for r in eval_rows], dtype=torch.long)
    tokens = torch.tensor([r["token_ids"] for r in eval_rows], dtype=torch.long)
    labels = torch.tensor([r["label"] for r in eval_rows], dtype=torch.long)

    mm_mod = MULTIMODAL_UNIT_MODALITY.get(unit_key)
    t0 = time.perf_counter()
    if mm_mod == "image":
        mm_x = torch.tensor([render_spatial_grid(r["label"]) for r in eval_rows], dtype=torch.float32)
        out_id = model.identify("image", mm_x, stage_key=unit_key)
    elif mm_mod == "audio":
        mm_x = torch.tensor([render_audio_spectrogram(r["label"]) for r in eval_rows], dtype=torch.float32)
        out_id = model.identify("audio", mm_x, stage_key=unit_key)
    elif mm_mod == "video":
        mm_x = torch.tensor([render_video_clip(r["label"]) for r in eval_rows], dtype=torch.float32)
        out_id = model.identify("video", mm_x, stage_key=unit_key)
    else:
        out_id = model.identify("text", prompt_tokens, stage_key=unit_key)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    preds = out_id["logits"].argmax(dim=-1)
    acc = float((preds == labels).float().mean().item())
    id_loss = float(F.cross_entropy(out_id["logits"], labels).item())

    gen_loss = 0.0
    if not skip_gen:
        if mm_mod == "image":
            x1 = patchify_image_batch(mm_x, model.config.patch_size)
            t_mid = torch.full((x1.size(0), 1), 0.5)
            gen_loss = float(F.mse_loss(model.cfm_image_head(0.5 * x1, t_mid, out_id["embedding"]), x1).item())
        elif mm_mod == "audio":
            x1 = mm_x
            t_mid = torch.full((x1.size(0), 1), 0.5)
            gen_loss = float(F.mse_loss(model.cfm_audio_head(0.5 * x1, t_mid, out_id["embedding"]), x1).item())
        elif mm_mod == "video":
            x1 = tubeletify_video_batch(mm_x, 2, model.config.patch_size)
            t_mid = torch.full((x1.size(0), 1), 0.5)
            gen_loss = float(F.mse_loss(model.cfm_video_head(0.5 * x1, t_mid, out_id["embedding"]), x1).item())
        elif unit_key in {"cross_modal_cfm", "drama_director"}:
            cond = out_id["embedding"]
            t_mid = torch.full((cond.size(0), 1), 0.5)
            imgs_t = torch.tensor([render_spatial_grid(r["label"]) for r in eval_rows], dtype=torch.float32)
            x1_i = patchify_image_batch(imgs_t, model.config.patch_size)
            mse_i = F.mse_loss(model.cfm_image_head(0.5 * x1_i, t_mid, cond), x1_i)
            auds_t = torch.tensor([render_audio_spectrogram(r["label"]) for r in eval_rows], dtype=torch.float32)
            mse_a = F.mse_loss(model.cfm_audio_head(0.5 * auds_t, t_mid, cond), auds_t)
            vids_t = torch.tensor([render_video_clip(r["label"]) for r in eval_rows], dtype=torch.float32)
            x1_v = tubeletify_video_batch(vids_t, 2, model.config.patch_size)
            mse_v = F.mse_loss(model.cfm_video_head(0.5 * x1_v, t_mid, cond), x1_v)
            gen_loss = float(((mse_i + mse_a + mse_v) / 3.0).item())
        elif unit_key == "vae_latent_bridge":
            cond = out_id["embedding"]
            imgs_t = torch.tensor([render_spatial_grid(r["label"]) for r in eval_rows], dtype=torch.float32)
            recon, z, _, _ = model.vae_2d(imgs_t)
            recon_mse = F.mse_loss(recon, imgs_t)
            z_norm = model.vae_2d.normalize_latent(z)
            z_tok = z_norm.flatten(2).transpose(1, 2)  # (B, 16, latent_dim)
            t_mid = torch.full((cond.size(0), 1), 0.5)
            cfm_z = F.mse_loss(model.cfm_latent_head(0.5 * z_tok, t_mid, cond), z_tok)
            gen_loss = float((recon_mse + cfm_z).item())
        elif unit_key == "real_image_prep":
            cond = out_id["embedding"]
            imgs_t = torch.tensor([render_spatial_grid(r["label"], size=64) for r in eval_rows], dtype=torch.float32)
            recon, z, _, _ = model.vae_2d_64(imgs_t)
            recon_mse = F.mse_loss(recon, imgs_t)
            z_tok = model.vae_2d_64.normalize_latent(z).flatten(2).transpose(1, 2)
            t_mid = torch.full((cond.size(0), 1), 0.5)
            cfm_z = F.mse_loss(model.cfm_latent_64_head(0.5 * z_tok, t_mid, cond, ref_cond=z_tok), z_tok)
            gen_loss = float((recon_mse + cfm_z).item())
        elif unit_key in {"real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}:
            cond = out_id["embedding"]
            im_sz = 768 if unit_key == "native_768_cfm" else (512 if unit_key == "native_512_cfm" else (384 if unit_key == "native_384_cfm" else (256 if unit_key == "native_256_cfm" else (128 if unit_key == "native_128_cfm" else (96 if unit_key == "native_96_cfm" else 64)))))
            v_mod = model.vae_2d_768_hr if unit_key == "native_768_cfm" else (model.vae_2d_512_hr if unit_key == "native_512_cfm" else (model.vae_2d_384_hr if unit_key == "native_384_cfm" else (model.vae_2d_256_hr if unit_key == "native_256_cfm" else (model.vae_2d_128_hr if unit_key == "native_128_cfm" else (model.vae_2d_96_hr if unit_key == "native_96_cfm" else model.vae_2d_64_hr)))))
            c_mod = model.cfm_latent_768_hr_head if unit_key == "native_768_cfm" else (model.cfm_latent_512_hr_head if unit_key == "native_512_cfm" else (model.cfm_latent_384_hr_head if unit_key == "native_384_cfm" else (model.cfm_latent_256_hr_head if unit_key == "native_256_cfm" else (model.cfm_latent_128_hr_head if unit_key == "native_128_cfm" else (model.cfm_latent_96_hr_head if unit_key == "native_96_cfm" else model.cfm_latent_64_hr_head)))))
            imgs_t = torch.tensor([render_spatial_grid(r["label"], size=im_sz) for r in eval_rows], dtype=torch.float32)
            recon, z, _, _ = v_mod(imgs_t)
            recon_mse = F.mse_loss(recon, imgs_t)
            z_tok = v_mod.normalize_latent(z).flatten(2).transpose(1, 2)
            t_mid = torch.full((cond.size(0), 1), 0.5)
            cfm_z = F.mse_loss(c_mod(0.5 * z_tok, t_mid, cond, ref_cond=z_tok), z_tok)
            gen_loss = float((recon_mse + cfm_z).item())
        else:
            logits, _ = model.generate_step("text", tokens[:, :-1], stage_key=unit_key)
            gen_loss = float(
                F.cross_entropy(
                    logits.reshape(-1, model.config.vocab_size),
                    tokens[:, 1:].reshape(-1),
                    ignore_index=PAD_ID,
                ).item()
            )

    img_acc = acc if mm_mod == "image" else None
    if not skip_gen and mm_mod is None and eval_rows[0].get("has_image", False):
        imgs = torch.tensor([render_spatial_grid(r["label"]) for r in eval_rows], dtype=torch.float32)
        img_out = model.identify("image", imgs, stage_key=unit_key)
        img_acc = float((img_out["logits"].argmax(dim=-1) == labels).float().mean().item())

    return acc, id_loss, gen_loss, img_acc, dt_ms


@torch.no_grad()
def evaluate_completed_units(
    model: GutenbergStemDNA,
    chunks: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    per_unit: Dict[str, Any] = {}
    latencies: List[float] = []
    accs: List[float] = []

    for unit_code, unit_key, unit_desc, _ in CURRICULUM_UNITS:
        if unit_key not in model.stage_id_heads:
            continue
        acc, id_loss, gen_loss, img_acc, dt_ms = evaluate_single_unit(model, chunks[unit_key], unit_key)
        latencies.append(dt_ms)
        accs.append(acc)
        per_unit[unit_key] = {
            "unit_code": unit_code,
            "description": unit_desc,
            "text_id_accuracy": round(acc, 4),
            "text_id_loss": round(id_loss, 4),
            "text_gen_loss": round(gen_loss, 4),
            "image_id_accuracy": round(img_acc, 4) if img_acc is not None else None,
            "eval_latency_ms": round(dt_ms, 2),
        }

    return {
        "units": per_unit,
        "mean_text_id_accuracy": round(sum(accs) / max(1, len(accs)), 4),
        "mean_eval_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
    }


def save_product_bundle(
    model: GutenbergStemDNA,
    model_path: Path,
    hw: Dict[str, Any],
    stage_history: List[Dict[str, Any]],
    retention_matrix: Dict[str, Any],
    capability_stage: int,
) -> None:
    adapter_manifest: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for name, module in model.named_modules():
        if isinstance(module, BitLinear158):
            adapter_manifest[name] = {
                "frozen": [
                    {"rank": m.rank, "stage_key": m.stage_key, "stage_tag": m.stage_tag}
                    for m in module.frozen_adapters
                ],
                "active": (
                    [{
                        "rank": module.active_adapter.rank,
                        "stage_key": module.active_adapter.stage_key,
                        "stage_tag": module.active_adapter.stage_tag,
                    }]
                    if module.active_adapter is not None
                    else []
                ),
            }

    payload = {
        "architecture": f"Gutenberg StemDNA {model.config.n_layers}-Layer Unified ({model.config.layer_pattern}) | 90%-Capped KV",
        "provenance_policy": "SynthID+AudioSeal+C2PA-v2.5",
        "author": "Juan Carlo Sagre",
        "license": "Apache-2.0",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "train_arch_policy": "x86_only",
        "inference_arch_policy": "x86_arm_risc",
        "capability_stage": capability_stage,
        "completed_units": list(model.stage_id_heads.keys()),
        "config": asdict(model.config),
        "stage_heads": list(model.stage_id_heads.keys()),
        "stage_embed_deltas": list(model.stage_embed_deltas.keys()),
        "stage_cond_adapters": list(model.stage_cond_adapters.keys()),
        "stage_slot_readouts": list(model.stage_slot_readouts.keys()),
        "stage_pooling": dict(model.stage_pooling),
        "stage_active_layers": dict(model.stage_active_layers),
        "adapter_manifest": adapter_manifest,
        "model_state_dict": model.state_dict(),
        "trained_on_hardware": hw,
        "retention_matrix": retention_matrix,
        "stage_history": stage_history,
    }
    torch.save(payload, model_path)


def load_product_bundle(
    model_path: Path, expand_to_7_layers: bool = False
) -> Tuple[GutenbergStemDNA, Dict[str, Any]]:
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = StemDNAConfig(**payload["config"])
    orig_n_layers = cfg.n_layers
    if expand_to_7_layers and cfg.n_layers == 5:
        cfg.n_layers = 7
        cfg.layer_pattern = "attn,ssm,attn,ssm,attn,ssm,attn"
    model = GutenbergStemDNA(cfg)
    saved_pooling = payload.get("stage_pooling", {})
    saved_active_layers = payload.get("stage_active_layers", {})
    for skey in payload.get("stage_heads", []):
        pmode = saved_pooling.get(skey, "content_eq")
        model.ensure_stage_head(skey, pooling_mode=pmode)
        model.stage_active_layers[skey] = int(saved_active_layers.get(skey, orig_n_layers))
    for skey in payload.get("stage_embed_deltas", []):
        model.ensure_stage_embed_delta(skey)
    for skey in payload.get("stage_cond_adapters", []):
        model.ensure_stage_cond_adapter(skey)
    for skey in payload.get("stage_slot_readouts", []):
        model.ensure_stage_slot_readout(skey)
    for name, module in model.named_modules():
        if isinstance(module, BitLinear158) and name in payload.get("adapter_manifest", {}):
            spec = payload["adapter_manifest"][name]
            for f_spec in spec.get("frozen", []):
                mod = CLoRAModule(
                    module.in_features,
                    module.out_features,
                    rank=int(f_spec["rank"]),
                    stage_key=str(f_spec.get("stage_key", "stage")),
                    stage_tag=str(f_spec["stage_tag"]),
                )
                mod.freeze()
                module.frozen_adapters.append(mod)
            for a_spec in spec.get("active", []):
                module.active_adapter = CLoRAModule(
                    module.in_features,
                    module.out_features,
                    rank=int(a_spec["rank"]),
                    stage_key=str(a_spec.get("stage_key", "stage")),
                    stage_tag=str(a_spec["stage_tag"]),
                )
    sd = dict(payload["model_state_dict"])
    # Cleanly upgrade legacy v46/v47/v48 128x128 VAE and CFM into v49 (8x Hybrid Bilinear+Nearest VAE, 256-token CFM)
    need_vae128_reinit = (
        ("vae_2d_128_hr.to_rgb.weight" in sd and getattr(model.vae_2d_128_hr, "use_alpha_head", False))
        or (
            "vae_2d_128_hr.up2_conv.weight" in sd
            and tuple(sd["vae_2d_128_hr.up2_conv.weight"].shape) != tuple(model.vae_2d_128_hr.up2_conv.weight.shape)
        )
        or (
            getattr(model.vae_2d_128_hr, "downsample_factor", 4) == 4
            and "vae_2d_128_hr.enc3.conv1.weight" in sd
        )
    )
    if need_vae128_reinit:
        print("  [Upgrade v49-v2] Re-initializing vae_2d_128_hr (4x Hybrid Bilinear+Nearest + AlphaGatedDecoderHead)")
        for k in list(sd.keys()):
            if k.startswith("vae_2d_128_hr."):
                del sd[k]
    if any(k.startswith("cfm_latent_128_hr_head.") for k in sd):
        exp_shape = tuple(model.cfm_latent_128_hr_head.cond_spatial.weight.shape)
        cur_shape = tuple(sd["cfm_latent_128_hr_head.cond_spatial.weight"].shape) if "cfm_latent_128_hr_head.cond_spatial.weight" in sd else None
        need_cfm_reinit = (
            cur_shape != exp_shape
            or (hasattr(model.cfm_latent_128_hr_head, "x_skip") and "cfm_latent_128_hr_head.x_skip.weight" not in sd)
        )
        if need_cfm_reinit:
            print("  [Upgrade v49-v4] Re-initializing cfm_latent_128_hr_head (Deep-Mix 256-token + FiLM), keeping frozen VAE-128-HR")
            for k in list(sd.keys()):
                if k.startswith("cfm_latent_128_hr_head."):
                    del sd[k]
    if any(k.startswith("cfm_latent_768_hr_head.") for k in sd):
        exp_768 = tuple(model.cfm_latent_768_hr_head.cond_spatial.weight.shape)
        cur_768 = tuple(sd["cfm_latent_768_hr_head.cond_spatial.weight"].shape) if "cfm_latent_768_hr_head.cond_spatial.weight" in sd else None
        exp_pos = tuple(model.cfm_latent_768_hr_head.pos_embed.shape)
        cur_pos = tuple(sd["cfm_latent_768_hr_head.pos_embed"].shape) if "cfm_latent_768_hr_head.pos_embed" in sd else None
        if cur_768 != exp_768 or cur_pos != exp_pos:
            print("  [Upgrade v55] Re-initializing cfm_latent_768_hr_head (256-Dim 2x2-Patchified 2304-Token Fast FiLM CFM), keeping frozen VAE-768-HR")
            for k in list(sd.keys()):
                if k.startswith("cfm_latent_768_hr_head."):
                    del sd[k]
            payload["_reinit_cfm_768"] = True
    incompat = model.load_state_dict(sd, strict=False)
    unexpected = list(incompat.unexpected_keys)
    allowed_new_prefixes = ("stage_cond_adapters.", "stem.img_pos_embed", "stem.aud_pos_embed", "stem.vid_pos_embed", "cfm_", "vae_2d.", "vae_2d_64.", "vae_2d_64_hr.", "vae_2d_96_hr.", "vae_2d_128_hr.", "vae_2d_256_hr.", "vae_2d_384_hr.", "vae_2d_512_hr.", "vae_2d_768_hr.", "layers.5.", "layers.6.")
    missing = [
        k for k in incompat.missing_keys
        if not k.endswith(".vsa_alpha") and not k.startswith(allowed_new_prefixes)
    ]
    if unexpected or missing:
        raise RuntimeError(f"Checkpoint mismatch! missing={missing}, unexpected={unexpected}")
    return model, payload


def pretrain_causal_vae_2d(
    model: GutenbergStemDNA,
    steps: int = 180,
    lr: float = 4e-3,
) -> Tuple[float, float, float]:
    """
    Phase 14.0: Pre-converge CompactCausalVAE2D with foreground-weighted reconstruction
    so sparse 32x32 shape grids do not collapse to black, then compute latent stats and freeze.
    """
    model.vae_2d.train()
    for p in model.vae_2d.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.vae_2d.parameters(), lr=lr, weight_decay=1e-4)
    all_imgs = torch.tensor([render_spatial_grid(c) for c in range(8)], dtype=torch.float32)
    fg_mask = (all_imgs.amax(dim=1, keepdim=True) > 0.05).float()
    pix_weight = 1.0 + 12.0 * fg_mask  # Upweight sparse foreground shapes

    recon_mse_val = 1.0
    fg_mse_val = 1.0
    for st in range(1, max(1, steps) + 1):
        opt.zero_grad(set_to_none=True)
        recon, z, mu, logvar = model.vae_2d(all_imgs)
        w_mse = torch.mean(pix_weight * (recon - all_imgs).pow(2))
        w_l1 = torch.mean(pix_weight * torch.abs(recon - all_imgs))
        rec_dx = recon[:, :, :, 1:] - recon[:, :, :, :-1]
        tgt_dx = all_imgs[:, :, :, 1:] - all_imgs[:, :, :, :-1]
        rec_dy = recon[:, :, 1:, :] - recon[:, :, :-1, :]
        tgt_dy = all_imgs[:, :, 1:, :] - all_imgs[:, :, :-1, :]
        grad_loss = F.l1_loss(rec_dx, tgt_dx) + F.l1_loss(rec_dy, tgt_dy)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss = w_mse + 0.5 * w_l1 + 0.35 * grad_loss + 1e-4 * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.vae_2d.parameters(), 1.0)
        opt.step()
        if st == 1 or st % 45 == 0 or st == steps:
            with torch.no_grad():
                recon_mse_val = float(F.mse_loss(recon, all_imgs).item())
                fg_mse_val = float(((recon - all_imgs).pow(2) * fg_mask).sum().item() / max(1.0, float(fg_mask.sum().item()) * 3.0))
                print(
                    f"    [VAE Pretrain {st:>3}/{steps}] w_loss={float(loss.item()):.4f} | "
                    f"recon_mse={recon_mse_val:.4f} | fg_mse={fg_mse_val:.4f} | recon_std={float(recon.std().item()):.3f}"
                )

    model.vae_2d.eval()
    with torch.no_grad():
        mu, _ = model.vae_2d.encode(all_imgs)
        l_mean = mu.mean(dim=(0, 2, 3), keepdim=True)
        l_std = mu.std(dim=(0, 2, 3), keepdim=True).clamp(min=0.05)
        model.vae_2d.latent_mean.copy_(l_mean)
        model.vae_2d.latent_std.copy_(l_std)
        z_norm = model.vae_2d.normalize_latent(mu)
        z_std_val = float(z_norm.std().item())
    for p in model.vae_2d.parameters():
        p.requires_grad = False
    print(f"  [VAE Pretrain Complete] Frozen vae_2d | recon_mse={recon_mse_val:.4f} | fg_mse={fg_mse_val:.4f} | norm_z_std={z_std_val:.3f}")
    return recon_mse_val, fg_mse_val, z_std_val


def _pil_to_tensor_64(im: Any, inner_size: Optional[int] = None, target_size: int = 64) -> torch.Tensor:
    from PIL import Image as _PILImage
    if inner_size is None:
        inner_size = 240 if target_size == 256 else (112 if target_size == 128 else (84 if target_size == 96 else 56))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        white_bg = _PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = _PILImage.alpha_composite(white_bg, rgba).convert("RGB")
    else:
        rgb = im.convert("RGB")
    resamp = im.Resampling.BILINEAR if hasattr(im, "Resampling") else 2
    small = rgb.resize((inner_size, inner_size), resamp)
    buf = small.tobytes()
    arr = torch.frombuffer(bytearray(buf), dtype=torch.uint8).to(torch.float32).view(inner_size, inner_size, 3) / 255.0
    chw = arr.permute(2, 0, 1).contiguous()
    if target_size >= 256:
        lum = chw.mean(dim=0, keepdim=True)
        chroma = chw.amax(dim=0, keepdim=True) - chw.amin(dim=0, keepdim=True)
        faint_bg = (lum > 0.915) & (chroma < 0.04)
        chw = torch.where(faint_bg.expand_as(chw), torch.ones_like(chw), chw)
    if inner_size < target_size:
        border = torch.cat([chw[:, 0, :], chw[:, -1, :], chw[:, :, 0], chw[:, :, -1]], dim=-1)
        bg = border.median(dim=-1).values.view(3, 1, 1)
        canvas = bg.expand(3, target_size, target_size).clone()
        off = (target_size - inner_size) // 2
        canvas[:, off:off + inner_size, off:off + inner_size] = chw
        return canvas
    return chw


def _resolve_jsonl_paths(curated_jsonl: Optional[Path]) -> List[Path]:
    if curated_jsonl is None:
        return []
    parts = [Path(p.strip()) for p in str(curated_jsonl).split(",") if p.strip()]
    return [p for p in parts if p.exists()]


def load_curated_real_images_64(curated_jsonl: Optional[Path], max_items: int = 64, target_size: int = 64, inner_size: Optional[int] = None) -> List[torch.Tensor]:
    """Load curated real images from JSONL (supports comma-separated paths); empty list if none."""
    paths = _resolve_jsonl_paths(curated_jsonl)
    if not paths:
        return []
    try:
        from PIL import Image
    except ImportError:
        return []
    tensors: List[torch.Tensor] = []
    for jp in paths:
        with jp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                img_p = Path(row["image_path"])
                if not img_p.exists():
                    continue
                with Image.open(img_p) as im:
                    tensors.append(_pil_to_tensor_64(im, inner_size=inner_size, target_size=target_size))
                if len(tensors) >= max_items:
                    return tensors
    return tensors


def load_curated_real_pairs_64(
    curated_jsonl: Optional[Path], max_items: int = 256, target_size: int = 64, inner_size: Optional[int] = None
) -> List[Tuple[torch.Tensor, str]]:
    """Load curated real (64x64 RGB tensor, caption) pairs from JSONL (supports comma-separated paths)."""
    pairs: List[Tuple[torch.Tensor, str]] = []
    paths = _resolve_jsonl_paths(curated_jsonl)
    if paths:
        try:
            from PIL import Image
            for jp in paths:
                with jp.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        img_p = Path(row["image_path"])
                        if not img_p.exists():
                            continue
                        cap = str(row.get("caption") or img_p.stem.replace("_", " ")).strip()
                        with Image.open(img_p) as im:
                            pairs.append((_pil_to_tensor_64(im, inner_size=inner_size, target_size=target_size), cap))
                        if len(pairs) >= max_items:
                            break
                if len(pairs) >= max_items:
                    break
        except ImportError:
            pass
    if not pairs:
        boot_imgs = _synthesize_bootstrap_real_64(8, size=target_size)
        for idx, b_im in enumerate(boot_imgs):
            pairs.append((b_im, f"T2I REAL64 radial texture pattern {idx}"))
    return pairs


def _warm_start_cfm256_from_128(model: GutenbergStemDNA) -> int:
    """Copy shape-matching spatial/conditioning/FiLM weights from cfm_latent_128_hr_head into cfm_latent_256_hr_head."""
    src_sd = model.cfm_latent_128_hr_head.state_dict()
    dst_sd = model.cfm_latent_256_hr_head.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
    model.cfm_latent_256_hr_head.load_state_dict(dst_sd)
    return copied


def _warm_start_vae384_from_256(model: GutenbergStemDNA) -> int:
    """Copy converged vae_2d_256_hr weights into vae_2d_384_hr (identical 16/32/48ch Hybrid 8x structure)."""
    src_sd = model.vae_2d_256_hr.state_dict()
    dst_sd = model.vae_2d_384_hr.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
    model.vae_2d_384_hr.load_state_dict(dst_sd)
    return copied


def _warm_start_cfm384_from_256(model: GutenbergStemDNA) -> int:
    """Copy shape-matching spatial/conditioning/FiLM weights from cfm_latent_256_hr_head into cfm_latent_384_hr_head."""
    src_sd = model.cfm_latent_256_hr_head.state_dict()
    dst_sd = model.cfm_latent_384_hr_head.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
    model.cfm_latent_384_hr_head.load_state_dict(dst_sd)
    return copied


def _warm_start_vae512_from_384(model: GutenbergStemDNA) -> int:
    """Copy converged vae_2d_384_hr (or 256_hr fallback) weights into vae_2d_512_hr."""
    use_384 = float(model.vae_2d_384_hr.latent_std.mean().item()) != 1.0
    src_sd = (model.vae_2d_384_hr if use_384 else model.vae_2d_256_hr).state_dict()
    dst_sd = model.vae_2d_512_hr.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
    model.vae_2d_512_hr.load_state_dict(dst_sd)
    return copied


def _warm_start_cfm512_from_384(model: GutenbergStemDNA) -> int:
    """Copy shape-matching spatial/conditioning/FiLM weights from cfm_latent_384_hr_head into cfm_latent_512_hr_head."""
    src_sd = model.cfm_latent_384_hr_head.state_dict()
    dst_sd = model.cfm_latent_512_hr_head.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
    model.cfm_latent_512_hr_head.load_state_dict(dst_sd)
    return copied


def _warm_start_vae768_from_512(model: GutenbergStemDNA) -> int:
    """Copy converged vae_2d_512_hr (or 384_hr/256_hr fallback) weights into vae_2d_768_hr."""
    if float(model.vae_2d_512_hr.latent_std.mean().item()) != 1.0:
        src_mod = model.vae_2d_512_hr
    elif float(model.vae_2d_384_hr.latent_std.mean().item()) != 1.0:
        src_mod = model.vae_2d_384_hr
    else:
        src_mod = model.vae_2d_256_hr
    src_sd = src_mod.state_dict()
    dst_sd = model.vae_2d_768_hr.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
    model.vae_2d_768_hr.load_state_dict(dst_sd)
    return copied


def _warm_start_cfm768_from_512(model: GutenbergStemDNA) -> int:
    """Copy 4x4-matching weights + bilinearly interpolate 16x16->24x24 spatial/pos weights from cfm_latent_512_hr_head."""
    src_sd = model.cfm_latent_512_hr_head.state_dict()
    dst_sd = model.cfm_latent_768_hr_head.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            dst_sd[k].copy_(v)
            copied += 1
        elif k == "pos_embed" and k in dst_sd and v.shape[1] == 256 and dst_sd[k].shape[1] == 576 and v.shape[2] == dst_sd[k].shape[2]:
            d_m = v.shape[2]
            pe_2d = v.transpose(1, 2).reshape(1, d_m, 16, 16)
            pe_up = F.interpolate(pe_2d, size=(24, 24), mode="bilinear", align_corners=False)
            dst_sd[k].copy_(pe_up.reshape(1, d_m, 576).transpose(1, 2))
            copied += 1
        elif k == "cond_spatial.weight" and k in dst_sd and v.shape[0] % 256 == 0 and dst_sd[k].shape[0] % 576 == 0 and v.shape[1] == dst_sd[k].shape[1]:
            s_ch = v.shape[0] // 256
            d_m = v.shape[1]
            w_2d = v.view(16, 16, s_ch * d_m).permute(2, 0, 1).unsqueeze(0)
            w_up = F.interpolate(w_2d, size=(24, 24), mode="bilinear", align_corners=False)
            dst_sd[k].copy_(w_up.squeeze(0).permute(1, 2, 0).reshape(576 * s_ch, d_m))
            copied += 1
    model.cfm_latent_768_hr_head.load_state_dict(dst_sd)
    return copied


def _parse_shape_style_caption(caption: str) -> Tuple[str, str, str]:
    """Normalize numeric prefixes/typos and extract (clean_base, shape_name, style_name)."""
    import re
    raw = caption.strip()
    clean = re.sub(r"^\d+\s*-\s*(?:\d+\s*-?\s*)?", "", raw).strip()
    clean_low = clean.lower().replace("tranparent", "transparent")
    style = ""
    if "transparent" in clean_low or "wireframe" in clean_low:
        style = "transparent"
    elif "3d" in clean_low or "shaded" in clean_low or "solid" in clean_low:
        style = "3d"
    elif "flat" in clean_low or "2d" in clean_low:
        style = "flat"
    shape = clean_low
    for tok in ("transparent", "wireframe", "shaded", "solid", "3d", "flat", "2d"):
        shape = re.sub(rf"\b{tok}\b", "", shape)
    shape = re.sub(r"\s+", " ", shape).strip(" -_")
    return clean, shape, style


def _expand_caption_paraphrases(caption: str) -> List[str]:
    """Generate natural compositional phrasings for a caption while preserving the original string."""
    raw = caption.strip()
    clean, shape, style = _parse_shape_style_caption(raw)
    out: List[str] = [raw]
    if not shape:
        return out
    if style == "3d":
        cands = [
            f"3D shaded {shape}",
            f"shaded {shape}",
            f"solid 3D {shape}",
            f"{shape} 3D",
            f"3D {shape}",
            f"monochrome shaded {shape}",
            f"shaded 3D {shape}",
        ]
    elif style == "transparent":
        cands = [
            f"transparent wireframe {shape}",
            f"wireframe {shape}",
            f"{shape} wireframe",
            f"transparent {shape}",
            f"{shape} transparent",
            f"hollow wireframe {shape}",
            f"3D wireframe {shape}",
        ]
    elif style == "flat":
        cands = [
            f"flat {shape}",
            f"2D flat {shape}",
            f"{shape} flat",
            f"2D {shape}",
            f"flat 2D {shape} outline",
            f"{shape} outline",
        ]
    else:
        cands = [
            shape,
            f"flat {shape}",
            f"2D {shape}",
            f"{shape} outline",
            clean,
        ]
    seen = {raw.lower()}
    for c in cands:
        cl = c.strip()
        if cl and cl.lower() not in seen:
            seen.add(cl.lower())
            out.append(cl)
    return out


def decorrelate_real_captions(
    model: GutenbergStemDNA,
    real_pairs: List[Tuple[torch.Tensor, str]],
    steps: int = 120,
    stage_key: str = "real_image_cfm",
) -> None:
    """Align caption paraphrases and separate distinct shapes via attribute-aware contrastive loss."""
    n_pairs = len(real_pairs)
    if n_pairs <= 1 or stage_key not in model.stage_embed_deltas:
        return
    use_compositional = False  # v55-v5: preserve v55.pt canonical StageEmbedDelta; use post-backbone TextCondAdapter
    delta_mod = model.stage_embed_deltas[stage_key]
    for dp in delta_mod.parameters():
        dp.requires_grad = True

    if not use_compositional:
        cached_caps = torch.tensor(
            [encode_text_utf8_chunk(p[1], seq_len=56) for p in real_pairs],
            dtype=torch.long,
        )
        d_opt = torch.optim.AdamW(delta_mod.parameters(), lr=0.04, weight_decay=1e-4)
        cap_targets = torch.arange(n_pairs, dtype=torch.long)
        eye_mask = 1.0 - torch.eye(n_pairs, dtype=torch.float32)
        for _ in range(steps):
            d_opt.zero_grad(set_to_none=True)
            emb = model.identify("text", cached_caps, stage_key=stage_key)["embedding"]
            cos_m = emb @ emb.t()
            off_diag = (cos_m * eye_mask).pow(2).sum() / max(1.0, float(n_pairs * (n_pairs - 1)))
            c_loss = F.cross_entropy(cos_m * 16.0, cap_targets) + 4.0 * off_diag
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(delta_mod.parameters(), 2.0)
            d_opt.step()
        for dp in delta_mod.parameters():
            dp.requires_grad = False
        return

    # Compositional paraphrase + attribute-aware contrastive alignment (1 random paraphrase + anchor per image per step)
    raw_caps = torch.tensor(
        [encode_text_utf8_chunk(p[1], seq_len=56) for p in real_pairs],
        dtype=torch.long,
    )
    paraphrase_banks: List[torch.Tensor] = []
    attrs: List[Tuple[str, str]] = []
    for _, cap in real_pairs:
        _, sh, st = _parse_shape_style_caption(cap)
        attrs.append((sh, st))
        phs = _expand_caption_paraphrases(cap)
        paraphrase_banks.append(
            torch.tensor([encode_text_utf8_chunk(ph, seq_len=56) for ph in phs], dtype=torch.long)
        )

    target_sim = torch.zeros((n_pairs, n_pairs), dtype=torch.float32)
    for i in range(n_pairs):
        si, ti = attrs[i]
        for j in range(n_pairs):
            if i == j:
                target_sim[i, j] = 1.0
            else:
                sj, tj = attrs[j]
                sim = 0.0
                if si and si == sj:
                    sim += 0.08
                if ti and ti == tj:
                    sim += 0.08
                target_sim[i, j] = sim
    diff_mask = 1.0 - torch.eye(n_pairs, dtype=torch.float32)
    cap_targets = torch.arange(n_pairs, dtype=torch.long)

    d_opt = torch.optim.AdamW(delta_mod.parameters(), lr=0.04, weight_decay=1e-4)
    loc_rng = random.Random(42)
    eff_steps = max(steps, 220)
    cached_raw_emb = None
    for st_i in range(eff_steps):
        d_opt.zero_grad(set_to_none=True)
        # Alternate between raw captions and random natural paraphrases to keep step cost at n_pairs
        if st_i % 3 == 0:
            tok_batch = raw_caps
        else:
            tok_batch = torch.stack(
                [bk[loc_rng.randrange(bk.size(0))] for bk in paraphrase_banks], dim=0
            )
        emb = model.identify("text", tok_batch, stage_key=stage_key)["embedding"]
        cos_m = emb @ emb.t()
        attr_loss = ((cos_m - target_sim) * diff_mask).pow(2).sum() / max(1.0, float(n_pairs * (n_pairs - 1)))
        ce_loss = F.cross_entropy(cos_m * 14.0, cap_targets)
        c_loss = ce_loss + 3.0 * attr_loss
        if st_i % 3 == 0:
            cached_raw_emb = emb.detach()
        elif cached_raw_emb is not None:
            align_loss = (1.0 - (emb * cached_raw_emb).sum(dim=-1)).pow(2).mean()
            c_loss = c_loss + 3.5 * align_loss
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(delta_mod.parameters(), 2.0)
        d_opt.step()
    for dp in delta_mod.parameters():
        dp.requires_grad = False




def train_stage_cond_adapter(
    model: GutenbergStemDNA,
    real_pairs: List[Tuple[torch.Tensor, str]],
    stage_key: str = "native_768_cfm",
    steps: int = 600,
    lr: float = 3e-3,
) -> Tuple[float, float]:
    """Train post-backbone TextCondAdapter to map paraphrases onto canonical v55.pt cond anchors."""
    n_pairs = len(real_pairs)
    if n_pairs <= 1:
        return 1.0, 1.0
    adapter = model.ensure_stage_cond_adapter(stage_key)
    model.eval()
    for p in adapter.parameters():
        p.requires_grad = True

    raw_toks = torch.tensor(
        [encode_text_utf8_chunk(p[1], seq_len=56) for p in real_pairs],
        dtype=torch.long,
    )
    with torch.no_grad():
        anchor_embs = F.normalize(
            model.identify("text", raw_toks, stage_key=stage_key)["embedding"].detach(),
            dim=-1,
        )

    para_tok_list: List[torch.Tensor] = []
    para_target_idx: List[int] = []
    for idx, (_, cap) in enumerate(real_pairs):
        for ph in _expand_caption_paraphrases(cap):
            para_tok_list.append(torch.tensor(encode_text_utf8_chunk(ph, seq_len=56), dtype=torch.long))
            para_target_idx.append(idx)
    para_toks = torch.stack(para_tok_list, dim=0)
    para_targets = torch.tensor(para_target_idx, dtype=torch.long)
    with torch.no_grad():
        para_base_embs = F.normalize(
            model.identify("text", para_toks, stage_key=stage_key)["embedding"].detach(),
            dim=-1,
        )

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    for st in range(1, max(1, steps) + 1):
        opt.zero_grad(set_to_none=True)
        # Anchor preservation on canonical strings
        out_raw = adapter(anchor_embs, raw_toks)
        anchor_loss = F.mse_loss(out_raw, anchor_embs) + 2.0 * (1.0 - (out_raw * anchor_embs).sum(dim=-1)).mean()

        # Paraphrase-to-anchor alignment + contrastive separation
        out_para = adapter(para_base_embs, para_toks)
        tgt_emb = anchor_embs[para_targets]
        align_loss = F.mse_loss(out_para, tgt_emb) + 2.0 * (1.0 - (out_para * tgt_emb).sum(dim=-1)).mean()
        logits = (out_para @ anchor_embs.t()) * 18.0
        ce_loss = F.cross_entropy(logits, para_targets)

        loss = 1.0 * anchor_loss + 4.0 * align_loss + ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        sched.step()

    for p in adapter.parameters():
        p.requires_grad = False
    with torch.no_grad():
        raw_cos = float((adapter(anchor_embs, raw_toks) * anchor_embs).sum(dim=-1).mean().item())
        para_out = adapter(para_base_embs, para_toks)
        para_cos = float((para_out * anchor_embs[para_targets]).sum(dim=-1).mean().item())
    return raw_cos, para_cos


def _refresh_stage_id_head(
    model: GutenbergStemDNA,
    rows: List[Dict[str, Any]],
    stage_key: str,
    steps: int = 160,
    lr: float = 0.05,
) -> float:
    """Fast linear-probe refresh on stage_id_heads[stage_key] after stage_embed_deltas updates."""
    if stage_key not in model.stage_id_heads or not rows:
        return 0.0
    train_rows = [r for r in rows if r.get("split") == "train"] or rows[:-16] or rows
    prompt_tokens = torch.tensor([r["prompt_ids"] for r in train_rows], dtype=torch.long)
    labels = torch.tensor([r["label"] for r in train_rows], dtype=torch.long)
    head = model.stage_id_heads[stage_key]
    model.eval()
    with torch.no_grad():
        emb = model.identify("text", prompt_tokens, stage_key=stage_key)["embedding"].detach()
    head.weight.requires_grad = True
    opt = torch.optim.AdamW([head.weight], lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = head(emb)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
    head.weight.requires_grad = False
    eval_rows = [r for r in rows if r.get("split") == "eval"] or rows[-16:]
    ev_toks = torch.tensor([r["prompt_ids"] for r in eval_rows], dtype=torch.long)
    ev_labs = torch.tensor([r["label"] for r in eval_rows], dtype=torch.long)
    with torch.no_grad():
        ev_logits = model.identify("text", ev_toks, stage_key=stage_key)["logits"]
        ev_acc = float((ev_logits.argmax(dim=-1) == ev_labs).float().mean().item())
    return ev_acc


def _augment_canonical_pairs(
    real_pairs: List[Tuple[torch.Tensor, str]],
    aug_factor: int = 4,
    seed: int = 42,
) -> List[Tuple[torch.Tensor, str]]:
    """Cheap CPU-side spatial augmentations (small shifts, scales, rotations) on white 1.0 bg."""
    if aug_factor <= 1 or not real_pairs:
        return list(real_pairs)
    g = torch.Generator().manual_seed(seed)
    out_pairs: List[Tuple[torch.Tensor, str]] = list(real_pairs)
    for k in range(1, aug_factor):
        for img, cap in real_pairs:
            x = img.unsqueeze(0)
            angle = float((torch.rand(1, generator=g).item() - 0.5) * 5.0) * math.pi / 180.0
            scale = 1.0 + float((torch.rand(1, generator=g).item() - 0.5) * 0.06)
            tx = float((torch.rand(1, generator=g).item() - 0.5) * 0.04)
            ty = float((torch.rand(1, generator=g).item() - 0.5) * 0.04)
            ca = math.cos(angle) / scale
            sa = math.sin(angle) / scale
            theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=x.dtype)
            grid = F.affine_grid(theta, x.size(), align_corners=False)
            x_inv = 1.0 - x
            x_aug_inv = F.grid_sample(x_inv, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            x_aug = (1.0 - x_aug_inv).clamp(0.0, 1.0).squeeze(0)
            out_pairs.append((x_aug, cap))
    return out_pairs



class _HRResBlock256(nn.Module):
    def __init__(self, channels: int, num_groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class _HybridUpStage256(nn.Module):
    """Bilinear for inner 3D shading stages (32->64->128); Nearest for final 256px wireframe crispness."""

    def __init__(self, in_ch: int, out_ch: int, mode: str = "bilinear", num_groups: int = 8):
        super().__init__()
        if mode == "bilinear":
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        elif mode == "nearest":
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
        else:
            raise ValueError(f"Unsupported upsample mode: {mode}")
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.res = _HRResBlock256(out_ch, num_groups=num_groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.conv(self.up(x)))


class HRVAE256(nn.Module):
    """
    v50 8x Hybrid HR-VAE (256x256 -> 32x32, 32ch latent) for Ryzen 5 4600G:
      - Narrow 16ch outer blocks keep 256x256 FP32 activations (4.0 MiB/sample) inside one 4 MB CCX L3 slice.
      - Widens to 32ch (128x128) and 48ch (64x64 / 32x32) with GroupNorm(8).
      - Hybrid Decoder: Bilinear (32->64->128) + Nearest (128->256) + AlphaGatedDecoderHead(bg=1.0).
      - 2x2 patchify yields 16x16 = 256 CFM tokens (dim=128), matching 128x128 QK^T attention cost.
    """

    def __init__(
        self,
        img_channels: int = 3,
        latent_dim: int = 32,
        ch_256: int = 16,
        ch_128: int = 32,
        ch_64: int = 48,
        ch_32: int = 48,
        norm_groups: int = 8,
        use_alpha_head: bool = True,
    ):
        super().__init__()
        self.img_channels = img_channels
        self.latent_dim = latent_dim
        self.downsample_factor = 8
        self.use_alpha_head = use_alpha_head
        self.register_buffer("latent_mean", torch.zeros(1, latent_dim, 1, 1))
        self.register_buffer("latent_std", torch.ones(1, latent_dim, 1, 1))

        # Encoder: 256 -> 128 -> 64 -> 32
        self.enc_stem = nn.Sequential(
            nn.Conv2d(img_channels, ch_256, kernel_size=3, padding=1),
            _HRResBlock256(ch_256, num_groups=norm_groups),
        )
        self.enc_128 = nn.Sequential(
            nn.Conv2d(ch_256, ch_128, kernel_size=3, stride=2, padding=1),
            _HRResBlock256(ch_128, num_groups=norm_groups),
        )
        self.enc_64 = nn.Sequential(
            nn.Conv2d(ch_128, ch_64, kernel_size=3, stride=2, padding=1),
            _HRResBlock256(ch_64, num_groups=norm_groups),
        )
        self.enc_32 = nn.Sequential(
            nn.Conv2d(ch_64, ch_32, kernel_size=3, stride=2, padding=1),
            _HRResBlock256(ch_32, num_groups=norm_groups),
        )
        self.enc_stats = nn.Sequential(
            nn.GroupNorm(norm_groups, ch_32),
            nn.SiLU(),
            nn.Conv2d(ch_32, latent_dim * 2, kernel_size=3, padding=1),
        )

        # Decoder: 32 -> 64 (bilinear) -> 128 (bilinear) -> 256 (nearest)
        self.dec_in = nn.Sequential(
            nn.Conv2d(latent_dim, ch_32, kernel_size=3, padding=1),
            _HRResBlock256(ch_32, num_groups=norm_groups),
        )
        self.dec_up64 = _HybridUpStage256(ch_32, ch_64, mode="bilinear", num_groups=norm_groups)
        self.dec_up128 = _HybridUpStage256(ch_64, ch_128, mode="bilinear", num_groups=norm_groups)
        self.dec_up256 = _HybridUpStage256(ch_128, ch_256, mode="nearest", num_groups=norm_groups)
        self.alpha_head = AlphaGatedDecoderHead(ch_256, img_channels=img_channels, bg_value=1.0)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_32(self.enc_64(self.enc_128(self.enc_stem(x))))
        mu, logvar = self.enc_stats(h).chunk(2, dim=1)
        return mu, logvar.clamp(-10.0, 10.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return mu

    def normalize_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_mean) / self.latent_std.clamp(min=1e-4)

    def unnormalize_latent(self, z_norm: torch.Tensor) -> torch.Tensor:
        if z_norm.dim() == 3:
            b, n, d = z_norm.shape
            side = int(round(math.sqrt(n)))
            z_norm = z_norm.transpose(1, 2).contiguous().view(b, d, side, side)
        return z_norm * self.latent_std.clamp(min=1e-4) + self.latent_mean

    def decode_with_alpha(self, z: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if z.dim() == 3:
            b, n, d = z.shape
            side = int(round(math.sqrt(n)))
            z = z.transpose(1, 2).contiguous().view(b, d, side, side)
        h = self.dec_up256(self.dec_up128(self.dec_up64(self.dec_in(z))))
        return self.alpha_head(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.decode_with_alpha(z)
        return out

    def forward_with_alpha(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon, alpha, rgb = self.decode_with_alpha(z)
        return recon, alpha, rgb, z, mu, logvar

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        recon, _, _, z, mu, logvar = self.forward_with_alpha(x)
        return recon, z, mu, logvar


class ModelEMA:
    """CPU-friendly Exponential Moving Average for trainable parameters only."""

    def __init__(self, module: nn.Module, decay: float = 0.995, start_step: int = 1000):
        self.decay = decay
        self.start_step = start_step
        self.shadow = {
            name: param.detach().clone()
            for name, param in module.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, module: nn.Module, step: int) -> None:
        if step < self.start_step:
            for name, param in module.named_parameters():
                if name in self.shadow:
                    self.shadow[name].copy_(param.detach())
            return
        for name, param in module.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, module: nn.Module) -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        for name, param in module.named_parameters():
            if name in self.shadow:
                backup[name] = param.detach().clone()
                param.copy_(self.shadow[name])
        return backup

    @torch.no_grad()
    def restore(self, module: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        for name, param in module.named_parameters():
            if name in backup:
                param.copy_(backup[name])


def pretrain_real_image_cfm64(
    model: GutenbergStemDNA,
    real_pairs: List[Tuple[torch.Tensor, str]],
    steps: int = 600,
    batch_size: int = 9,
    lr: float = 5e-3,
    rng: Optional[random.Random] = None,
    stage_key: str = "real_image_cfm",
    use_96: bool = False,
    target_res: int = 0,
    aug_factor: int = 1,
) -> Tuple[float, float]:
    """
    Phase 16.1: Train cfm_latent_64_head directly on curated real (image, caption) pairs
    using frozen vae_2d_64 latents (80% pure T2I, 20% channel-wise I2I, 10% CFG null-prompt dropout),
    then freeze cfm_latent_64_head so Phase A classification does not overwrite real-image weights.
    """
    if rng is None:
        rng = random.Random(42)
    res = target_res if target_res in {64, 96, 128, 256, 384, 512, 768} else (96 if use_96 else 64)
    vae_mod = model.vae_2d_768_hr if res == 768 else (model.vae_2d_512_hr if res == 512 else (model.vae_2d_384_hr if res == 384 else (model.vae_2d_256_hr if res == 256 else (model.vae_2d_128_hr if res == 128 else (model.vae_2d_96_hr if res == 96 else model.vae_2d_64_hr)))))
    cfm_head = model.cfm_latent_768_hr_head if res == 768 else (model.cfm_latent_512_hr_head if res == 512 else (model.cfm_latent_384_hr_head if res == 384 else (model.cfm_latent_256_hr_head if res == 256 else (model.cfm_latent_128_hr_head if res == 128 else (model.cfm_latent_96_hr_head if res == 96 else model.cfm_latent_64_hr_head)))))
    cfm_tag = f"Real-CFM-{res}-HR"
    ds_factor = getattr(vae_mod, "downsample_factor", 4)
    n_tok = (res // ds_factor) * (res // ds_factor)
    model.train()
    for p in cfm_head.parameters():
        p.requires_grad = True
    if aug_factor > 1:
        real_pairs = _augment_canonical_pairs(real_pairs, aug_factor=aug_factor, seed=42)
    opt = torch.optim.AdamW(cfm_head.parameters(), lr=lr, weight_decay=1e-4)
    eta_min = min(1e-4, lr * 0.125)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=eta_min)
    ema_start = max(1, int(round(steps * 0.625)))  # 1000 for 1600 steps
    ema = ModelEMA(cfm_head, decay=0.995, start_step=ema_start)

    last_mse = 1.0
    n_pairs = len(real_pairs)
    import hashlib
    cache_dir = Path.cwd() / "datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    vae_sig = hashlib.sha1(
        b"".join(p.detach().cpu().numpy().tobytes()[:128] for p in vae_mod.parameters())
        + f"|{res}|{n_pairs}|".encode("utf-8")
        + "|".join(p[1] for p in real_pairs[:8]).encode("utf-8")
    ).hexdigest()[:12]
    latent_cache_path = cache_dir / f"vae_latent_cache_{res}x{res}_{n_pairs}_{vae_sig}.pt"
    cached_caps = torch.tensor(
        [encode_text_utf8_chunk(p[1], seq_len=56) for p in real_pairs],
        dtype=torch.long,
    )
    with torch.no_grad():
        cached_conds = model.encode_cfm_text_cond(cached_caps, stage_key=stage_key).detach()
        paraphrase_conds: Optional[List[torch.Tensor]] = None
        if res == 768 and stage_key == "native_768_cfm":
            paraphrase_conds = []
            for p_idx, (_, cap_str) in enumerate(real_pairs):
                phs = _expand_caption_paraphrases(cap_str)
                ptoks = torch.tensor([encode_text_utf8_chunk(ph, seq_len=56) for ph in phs], dtype=torch.long)
                pemb = model.encode_cfm_text_cond(ptoks, stage_key=stage_key).detach()
                paraphrase_conds.append(pemb)
    if latent_cache_path.exists():
        cache_obj = torch.load(latent_cache_path, map_location="cpu", weights_only=False)
        cached_ztok = cache_obj["cached_ztok"]
        print(f"  [{cfm_tag} Cache Hit] Loaded pre-computed frozen latents -> {latent_cache_path.name} (refreshed decorrelated conds)")
    else:
        with torch.no_grad():
            cached_imgs = torch.stack([p[0] for p in real_pairs], dim=0)
            mu_all, _ = vae_mod.encode(cached_imgs)
            cached_ztok = vae_mod.normalize_latent(mu_all).flatten(2).transpose(1, 2).detach()
        torch.save({"cached_conds": cached_conds, "cached_ztok": cached_ztok}, latent_cache_path)
        print(f"  [{cfm_tag} Cached] Saved pre-computed frozen latents -> {latent_cache_path.name}")

    for st in range(1, max(1, steps) + 1):
        if n_pairs <= batch_size:
            idxs = list(range(n_pairs))
        else:
            idxs = [rng.randrange(n_pairs) for _ in range(max(1, batch_size))]
        if paraphrase_conds is not None:
            cond_list = []
            for idx_i in idxs:
                p_bank = paraphrase_conds[idx_i]
                if p_bank.size(0) > 1 and rng.random() < 0.45:
                    c_pick = p_bank[rng.randrange(1, p_bank.size(0))]
                else:
                    c_pick = p_bank[0]
                if rng.random() < 0.30:
                    c_pick = F.normalize(c_pick + torch.randn_like(c_pick) * 0.008, dim=-1)
                cond_list.append(c_pick)
            cond = torch.stack(cond_list, dim=0)
        else:
            cond = cached_conds[idxs]
        z_tok = cached_ztok[idxs]
        drop_mask = (torch.rand(cond.size(0), 1) < 0.10).to(cond.dtype)
        cond = cond * (1.0 - drop_mask)
        if rng.random() < 0.20:
            ref_tok = z_tok + torch.randn_like(z_tok) * 0.05
        else:
            ref_tok = None

        t_cfm = torch.rand(cond.size(0), 1)
        x0_z = torch.randn_like(z_tok) * (0.05 if res >= 768 else 0.25)
        xt_z = (1.0 - t_cfm).unsqueeze(-1) * x0_z + t_cfm.unsqueeze(-1) * z_tok
        v_pred = cfm_head(xt_z, t_cfm, cond, ref_cond=ref_tok)
        v_target = z_tok - x0_z
        raw_mse = F.mse_loss(v_pred, v_target)
        t_weight = (0.85 + 0.55 * ((t_cfm >= 0.35) & (t_cfm <= 0.90)).to(z_tok.dtype)).unsqueeze(-1)
        weighted_mse = torch.mean(t_weight * (v_pred - v_target).pow(2))
        lat_grad_l1 = z_tok.new_zeros(())
        lat_sobel_l1 = z_tok.new_zeros(())
        side = int(round(math.sqrt(n_tok)))
        if side * side == n_tok and side >= 4:
            z_pred = x0_z + v_pred
            z_pred_2d = z_pred.transpose(1, 2).view(z_tok.size(0), -1, side, side)
            z_gt_2d = z_tok.transpose(1, 2).view(z_tok.size(0), -1, side, side)
            lat_gx = F.l1_loss(z_pred_2d[:, :, :, 1:] - z_pred_2d[:, :, :, :-1], z_gt_2d[:, :, :, 1:] - z_gt_2d[:, :, :, :-1])
            lat_gy = F.l1_loss(z_pred_2d[:, :, 1:, :] - z_pred_2d[:, :, :-1, :], z_gt_2d[:, :, 1:, :] - z_gt_2d[:, :, :-1, :])
            lat_grad_l1 = 0.5 * (lat_gx + lat_gy)
            if res >= 512:
                c_lat = z_pred_2d.size(1)
                kx = z_pred_2d.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3).expand(c_lat, 1, 3, 3)
                ky = z_pred_2d.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3).expand(c_lat, 1, 3, 3)
                sx_p = F.conv2d(z_pred_2d, kx, padding=1, groups=c_lat)
                sx_g = F.conv2d(z_gt_2d, kx, padding=1, groups=c_lat)
                sy_p = F.conv2d(z_pred_2d, ky, padding=1, groups=c_lat)
                sy_g = F.conv2d(z_gt_2d, ky, padding=1, groups=c_lat)
                lat_sobel_l1 = 0.5 * (F.l1_loss(sx_p, sx_g) + F.l1_loss(sy_p, sy_g))
        cfm_loss = weighted_mse + 0.15 * lat_grad_l1 + (0.20 * lat_sobel_l1 if res >= 512 else 0.0)

        opt.zero_grad(set_to_none=True)
        cfm_loss.backward()
        torch.nn.utils.clip_grad_norm_(cfm_head.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(cfm_head, st)
        last_mse = float(raw_mse.item())
        if st == 1 or st % 60 == 0 or st == steps:
            cur_lr = sched.get_last_lr()[0]
            print(f"    [{cfm_tag} {st:>4}/{steps}] lr={cur_lr:.6f} | real_cfm_mse={last_mse:.4f}")

        if st % 200 == 0 or st == steps:
            backup = ema.apply_to(cfm_head)
            cfm_head.eval()
            with torch.no_grad():
                t_eval = torch.full((cached_conds.size(0), 1), 0.5)
                x0_eval = torch.zeros_like(cached_ztok)
                xt_eval = 0.5 * x0_eval + 0.5 * cached_ztok
                v_eval = cfm_head(xt_eval, t_eval, cached_conds, ref_cond=None)
                ema_mse = float(F.mse_loss(v_eval, cached_ztok - x0_eval).item())
                z_s_eval = cfm_head.sample(
                    cached_conds[0:1], n_tokens=n_tok, steps=12, watermark=False, solver="heun",
                    cfg_scale=1.6, latent_clamp=2.2, norm_rescale=True,
                )
                s_std_eval = float(vae_mod.decode(vae_mod.unnormalize_latent(z_s_eval))[0].std().item())
            cur_lr = sched.get_last_lr()[0]
            print(f"    [{cfm_tag} EMA {st:>4}/{steps}] lr={cur_lr:.6f} | ema_cfm_mse={ema_mse:.4f} | sample_std={s_std_eval:.3f}")
            if st < steps:
                ema.restore(cfm_head, backup)
                cfm_head.train()
            else:
                last_mse = ema_mse
                print(f"  [{cfm_tag} EMA] Applied final EMA weights for checkpoint save.")

    for p in cfm_head.parameters():
        p.requires_grad = False
    model.eval()
    with torch.no_grad():
        s_cond = cached_conds[0:1]
        z_s = cfm_head.sample(
            s_cond, n_tokens=n_tok, steps=12, watermark=False, solver="heun", cfg_scale=1.6, latent_clamp=2.2, norm_rescale=True
        )
        im_s = vae_mod.decode(vae_mod.unnormalize_latent(z_s))[0]
        s_std = float(im_s.std().item())
    head_name = 'cfm_latent_768_hr_head' if res == 768 else ('cfm_latent_512_hr_head' if res == 512 else ('cfm_latent_384_hr_head' if res == 384 else ('cfm_latent_256_hr_head' if res == 256 else ('cfm_latent_128_hr_head' if res == 128 else ('cfm_latent_96_hr_head' if res == 96 else 'cfm_latent_64_hr_head')))))
    print(f"  [{cfm_tag} Complete] Frozen {head_name} (pairs={n_pairs}) | ema_cfm_mse={last_mse:.4f} | sample_std={s_std:.3f}")
    return last_mse, s_std


def _synthesize_bootstrap_real_64(count: int = 8, size: int = 64) -> List[torch.Tensor]:
    """Synthesize diverse multi-tone gradient/texture images if no curated_jsonl exists yet."""
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, size),
        torch.linspace(0.0, 1.0, size),
        indexing="ij",
    )
    imgs: List[torch.Tensor] = []
    for i in range(count):
        ang = (i + 1) * 0.65
        r = 0.5 + 0.45 * torch.sin(xx * (3.0 + i * 0.4) + ang)
        g = 0.5 + 0.45 * torch.cos(yy * (2.5 + i * 0.35) - ang)
        b = 0.5 + 0.45 * torch.sin((xx + yy) * 4.0 + i)
        rad = torch.exp(-((xx - 0.5).pow(2) + (yy - 0.5).pow(2)) / (0.08 + 0.02 * (i % 4)))
        img = torch.stack([r * (0.4 + 0.6 * rad), g * (0.4 + 0.6 * rad), b], dim=0).clamp(0.0, 1.0)
        imgs.append(img)
    return imgs


def _compute_contrast_edge_mask(imgs: torch.Tensor) -> torch.Tensor:
    """Background-agnostic foreground/stroke mask (works on both white-bg line art and dark-bg grids)."""
    border = torch.cat([imgs[:, :, 0, :], imgs[:, :, -1, :], imgs[:, :, :, 0], imgs[:, :, :, -1]], dim=-1)
    bg_color = border.median(dim=-1).values.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
    diff = torch.abs(imgs - bg_color).amax(dim=1, keepdim=True)
    dx = F.pad(torch.abs(imgs[:, :, :, 1:] - imgs[:, :, :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(imgs[:, :, 1:, :] - imgs[:, :, :-1, :]), (0, 0, 0, 1))
    edge = (dx + dy).amax(dim=1, keepdim=True)
    return ((diff > 0.12) | (edge > 0.10)).float()


def _compute_shadow_and_edge_masks(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Separate hard strokes/edges (diff>0.12 or edge>0.10) from soft shadow/shading bands (0.02<diff<=0.12)."""
    border = torch.cat([imgs[:, :, 0, :], imgs[:, :, -1, :], imgs[:, :, :, 0], imgs[:, :, :, -1]], dim=-1)
    bg_color = border.median(dim=-1).values.unsqueeze(-1).unsqueeze(-1)
    diff = torch.abs(imgs - bg_color).amax(dim=1, keepdim=True)
    dx = F.pad(torch.abs(imgs[:, :, :, 1:] - imgs[:, :, :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(imgs[:, :, 1:, :] - imgs[:, :, :-1, :]), (0, 0, 0, 1))
    edge = (dx + dy).amax(dim=1, keepdim=True)
    hard_mask = ((diff > 0.12) | (edge > 0.10)).float()
    shadow_band = ((diff > 0.02) & (diff <= 0.12) & (hard_mask < 0.5)).float()
    return hard_mask, shadow_band


def pretrain_causal_vae_64(
    model: GutenbergStemDNA,
    steps: int = 260,
    lr: float = 5e-3,
    curated_jsonl: Optional[Path] = None,
    real_only: bool = False,
    use_hr: bool = False,
    use_96: bool = False,
    target_res: int = 0,
) -> Tuple[float, float, float]:
    """
    Pre-converge 64x64 or 96x96 VAE (8x8 standard or PixelShuffle HR)
    using edge/contrast-weighted + gradient L1 loss.
    """
    target_sz = target_res if target_res in {64, 96, 128} else (96 if use_96 else 64)
    vae_mod = model.vae_2d_128_hr if target_sz == 128 else (model.vae_2d_96_hr if target_sz == 96 else (model.vae_2d_64_hr if use_hr else model.vae_2d_64))
    vae_tag = f"VAE-{target_sz}-HR" if (use_hr or target_sz > 64) else "VAE-64"
    vae_mod.train()
    for p in vae_mod.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(vae_mod.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.15)
    real_imgs = load_curated_real_images_64(curated_jsonl, max_items=64, target_size=target_sz)
    boot_count = 0
    if not real_imgs:
        real_imgs = _synthesize_bootstrap_real_64(count=8, size=target_sz)
        boot_count = len(real_imgs)
    if real_only and boot_count == 0:
        all_imgs = torch.stack(real_imgs, dim=0)
        n_shapes = 0
    else:
        shape_imgs = [torch.tensor(render_spatial_grid(c, size=target_sz), dtype=torch.float32) for c in range(8)]
        all_imgs = torch.stack(real_imgs + shape_imgs, dim=0)
        n_shapes = len(shape_imgs)

    fg_mask, shadow_mask = _compute_shadow_and_edge_masks(all_imgs)
    pix_weight = 1.0 + 8.0 * fg_mask + 4.0 * shadow_mask  # 9x hard strokes, 5x soft shadows/shading, 1x bg

    edge_alpha_crit = EdgeAndAlphaLoss(edge_weight=1.5, alpha_weight=2.0) if getattr(vae_mod, "use_alpha_head", False) else None
    recon_mse_val = 1.0
    fg_mse_val = 1.0
    for st in range(1, max(1, steps) + 1):
        opt.zero_grad(set_to_none=True)
        if edge_alpha_crit is not None:
            recon, pred_alpha, _, z, mu, logvar = vae_mod.forward_with_alpha(all_imgs)
            ea_loss, _ = edge_alpha_crit(recon, pred_alpha, all_imgs)
        else:
            recon, z, mu, logvar = vae_mod(all_imgs)
            ea_loss = 0.0
        w_mse = torch.mean(pix_weight * (recon - all_imgs).pow(2))
        w_l1 = torch.mean(pix_weight * torch.abs(recon - all_imgs))
        gx_r = recon[:, :, :, 1:] - recon[:, :, :, :-1]
        gx_a = all_imgs[:, :, :, 1:] - all_imgs[:, :, :, :-1]
        gy_r = recon[:, :, 1:, :] - recon[:, :, :-1, :]
        gy_a = all_imgs[:, :, 1:, :] - all_imgs[:, :, :-1, :]
        grad_l1 = 0.5 * (F.l1_loss(gx_r, gx_a) + F.l1_loss(gy_r, gy_a))
        pyr_2 = F.l1_loss(F.avg_pool2d(recon, 2), F.avg_pool2d(all_imgs, 2))
        pyr_4 = F.l1_loss(F.avg_pool2d(recon, 4), F.avg_pool2d(all_imgs, 4))
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss = w_mse + 0.5 * w_l1 + 0.20 * grad_l1 + 0.25 * pyr_2 + 0.25 * pyr_4 + 0.15 * ea_loss + 1e-4 * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae_mod.parameters(), 1.0)
        opt.step()
        sched.step()
        if st == 1 or st % 45 == 0 or st == steps:
            with torch.no_grad():
                recon_mse_val = float(F.mse_loss(recon, all_imgs).item())
                fg_mse_val = float(((recon - all_imgs).pow(2) * fg_mask).sum().item() / max(1.0, float(fg_mask.sum().item()) * 3.0))
                print(
                    f"    [{vae_tag} Pretrain {st:>3}/{steps}] w_loss={float(loss.item()):.4f} | "
                    f"recon_mse={recon_mse_val:.4f} | edge_mse={fg_mse_val:.4f} | recon_std={float(recon.std().item()):.3f}"
                )

    vae_mod.eval()
    with torch.no_grad():
        mu, _ = vae_mod.encode(all_imgs)
        l_mean = mu.mean(dim=(0, 2, 3), keepdim=True)
        l_std = mu.std(dim=(0, 2, 3), keepdim=True).clamp(min=0.05)
        vae_mod.latent_mean.copy_(l_mean)
        vae_mod.latent_std.copy_(l_std)
        z_norm = vae_mod.normalize_latent(mu)
        z_std_val = float(z_norm.std().item())
    for p in vae_mod.parameters():
        p.requires_grad = False
    src_tag = f"boot={boot_count}" if boot_count > 0 else f"real={len(real_imgs)}"
    vmod_name = 'vae_2d_128_hr' if target_sz == 128 else ('vae_2d_96_hr' if target_sz == 96 else ('vae_2d_64_hr' if use_hr else 'vae_2d_64'))
    print(f"  [{vae_tag} Pretrain Complete] Frozen {vmod_name} ({src_tag}, shapes={n_shapes}) | recon_mse={recon_mse_val:.4f} | edge_mse={fg_mse_val:.4f} | norm_z_std={z_std_val:.3f}")
    return recon_mse_val, fg_mse_val, z_std_val


def pretrain_cfm_latent_64(
    model: GutenbergStemDNA,
    train_rows: List[Dict[str, Any]],
    steps: int = 200,
    batch_size: int = 8,
    lr: float = 4e-3,
    rng: Optional[random.Random] = None,
) -> Tuple[float, float]:
    """
    Phase 15.1: Decoupled pre-convergence for cfm_latent_64_head against frozen
    64x64 VAE latents (T2I + 50% channel-wise I2I + 10% CFG null-prompt dropout),
    ensuring non-zero 64x64 generation before Phase A classification gate can stop early.
    """
    if rng is None:
        rng = random.Random(42)
    model.train()
    for p in model.cfm_latent_64_head.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.cfm_latent_64_head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.15)

    last_mse = 1.0
    for st in range(1, max(1, steps) + 1):
        prompt_tokens, _, labels, _, _ = sample_chunk_batch(train_rows, batch_size, rng)
        with torch.no_grad():
            id_out = model.identify("text", prompt_tokens, stage_key="real_image_prep")
            cond = id_out["embedding"].detach()
            if rng.random() < 0.10:
                cond = torch.zeros_like(cond)
            imgs_t = torch.tensor([render_spatial_grid(int(l.item()), size=64) for l in labels], dtype=torch.float32)
            mu_z, _ = model.vae_2d_64.encode(imgs_t)
            z_tok = model.vae_2d_64.normalize_latent(mu_z).flatten(2).transpose(1, 2)  # (B, 64, 16)
            if rng.random() < 0.50:
                ref_imgs = (imgs_t + torch.randn_like(imgs_t) * 0.04).clamp(0.0, 1.0)
                mu_ref, _ = model.vae_2d_64.encode(ref_imgs)
                ref_tok = model.vae_2d_64.normalize_latent(mu_ref).flatten(2).transpose(1, 2)
            else:
                ref_tok = None

        t_cfm = torch.rand(cond.size(0), 1)
        x0_z = torch.randn_like(z_tok) * 0.25
        xt_z = (1.0 - t_cfm).unsqueeze(-1) * x0_z + t_cfm.unsqueeze(-1) * z_tok
        v_pred = model.cfm_latent_64_head(xt_z, t_cfm, cond, ref_cond=ref_tok)
        cfm_loss = F.mse_loss(v_pred, z_tok - x0_z)

        opt.zero_grad(set_to_none=True)
        cfm_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.cfm_latent_64_head.parameters(), 1.0)
        opt.step()
        sched.step()
        last_mse = float(cfm_loss.item())
        if st == 1 or st % 50 == 0 or st == steps:
            print(f"    [CFM-64 Pretrain {st:>3}/{steps}] cfm64_mse={last_mse:.4f}")

    # Verify non-collapsed 64x64 generation std
    model.eval()
    with torch.no_grad():
        sample_tok = torch.tensor([train_rows[0]["prompt_ids"]], dtype=torch.long)
        s_cond = model.identify("text", sample_tok, stage_key="real_image_prep")["embedding"]
        z64_norm = model.cfm_latent_64_head.sample(
            s_cond, n_tokens=64, steps=8, watermark=True, solver="heun", cfg_scale=2.0, latent_clamp=2.2, norm_rescale=True
        )
        z64 = model.vae_2d_64.unnormalize_latent(z64_norm)
        vae64_img = model.vae_2d_64.decode(z64)[0]
        sample_std = float(vae64_img.std().item())
    model.train()
    print(f"  [CFM-64 Pretrain Complete] cfm64_mse={last_mse:.4f} | sample_vae64_std={sample_std:.3f}")
    return last_mse, sample_std


def run_unit_phase(
    model: GutenbergStemDNA,
    train_rows: List[Dict[str, Any]],
    all_rows: List[Dict[str, Any]],
    unit_key: str,
    max_steps: int,
    eval_every: int,
    target_acc: float,
    early_gate_acc: Optional[float],
    batch_size: int,
    lr: float,
    orth_weight: float,
    rng: random.Random,
    focus_hard_examples: bool = False,
    gen_loss_weight: float = 0.15,
    weight_decay: float = 0.02,
    label_smoothing: float = 0.05,
    vsa_weight: float = 0.02,
    repr_min_weight: float = 0.002,
    dynamic_comp_blend: float = 0.0,
    slot_aux_weight: float = 0.4,
    log_every: int = 10,
    phase_label: str = "Phase",
) -> Tuple[float, float, float, float, int, float]:
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, max_steps), eta_min=lr * 0.2
    )

    start_loss = 0.0
    end_loss = 0.0
    last_orth = 0.0
    init_acc, _, _, _, _ = evaluate_single_unit(model, all_rows, unit_key, skip_gen=True)
    model.train()
    best_acc = init_acc
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    steps_used = 0

    eval_sigs = build_comp_eval_signatures(all_rows) if dynamic_comp_blend > 0.0 else set()
    sample_weights: Optional[List[float]] = (
        compute_hard_example_weights(model, train_rows, unit_key)
        if focus_hard_examples
        else None
    )
    refresh_every = max(10, eval_every * 4)

    warmup_steps = min(15, max(1, max_steps // 10))
    phase_t0 = time.perf_counter()
    window_t0 = phase_t0
    total_tokens_proc = 0
    window_tokens_proc = 0
    last_eval_acc = init_acc
    for step in range(1, max_steps + 1):
        steps_used = step
        if step <= warmup_steps:
            scale = step / float(warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * scale
        if focus_hard_examples and step > 1 and step % refresh_every == 1:
            sample_weights = compute_hard_example_weights(model, train_rows, unit_key)
        optimizer.zero_grad(set_to_none=True)
        if dynamic_comp_blend > 0.0 and rng.random() < dynamic_comp_blend:
            if unit_key == "math_l7_decimal":
                prompt_tokens, full_tokens, labels, imgs, ops_tuple = sample_dynamic_decimal_batch(
                    batch_size, rng, eval_sigs
                )
            else:
                prompt_tokens, full_tokens, labels, imgs, ops_tuple = sample_dynamic_comp_batch(
                    batch_size, rng, eval_sigs
                )
        else:
            prompt_tokens, full_tokens, labels, imgs, ops_tuple = sample_chunk_batch(
                train_rows, batch_size, rng, sample_weights=sample_weights
            )

        mm_mod = MULTIMODAL_UNIT_MODALITY.get(unit_key)
        if mm_mod is not None:
            jitter = 0.05 if rng.random() < 0.5 else 0.0
            if mm_mod == "image":
                mm_x = torch.tensor([render_spatial_grid(int(l.item())) for l in labels], dtype=torch.float32)
                if jitter > 0.0:
                    mm_x = mm_x + torch.randn_like(mm_x) * jitter
                x1 = patchify_image_batch(mm_x, model.config.patch_size)
                cfm_head = model.cfm_image_head
            elif mm_mod == "audio":
                mm_x = torch.tensor([render_audio_spectrogram(int(l.item()), jitter=jitter, rng=rng) for l in labels], dtype=torch.float32)
                x1 = mm_x
                cfm_head = model.cfm_audio_head
            else:  # video
                mm_x = torch.tensor([render_video_clip(int(l.item()), jitter=jitter, rng=rng) for l in labels], dtype=torch.float32)
                x1 = tubeletify_video_batch(mm_x, 2, model.config.patch_size)
                cfm_head = model.cfm_video_head
            step_tokens = int(mm_x.size(0) * x1.size(1))
            id_out = model.identify(mm_mod, mm_x, stage_key=unit_key)
            id_loss = F.cross_entropy(id_out["logits"], labels, label_smoothing=label_smoothing)
            t_cfm = torch.rand(x1.size(0), 1)
            x0 = torch.randn_like(x1) * 0.25
            x_t = (1.0 - t_cfm).unsqueeze(-1) * x0 + t_cfm.unsqueeze(-1) * x1
            v_pred = cfm_head(x_t, t_cfm, id_out["embedding"])
            cfm_loss = F.mse_loss(v_pred, x1 - x0)
            loss = id_loss + 0.5 * cfm_loss
        elif unit_key in {"cross_modal_cfm", "drama_director"}:
            step_tokens = int((prompt_tokens != PAD_ID).sum().item())
            id_out = model.identify("text", prompt_tokens, stage_key=unit_key)
            id_loss = F.cross_entropy(id_out["logits"], labels, label_smoothing=label_smoothing)
            cond = id_out["embedding"]
            # Also blend noisy reference image conditioning on half the steps for I2I/I2V
            if rng.random() < 0.4:
                ref_imgs = torch.tensor([render_spatial_grid(int(l.item())) for l in labels], dtype=torch.float32)
                ref_imgs = (ref_imgs + torch.randn_like(ref_imgs) * 0.05).clamp(0.0, 1.0)
                ref_out = model.identify("image", ref_imgs, stage_key=unit_key)
                cond = l2norm(0.6 * cond + 0.4 * ref_out["embedding"], dim=-1)
            t_cfm = torch.rand(cond.size(0), 1)
            # Align text-driven embedding to frozen Image, Audio, and Video CFM velocity heads
            imgs_t = torch.tensor([render_spatial_grid(int(l.item())) for l in labels], dtype=torch.float32)
            x1_i = patchify_image_batch(imgs_t, model.config.patch_size)
            x0_i = torch.randn_like(x1_i) * 0.25
            xt_i = (1.0 - t_cfm).unsqueeze(-1) * x0_i + t_cfm.unsqueeze(-1) * x1_i
            cfm_i = F.mse_loss(model.cfm_image_head(xt_i, t_cfm, cond), x1_i - x0_i)

            auds_t = torch.tensor([render_audio_spectrogram(int(l.item())) for l in labels], dtype=torch.float32)
            x0_a = torch.randn_like(auds_t) * 0.25
            xt_a = (1.0 - t_cfm).unsqueeze(-1) * x0_a + t_cfm.unsqueeze(-1) * auds_t
            cfm_a = F.mse_loss(model.cfm_audio_head(xt_a, t_cfm, cond), auds_t - x0_a)

            vids_t = torch.tensor([render_video_clip(int(l.item())) for l in labels], dtype=torch.float32)
            x1_v = tubeletify_video_batch(vids_t, 2, model.config.patch_size)
            x0_v = torch.randn_like(x1_v) * 0.25
            xt_v = (1.0 - t_cfm).unsqueeze(-1) * x0_v + t_cfm.unsqueeze(-1) * x1_v
            cfm_v = F.mse_loss(model.cfm_video_head(xt_v, t_cfm, cond), x1_v - x0_v)

            loss = id_loss + 0.45 * ((cfm_i + cfm_a + cfm_v) / 3.0)
        elif unit_key == "vae_latent_bridge":
            step_tokens = int((prompt_tokens != PAD_ID).sum().item())
            id_out = model.identify("text", prompt_tokens, stage_key=unit_key)
            id_loss = F.cross_entropy(id_out["logits"], labels, label_smoothing=label_smoothing)
            cond = id_out["embedding"]
            # 10% null-prompt dropout for Classifier-Free Guidance (CFG)
            if rng.random() < 0.10:
                cond = torch.zeros_like(cond)
            imgs_t = torch.tensor([render_spatial_grid(int(l.item())) for l in labels], dtype=torch.float32)
            with torch.no_grad():
                mu_z, _ = model.vae_2d.encode(imgs_t)
                z_norm = model.vae_2d.normalize_latent(mu_z)
                z_tok = z_norm.flatten(2).transpose(1, 2)  # (B, 16, latent_dim)
            t_cfm = torch.rand(cond.size(0), 1)
            x0_z = torch.randn_like(z_tok) * 0.25
            xt_z = (1.0 - t_cfm).unsqueeze(-1) * x0_z + t_cfm.unsqueeze(-1) * z_tok
            cfm_z = F.mse_loss(model.cfm_latent_head(xt_z, t_cfm, cond), z_tok - x0_z)
            loss = id_loss + 0.75 * cfm_z
        elif unit_key == "real_image_prep":
            step_tokens = int((prompt_tokens != PAD_ID).sum().item())
            id_out = model.identify("text", prompt_tokens, stage_key=unit_key)
            id_loss = F.cross_entropy(id_out["logits"], labels, label_smoothing=label_smoothing)
            cond = id_out["embedding"]
            if rng.random() < 0.10:
                cond = torch.zeros_like(cond)
            imgs_t = torch.tensor([render_spatial_grid(int(l.item()), size=64) for l in labels], dtype=torch.float32)
            with torch.no_grad():
                mu_z, _ = model.vae_2d_64.encode(imgs_t)
                z_tok = model.vae_2d_64.normalize_latent(mu_z).flatten(2).transpose(1, 2)  # (B, 64, 16)
                if rng.random() < 0.50:
                    ref_imgs = (imgs_t + torch.randn_like(imgs_t) * 0.04).clamp(0.0, 1.0)
                    mu_ref, _ = model.vae_2d_64.encode(ref_imgs)
                    ref_tok = model.vae_2d_64.normalize_latent(mu_ref).flatten(2).transpose(1, 2)
                else:
                    ref_tok = None
            t_cfm = torch.rand(cond.size(0), 1)
            x0_z = torch.randn_like(z_tok) * 0.25
            xt_z = (1.0 - t_cfm).unsqueeze(-1) * x0_z + t_cfm.unsqueeze(-1) * z_tok
            cfm_z = F.mse_loss(model.cfm_latent_64_head(xt_z, t_cfm, cond, ref_cond=ref_tok), z_tok - x0_z)
            loss = id_loss + 0.75 * cfm_z
        elif unit_key in {"real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}:
            step_tokens = int((prompt_tokens != PAD_ID).sum().item())
            id_out = model.identify("text", prompt_tokens, stage_key=unit_key)
            loss = F.cross_entropy(id_out["logits"], labels, label_smoothing=label_smoothing)
        else:
            step_tokens = int((prompt_tokens != PAD_ID).sum().item())
            id_out = model.identify("text", prompt_tokens, stage_key=unit_key)
            id_loss = F.cross_entropy(id_out["logits"], labels, label_smoothing=label_smoothing)
            if gen_loss_weight > 0.0:
                step_tokens += int((full_tokens[:, :-1] != PAD_ID).sum().item())
                gen_logits, _ = model.generate_step("text", full_tokens[:, :-1], stage_key=unit_key)
                gen_loss = F.cross_entropy(
                    gen_logits.reshape(-1, model.config.vocab_size),
                    full_tokens[:, 1:].reshape(-1),
                    ignore_index=PAD_ID,
                )
                loss = id_loss + gen_loss_weight * gen_loss
            else:
                loss = id_loss
        total_tokens_proc += step_tokens
        window_tokens_proc += step_tokens

        if imgs is not None:
            img_id = model.identify("image", imgs, stage_key=unit_key)
            loss = loss + 0.5 * F.cross_entropy(img_id["logits"], labels)

        orth = model.total_orthogonality_loss()
        loss = loss + orth_weight * orth
        if ops_tuple is not None and slot_aux_weight > 0.0 and "logits_a" in id_out:
            op_a, op_b, op_mode = ops_tuple
            aux_loss = (
                F.cross_entropy(id_out["logits_a"], op_a)
                + F.cross_entropy(id_out["logits_b"], op_b)
                + 0.5 * F.cross_entropy(id_out["logits_op"], op_mode)
            )
            loss = loss + slot_aux_weight * aux_loss
        if unit_key == "comp_gen" or (unit_key.startswith("math_") and unit_key != "math_l1_addition"):
            if vsa_weight > 0.0:
                loss = loss + vsa_weight * model.total_vsa_decorr_loss()
            if repr_min_weight > 0.0 and "repr_energy" in id_out:
                loss = loss + repr_min_weight * id_out["repr_energy"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        val = float(loss.item())
        if step == 1:
            start_loss = val
        end_loss = val
        last_orth = float(orth.item())

        if step % eval_every == 0 or step == max_steps:
            acc, _, _, _, _ = evaluate_single_unit(model, all_rows, unit_key, skip_gen=True)
            model.train()
            last_eval_acc = acc
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if log_every > 0 and (step % log_every == 0 or step == 1 or step == max_steps or last_eval_acc >= target_acc):
            now = time.perf_counter()
            win_dt = max(1e-6, now - window_t0)
            tok_s = window_tokens_proc / win_dt
            print(
                f"    [{phase_label} Step {step:3d}/{max_steps}] loss={val:.4f} | acc={last_eval_acc:.4f} | tok/s={tok_s:,.1f}",
                flush=True,
            )
            window_t0 = now
            window_tokens_proc = 0

        if step % eval_every == 0 or step == max_steps:
            avg_tok_s = total_tokens_proc / max(1e-6, time.perf_counter() - phase_t0)
            if last_eval_acc >= target_acc:
                return start_loss, end_loss, last_eval_acc, last_orth, steps_used, avg_tok_s
            if early_gate_acc is not None and last_eval_acc >= early_gate_acc and step >= max(20, max_steps // 3):
                return start_loss, end_loss, last_eval_acc, last_orth, steps_used, avg_tok_s

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    avg_tok_s = total_tokens_proc / max(1e-6, time.perf_counter() - phase_t0)
    return start_loss, end_loss, best_acc, last_orth, steps_used, avg_tok_s


def write_curriculum_artifacts(
    eval_dir: Path,
    report_dir: Path,
    run_id: str,
    hw: Dict[str, Any],
    threads: int,
    model: GutenbergStemDNA,
    model_path: Path,
    stage_history: List[Dict[str, Any]],
    final_eval: Dict[str, Any],
    gate_70: float,
    gate_100: float,
) -> Tuple[Path, Path, Path]:
    eval_json = eval_dir / f"curriculum_eval_{run_id}.json"
    eval_csv = eval_dir / f"curriculum_eval_{run_id}.csv"
    report_md = report_dir / f"curriculum_report_{run_id}.md"

    eval_json.write_text(
        json.dumps({"stage_history": stage_history, "final_eval": final_eval}, indent=2),
        encoding="utf-8",
    )

    with eval_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["unit_code", "stage_key", "text_id_accuracy", "text_id_loss", "text_gen_loss", "image_id_accuracy", "eval_latency_ms"])
        for skey, m in final_eval["units"].items():
            writer.writerow([
                m["unit_code"],
                skey,
                m["text_id_accuracy"],
                m["text_id_loss"],
                m["text_gen_loss"],
                m["image_id_accuracy"] if m["image_id_accuracy"] is not None else "",
                m["eval_latency_ms"],
            ])

    size_mb = model_path.stat().st_size / (1024 * 1024) if model_path.exists() else 0.0
    total_params = sum(p.numel() for p in model.parameters())

    lines = [
        f"# Gutenberg StemDNA — 7-Layer Unified Architecture Report v23 ({run_id})",
        "",
        "- **Author**: Juan Carlo Sagre",
        "- **License**: Apache-2.0",
        f"- **Timestamp (UTC)**: {_dt.datetime.now(_dt.timezone.utc).isoformat()}",
        f"- **OS / Arch**: {hw['os']} ({hw['machine']} / family: `{hw['arch_family']}`)",
        f"- **CPU Threads Used**: {threads} (logical detected: {hw['logical_threads']})",
        "- **Architecture Policy**: Training/Re-training = `x86_only` | Inference/Eval = `x86_arm_risc`",
        f"- **Unified 5-Layer Topology**: `{model.config.layer_pattern}` (KV-Cacheless RoPE Retrieval + Decay-Free Surprise SSM)",
        f"- **Stage-Gated Protocol**: `Freeze at {gate_70:.0%}` -> `C-LoRA Refine to {gate_100:.0%}` -> `Combine & Freeze` -> `Modular Expand`",
        f"- **Total Parameters**: {total_params:,} (Expanded LoRA Rank: {model.config.lora_rank}, Blocks/Layer: {model.config.lora_subspaces})",
        f"- **Mean Text ID Accuracy**: **{final_eval['mean_text_id_accuracy']:.4f}**",
        f"- **Trained Model File**: `{model_path.name}` ({size_mb:.2f} MB)",
        "",
        "## Final Retention & Accuracy Across Completed Units",
        "",
        "| Unit | Curriculum / Arithmetic Level | Text ID Acc | Text ID Loss | Text Gen Loss | Image ID Acc | Eval Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, m in final_eval["units"].items():
        img_str = f"{m['image_id_accuracy']:.4f}" if m["image_id_accuracy"] is not None else "—"
        lines.append(
            f"| {m['unit_code']} | {m['description']} | {m['text_id_accuracy']:.4f} | "
            f"{m['text_id_loss']:.4f} | {m['text_gen_loss']:.4f} | {img_str} | {m['eval_latency_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## Unit-by-Unit Gate & Modular Expansion Log",
        "",
        "| Unit | Key | Phase A Acc (Steps) | Phase B C-LoRA Acc (Steps) | Total Params After Freeze |",
        "| :--- | :--- | :---: | :---: | ---: |",
    ])
    for row in stage_history:
        ucode = row.get("unit_code", str(row.get("stage_id", "")))
        pb = (
            f"{row['phase_b_acc']:.4f} ({row['phase_b_steps']})"
            if row["phase_b_steps"] > 0
            else ("Skipped (Hit 100%)" if row["phase_a_acc"] >= 1.0 else "Skipped (<70% Gate)")
        )
        lines.append(
            f"| {ucode} | {row['stage_key']} | {row['phase_a_acc']:.4f} ({row['phase_a_steps']}) | {pb} | {row['total_params_after']:,} |"
        )

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return eval_json, eval_csv, report_md


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint (Windows & Linux Portable)
# ---------------------------------------------------------------------------


def pretrain_vae256_hr(
    model: GutenbergStemDNA,
    epochs: int = 250,
    lr: float = 1.2e-3,
    curated_jsonl: Optional[Path] = None,
    inner_size: int = 240,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 7,
    target_res: int = 256,
) -> Tuple[float, float, float]:
    """
    v50/v51/v52/v53 Ryzen 5 4600G L3-Cache-Aware 256x256 / 384x384 / 512x512 / 768x768 8x Hybrid HR-VAE Training:
      - Uses micro-batch accumulation & channels_last FP32
      - CosineAnnealingLR + ModelEMA (decay=0.995) + EdgeAndAlphaLoss + Tightened FG-MSE & 4x Border Lock
    """
    if epochs <= 0:
        return 0.0, 0.0, 1.0
    res = 768 if int(target_res) == 768 else (512 if int(target_res) == 512 else (384 if int(target_res) == 384 else 256))
    vae_mod = model.vae_2d_768_hr if res == 768 else (model.vae_2d_512_hr if res == 512 else (model.vae_2d_384_hr if res == 384 else model.vae_2d_256_hr))
    vae_tag = f"VAE-{res}-HR"
    vae_mod.to(memory_format=torch.channels_last)
    for p in vae_mod.parameters():
        p.requires_grad = True
    real_imgs = load_curated_real_images_64(curated_jsonl, max_items=64, target_size=res, inner_size=inner_size)
    if not real_imgs:
        real_imgs = _synthesize_bootstrap_real_64(count=8, size=res)
    all_imgs = torch.stack(real_imgs, dim=0)
    n = all_imgs.size(0)
    mb = max(1, min(micro_batch_size, n))
    accum = max(1, grad_accum_steps)

    criterion = EdgeAndAlphaLoss(edge_weight=(2.0 if res >= 512 else 1.5), alpha_weight=(2.5 if res >= 512 else 2.0))
    opt = torch.optim.AdamW(vae_mod.parameters(), lr=lr, weight_decay=1e-4)
    total_epochs = max(1, epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=max(1e-5, lr * 0.05))
    ema = ModelEMA(vae_mod, decay=0.995, start_step=max(1, int(total_epochs * 0.60)))

    recon_mse_val = 1.0
    fg_mse_val = 1.0
    log_every = max(1, min(25, total_epochs // 8)) if total_epochs >= 8 else 1

    for ep in range(1, total_epochs + 1):
        vae_mod.train()
        opt.zero_grad(set_to_none=True)
        perm = torch.randperm(n)
        for step_idx, start in enumerate(range(0, n, mb)):
            idx = perm[start : start + mb]
            x = all_imgs[idx].contiguous(memory_format=torch.channels_last)
            recon, pred_alpha, _, _, mu, logvar = vae_mod.forward_with_alpha(x)
            ea_loss, _ = criterion(recon, pred_alpha, x)
            mse_pix = F.mse_loss(recon, x)
            fg_m = ((1.0 - x.mean(dim=1, keepdim=True)) > 0.04).to(x.dtype)
            fg_denom = fg_m.sum().clamp(min=1.0) * max(1, x.size(1))
            fg_l1 = (torch.abs(recon - x) * fg_m).sum() / fg_denom
            fg_mse = ((recon - x).pow(2) * fg_m).sum() / fg_denom
            chroma_rec = recon - recon.mean(dim=1, keepdim=True)
            chroma_tgt = x - x.mean(dim=1, keepdim=True)
            chroma_l1 = F.l1_loss(chroma_rec, chroma_tgt)
            border_rec = torch.cat(
                [recon[:, :, :4, :].flatten(2), recon[:, :, -4:, :].flatten(2), recon[:, :, :, :4].flatten(2), recon[:, :, :, -4:].flatten(2)],
                dim=-1,
            )
            border_l1 = F.l1_loss(border_rec, torch.ones_like(border_rec))
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = 12.0 * mse_pix + 6.0 * fg_mse + 4.0 * fg_l1 + 2.0 * chroma_l1 + 4.0 * border_l1 + ea_loss + 2e-6 * kl
            (loss / accum).backward()
            if ((step_idx + 1) % accum == 0) or (start + mb >= n):
                torch.nn.utils.clip_grad_norm_(vae_mod.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        ema.update(vae_mod, ep)
        if ep == 1 or ep % log_every == 0 or ep == total_epochs:
            backup = ema.apply_to(vae_mod)
            vae_mod.eval()
            with torch.no_grad():
                r_sum, fg_sum, bg_sum = 0.0, 0.0, 0.0
                for start in range(0, n, mb):
                    xb = all_imgs[start : start + mb].contiguous(memory_format=torch.channels_last)
                    mu_b, _ = vae_mod.encode(xb)
                    rec_b, _, _ = vae_mod.decode_with_alpha(mu_b)
                    bs = xb.size(0)
                    r_sum += float(F.mse_loss(rec_b, xb).item()) * bs
                    fg_m = ((1.0 - xb.mean(dim=1, keepdim=True)) > 0.04).to(xb.dtype)
                    fg_sum += float(((rec_b - xb).pow(2) * fg_m).sum().item() / max(1.0, float(fg_m.sum().item()) * 3.0)) * bs
                    border = torch.cat([rec_b[:, :, :2, :].flatten(2), rec_b[:, :, -2:, :].flatten(2), rec_b[:, :, :, :2].flatten(2), rec_b[:, :, :, -2:].flatten(2)], dim=-1)
                    bg_sum += float((1.0 - border).abs().mean().item()) * bs
                recon_mse_val = r_sum / max(1, n)
                fg_mse_val = fg_sum / max(1, n)
                bg_err = bg_sum / max(1, n)
            lr_now = sched.get_last_lr()[0]
            print(
                f"    [{vae_tag} Epoch {ep:>3}/{total_epochs}] lr={lr_now:.6f} | "
                f"recon_mse={recon_mse_val:.5f} | edge_mse={fg_mse_val:.5f} | border_bg_err={bg_err:.5f}"
            )
            if ep < total_epochs:
                ema.restore(vae_mod, backup)

    vae_mod.eval()
    with torch.no_grad():
        mus = []
        for start in range(0, n, mb):
            xb = all_imgs[start : start + mb].contiguous(memory_format=torch.channels_last)
            mu_b, _ = vae_mod.encode(xb)
            mus.append(mu_b.contiguous())
        mu_all = torch.cat(mus, dim=0)
        l_mean = mu_all.mean(dim=(0, 2, 3), keepdim=True)
        l_std = mu_all.std(dim=(0, 2, 3), keepdim=True).clamp(min=0.05)
        vae_mod.latent_mean.copy_(l_mean)
        vae_mod.latent_std.copy_(l_std)
        z_std_val = float(vae_mod.normalize_latent(mu_all).std().item())
    for p in vae_mod.parameters():
        p.requires_grad = False
    print(f"  [{vae_tag} Pretrain Complete] Frozen vae_2d_{res}_hr (N={n}, inner={inner_size}) | recon_mse={recon_mse_val:.5f} | edge_mse={fg_mse_val:.5f} | norm_z_std={z_std_val:.3f}")
    return recon_mse_val, fg_mse_val, z_std_val


def verify_vae256_reconstruction(
    model: GutenbergStemDNA,
    curated_jsonl: Optional[Path],
    out_dir: Path,
    max_items: int = 32,
    inner_size: int = 240,
    target_res: int = 256,
) -> Tuple[float, float]:
    """VAE-only 256x256 / 384x384 / 512x512 / 768x768 reconstruction gate (Stage 22/23/24/25): saves recon + alpha mask PNGs."""
    res = 768 if int(target_res) == 768 else (512 if int(target_res) == 512 else (384 if int(target_res) == 384 else 256))
    vae_mod = model.vae_2d_768_hr if res == 768 else (model.vae_2d_512_hr if res == 512 else (model.vae_2d_384_hr if res == 384 else model.vae_2d_256_hr))
    vae_mod.eval()
    imgs = load_curated_real_images_64(curated_jsonl, max_items=max_items, target_size=res, inner_size=inner_size)
    if not imgs:
        imgs = _synthesize_bootstrap_real_64(count=8, size=res)
    batch = torch.stack(imgs, dim=0).contiguous(memory_format=torch.channels_last)
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        mu, _ = vae_mod.encode(batch)
        recon, alpha, _ = vae_mod.decode_with_alpha(mu)
        mse = float(F.mse_loss(recon, batch).item())
        border = torch.cat([recon[:, :, :2, :].flatten(2), recon[:, :, -2:, :].flatten(2), recon[:, :, :, :2].flatten(2), recon[:, :, :, -2:].flatten(2)], dim=-1)
        bg_err = float((1.0 - border).abs().mean().item())
    for i in range(recon.size(0)):
        save_rgb_png(recon[i].clamp(0.0, 1.0), out_dir / f"vae{res}_recon_{i}.png", scale=1)
        if alpha is not None:
            save_rgb_png(alpha[i].clamp(0.0, 1.0).expand(3, -1, -1), out_dir / f"vae{res}_alpha_{i}.png", scale=1)
    print(f"  [VAE-{res}-HR Recon Check] count={recon.size(0)} | recon_mse={mse:.5f} | border_bg_err={bg_err:.5f} | saved -> {out_dir}")
    return mse, bg_err


def verify_vae128_reconstruction(
    model: GutenbergStemDNA,
    curated_jsonl: Optional[Path],
    out_dir: Path,
    max_items: int = 28,
) -> Tuple[float, float]:
    """
    VAE-only reconstruction gate (Stage 21+):
    Encodes and decodes curated 128x128 images directly through vae_2d_128_hr (bypassing CFM),
    saving recon + alpha mask PNGs so wireframe continuity & background cleanliness can be verified.
    """
    vae_mod = model.vae_2d_128_hr
    vae_mod.eval()
    imgs = load_curated_real_images_64(curated_jsonl, max_items=max_items, target_size=128)
    if not imgs:
        imgs = _synthesize_bootstrap_real_64(count=8, size=128)
    batch = torch.stack(imgs, dim=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        mu, _ = vae_mod.encode(batch)
        recon, alpha, _ = vae_mod.decode_with_alpha(mu)
        mse = float(F.mse_loss(recon, batch).item())
        border = torch.cat([recon[:, :, 0, :], recon[:, :, -1, :], recon[:, :, :, 0], recon[:, :, :, -1]], dim=-1)
        bg_err = float((1.0 - border).abs().mean().item())
    for i in range(recon.size(0)):
        save_rgb_png(recon[i], out_dir / f"vae128_recon_{i}.png", scale=1)
        if alpha is not None:
            save_rgb_png(alpha[i].expand(3, -1, -1), out_dir / f"vae128_alpha_{i}.png", scale=1)
    print(f"  [VAE-128-HR Recon Check] count={recon.size(0)} | recon_mse={mse:.5f} | border_bg_err={bg_err:.5f} | saved -> {out_dir}")
    return mse, bg_err


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gutenberg StemDNA 5-Layer Unified Architecture Trainer v21 (by Juan Carlo Sagre, Apache-2.0)"
    )
    parser.add_argument(
        "--mode",
        choices=["train_open_weights", "train_curriculum", "refine_96", "refine_128", "refine_256", "refine_384", "refine_512", "refine_768", "check_vae128", "train_vae256", "check_vae256", "train_vae384", "check_vae384", "train_vae512", "check_vae512", "train_vae768", "check_vae768", "build_dataset", "eval", "infer", "generate", "drama_pipeline"],
        default="train_curriculum",
        help="Execution mode (train_* is x86 only; eval/infer run on x86/ARM/RISC).",
    )
    parser.add_argument("--work-dir", type=Path, default=Path.cwd(), help="Workspace directory.")
    parser.add_argument("--stage", type=str, default="7", help="Target stage/level: 1..10, 3.5, 4.1..4.7, 'mm', 'ml', or 'all'.")
    parser.add_argument("--base-model", type=str, default="gutenberg_stemdna_open_weights-v23.pt")
    parser.add_argument("--output-model", type=str, default="gutenberg_stemdna_curriculum-v53.pt")
    parser.add_argument("--curated-jsonl", type=Path, default=None, help="Optional curated real-image JSONL from real_image_curator.py.")
    parser.add_argument("--expand-5-to-7", action="store_true", help="Expand a 5-layer v22 checkpoint into 7-layer v23 while keeping Stages 1..6 frozen at 5 layers.")
    parser.add_argument("--resume-from", type=str, default="", help="Optional frozen v11 checkpoint in models/ to resume from.")
    parser.add_argument("--samples-per-stage", type=int, default=80)
    parser.add_argument("--max-steps-phase", type=int, default=800, help="Max steps per phase before gate.")
    parser.add_argument("--max-refine-rounds", type=int, default=3, help="Max C-LoRA Phase B rounds after hitting gate.")
    parser.add_argument("--eval-every", type=int, default=5, help="Check gate accuracy every N steps.")
    parser.add_argument("--log-every", type=int, default=10, help="Print step progress and tok/s every N steps (0 = off).")
    parser.add_argument("--gate-70", type=float, default=0.70, help="Freeze checkpoint threshold (70%).")
    parser.add_argument("--gate-100", type=float, default=1.00, help="Combine & advance threshold (100%).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--stage-rank", type=int, default=16, help="Modular C-LoRA rank added in Phase A.")
    parser.add_argument("--refine-rank", type=int, default=0, help="Phase B C-LoRA rank per round (0 = auto max(8, stage_rank // 2)).")
    parser.add_argument("--orth-weight", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.02, help="AdamW weight decay for grokking/generalization.")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing for cross-entropy.")
    parser.add_argument("--kv-cache-ratio", type=float, default=0.10, help="Retained KV window ratio (0.10 = 90%% capped).")
    parser.add_argument("--vsa-weight", type=float, default=0.02, help="VSA role-filler decorrelation weight.")
    parser.add_argument("--repr-min-weight", type=float, default=0.002, help="Minimized representation L2 energy weight.")
    parser.add_argument("--slot-aux-weight", type=float, default=0.4, help="Auxiliary operand supervision weight for slot_content readout.")
    parser.add_argument("--dynamic-comp-blend", type=float, default=0.35, help="Phase B dynamic non-overlapping blend for comp_gen (0..1).")
    parser.add_argument("--no-dynamic-comp", action="store_true", help="Disable on-the-fly non-overlapping compositional batching for comp_gen.")
    parser.add_argument("--lora-dropout", type=float, default=0.1, help="Dropout inside C-LoRA blocks during training.")
    parser.add_argument("--force-rebuild-datasets", action="store_true", help="Regenerate dataset chunks cleanly.")
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow advancing even if a unit does not hit 100%%.")
    parser.add_argument("--threads", type=int, default=0, help="Override CPU threads (0 = auto 6C/12T).")
    parser.add_argument("--gen-prompt", type=str, default="", help="Custom prompt for --mode generate (T2I/T2A/T2V).")
    parser.add_argument("--gen-steps", type=int, default=12, help="CFM ODE integration steps for --mode generate.")
    parser.add_argument("--gen-solver", choices=["heun", "euler"], default="heun", help="CFM ODE solver for --mode generate.")
    parser.add_argument("--no-refine", action="store_true", help="Disable spatial/temporal refiner and contrast normalization.")
    parser.add_argument("--include-recon", action="store_true", help="Also save VAE reconstruction sanity-check PNGs during --mode generate.")
    parser.add_argument("--include-legacy", action="store_true", help="Also run legacy 4-prompt T2I/T2A/T2V/I2V multimodal generation when --curated-jsonl is set.")
    parser.add_argument("--vae-pretrain-steps", type=int, default=220, help="Pre-convergence steps for Stage 14 CompactCausalVAE2D.")
    parser.add_argument("--cfm64-pretrain-steps", type=int, default=600, help="Decoupled pre-convergence steps for 64x64 Latent CFM head.")
    parser.add_argument("--cfg-scale", type=float, default=1.4, help="Classifier-Free Guidance scale for CFM image/latent sampling.")
    parser.add_argument("--cfg-cutoff-t", type=float, default=0.75, help="Apply CFG only for t < cfg_cutoff_t (partial CFG saves ~35% CPU time).")
    parser.add_argument("--inner-size", type=int, default=240, help="Inner shape size on 256x256 pure-white canvas.")
    parser.add_argument("--micro-batch-size", type=int, default=4, help="Micro-batch size for VAE-256-HR L3-cache training.")
    parser.add_argument("--grad-accum-steps", type=int, default=7, help="Gradient accumulation steps for VAE-256-HR.")
    parser.add_argument("--cfm-aug-factor", type=int, default=4, help="CPU spatial augmentation multiplier for Real-CFM-128-HR (1 = none).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    hw = detect_hardware_profile()
    threads = configure_cpu_runtime(args.threads if args.threads > 0 else None)
    dirs = ensure_workspace_dirs(args.work_dir)
    run_id = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")

    print(f"[Gutenberg StemDNA v55-v5 | 7-Layer Unified | Native 768x768 8x Hybrid HR-VAE + 256-Dim 2x2-Patchified 2304-Token FiLM CFM + Post-Backbone TextCondAdapter] OS={hw['os']} | Arch={hw['machine']} ({hw['arch_family']}) | Threads={threads}")
    print(f"[Workspace] {dirs['base']}")
    enforce_architecture_policy(args.mode, hw)

    base_path = dirs["models"] / args.base_model
    out_path = dirs["models"] / args.output_model

    if args.mode == "train_open_weights":
        model = train_stage0_open_weights(StemDNAConfig(kv_cache_ratio=args.kv_cache_ratio), steps=20, batch_size=4, lr=3e-3, seed=args.seed)
        save_product_bundle(model, base_path, hw, [], {}, capability_stage=0)
        print(f"[Saved Stage 0 Open Weights] {base_path.name}")
        return 0

    chunks = build_or_load_curriculum_chunks(
        dirs["datasets"], samples_per_stage=args.samples_per_stage, seed=args.seed, force_rebuild=args.force_rebuild_datasets
    )
    print(f"[Dataset] {len(CURRICULUM_UNITS)} small-chunk curriculum files ready in {dirs['datasets']} ({args.samples_per_stage} samples/unit)")

    if args.mode in {"check_vae256", "train_vae256", "check_vae384", "train_vae384", "check_vae512", "train_vae512", "check_vae768", "train_vae768"}:
        is_768_v = args.mode in {"check_vae768", "train_vae768"}
        is_512_v = args.mode in {"check_vae512", "train_vae512"}
        is_384_v = args.mode in {"check_vae384", "train_vae384"}
        v_res = 768 if is_768_v else (512 if is_512_v else (384 if is_384_v else 256))
        v_stage = "native_768_cfm" if is_768_v else ("native_512_cfm" if is_512_v else ("native_384_cfm" if is_384_v else "native_256_cfm"))
        v_prev = "native_512_cfm" if is_768_v else ("native_384_cfm" if is_512_v else ("native_256_cfm" if is_384_v else "native_128_cfm"))
        eff_inner = 720 if (is_768_v and args.inner_size == 240) else (480 if (is_512_v and args.inner_size == 240) else (360 if (is_384_v and args.inner_size == 240) else args.inner_size))
        eff_mb = 1 if ((is_768_v or is_512_v) and args.micro_batch_size == 4) else (2 if (is_384_v and args.micro_batch_size == 4) else args.micro_batch_size)
        eff_accum = 28 if ((is_768_v or is_512_v) and args.grad_accum_steps == 7) else (14 if (is_384_v and args.grad_accum_steps == 7) else args.grad_accum_steps)
        resume_candidate = None
        if args.resume_from.strip():
            cand = Path(args.resume_from.strip())
            if not cand.exists():
                cand = dirs["models"] / args.resume_from.strip()
            if cand.exists():
                resume_candidate = cand
        if resume_candidate is None:
            cands_v = ("gutenberg_stemdna_curriculum-v52.pt", "gutenberg_stemdna_curriculum-v51.pt") if is_768_v else (("gutenberg_stemdna_curriculum-v51.pt", "gutenberg_stemdna_curriculum-v50-v9_final.pt") if is_512_v else (("gutenberg_stemdna_curriculum-v50-v9_final.pt", "gutenberg_stemdna_curriculum-v50-v9.pt") if is_384_v else ("gutenberg_stemdna_curriculum-v50_vae.pt", "gutenberg_stemdna_curriculum-v49-v4.pt", "gutenberg_stemdna_curriculum-v47_LOCKED.pt")))
            for cname in cands_v:
                cp = dirs["models"] / cname
                if cp.exists():
                    resume_candidate = cp
                    break
        if resume_candidate is None:
            raise FileNotFoundError("Could not find checkpoint (pass --resume-from).")
        model, prev_payload = load_product_bundle(resume_candidate)
        warm_s = v_prev if v_prev in model.stage_id_heads else None
        if v_stage not in model.stage_id_heads:
            model.ensure_stage_head(v_stage, pooling_mode="mean_last", warm_start_from=warm_s)
            model.stage_active_layers[v_stage] = model.config.n_layers
            model.stage_id_heads[v_stage].weight.requires_grad = False
        if v_stage not in model.stage_embed_deltas:
            model.ensure_stage_embed_delta(v_stage, warm_start_from=warm_s)
            model.stage_embed_deltas[v_stage].freeze()
        if is_768_v and float(model.vae_2d_768_hr.latent_std.mean().item()) == 1.0 and (float(model.vae_2d_512_hr.latent_std.mean().item()) != 1.0 or float(model.vae_2d_384_hr.latent_std.mean().item()) != 1.0 or float(model.vae_2d_256_hr.latent_std.mean().item()) != 1.0):
            n_vcop = _warm_start_vae768_from_512(model)
            print(f"  [VAE-768-HR Warm-Start] Copied {n_vcop} tensors into vae_2d_768_hr")
        elif is_512_v and float(model.vae_2d_512_hr.latent_std.mean().item()) == 1.0 and (float(model.vae_2d_384_hr.latent_std.mean().item()) != 1.0 or float(model.vae_2d_256_hr.latent_std.mean().item()) != 1.0):
            n_vcop = _warm_start_vae512_from_384(model)
            print(f"  [VAE-512-HR Warm-Start] Copied {n_vcop} tensors into vae_2d_512_hr")
        elif is_384_v and float(model.vae_2d_384_hr.latent_std.mean().item()) == 1.0 and float(model.vae_2d_256_hr.latent_std.mean().item()) != 1.0:
            n_vcop = _warm_start_vae384_from_256(model)
            print(f"  [VAE-384-HR Warm-Start] Copied {n_vcop} tensors from vae_2d_256_hr")
        if args.vae_pretrain_steps > 0:
            print(f"\n=== VAE-{v_res}-HR Training (8x Hybrid Bilinear+Nearest + AlphaGatedDecoderHead + ModelEMA) ===")
            pretrain_vae256_hr(
                model,
                epochs=args.vae_pretrain_steps,
                lr=min(args.lr, 1.5e-3),
                curated_jsonl=args.curated_jsonl,
                inner_size=eff_inner,
                micro_batch_size=eff_mb,
                grad_accum_steps=eff_accum,
                target_res=v_res,
            )
        verify_vae256_reconstruction(model, args.curated_jsonl, dirs["generated"], inner_size=eff_inner, target_res=v_res)
        if args.vae_pretrain_steps > 0:
            save_product_bundle(
                model, out_path, hw,
                list(prev_payload.get("stage_history", [])),
                dict(prev_payload.get("retention_matrix", {})),
                capability_stage=max((25 if is_768_v else (24 if is_512_v else (23 if is_384_v else 22))), int(prev_payload.get("capability_stage", 21))),
            )
            print(f"[Saved VAE-{v_res}-HR Checkpoint] {out_path.name}")
        return 0

    if args.mode == "check_vae128":
        resume_candidate = None
        if args.resume_from.strip():
            cand = Path(args.resume_from.strip())
            if not cand.exists():
                cand = dirs["models"] / args.resume_from.strip()
            if cand.exists():
                resume_candidate = cand
        if resume_candidate is None:
            for cname in ("gutenberg_stemdna_curriculum-v48.pt", "gutenberg_stemdna_curriculum-v47_LOCKED.pt", "gutenberg_stemdna_curriculum-v46_LOCKED.pt"):
                cp = dirs["models"] / cname
                if cp.exists():
                    resume_candidate = cp
                    break
        if resume_candidate is None:
            raise FileNotFoundError("Could not find checkpoint (pass --resume-from).")
        model, _ = load_product_bundle(resume_candidate)
        if args.vae_pretrain_steps > 0:
            print("\n=== VAE-128-HR Training (AlphaGatedDecoderHead + EdgeAndAlphaLoss) ===")
            pretrain_causal_vae_64(
                model,
                steps=args.vae_pretrain_steps,
                lr=min(args.lr, 2.5e-3),
                curated_jsonl=args.curated_jsonl,
                real_only=True,
                use_hr=True,
                target_res=128,
            )
        verify_vae128_reconstruction(model, args.curated_jsonl, dirs["generated"])
        if args.vae_pretrain_steps > 0:
            save_product_bundle(model, out_path, hw, [], {}, capability_stage=21)
            print(f"[Saved VAE-128-HR Checkpoint] {out_path.name}")
        return 0

    if args.mode in {"refine_96", "refine_128", "refine_256", "refine_384", "refine_512", "refine_768"}:
        is_768 = (args.mode == "refine_768")
        is_512 = (args.mode == "refine_512")
        is_384 = (args.mode == "refine_384")
        is_256 = (args.mode == "refine_256")
        is_128 = (args.mode == "refine_128")
        target_res = 768 if is_768 else (512 if is_512 else (384 if is_384 else (256 if is_256 else (128 if is_128 else 96))))
        ref_stage_key = "native_768_cfm" if is_768 else ("native_512_cfm" if is_512 else ("native_384_cfm" if is_384 else ("native_256_cfm" if is_256 else ("native_128_cfm" if is_128 else "native_96_cfm"))))
        eff_inner = 720 if (is_768 and args.inner_size == 240) else (480 if (is_512 and args.inner_size == 240) else (360 if (is_384 and args.inner_size == 240) else args.inner_size))
        eff_mb = 1 if ((is_768 or is_512) and args.micro_batch_size == 4) else (2 if (is_384 and args.micro_batch_size == 4) else args.micro_batch_size)
        eff_accum = 28 if ((is_768 or is_512) and args.grad_accum_steps == 7) else (14 if (is_384 and args.grad_accum_steps == 7) else args.grad_accum_steps)
        resume_candidate: Optional[Path] = None
        if args.resume_from.strip():
            cand = Path(args.resume_from.strip())
            if not cand.exists():
                cand = dirs["models"] / args.resume_from.strip()
            if cand.exists():
                resume_candidate = cand
        if resume_candidate is None:
            cands = (
                ("gutenberg_stemdna_curriculum-v53_locked.pt", "gutenberg_stemdna_curriculum-v52.pt")
                if is_768
                else ("gutenberg_stemdna_curriculum-v52_locked.pt", "gutenberg_stemdna_curriculum-v51.pt")
                if is_512
                else ("gutenberg_stemdna_curriculum-v50-v9_final.pt", "gutenberg_stemdna_curriculum-v50-v9.pt")
                if is_384
                else (
                    ("gutenberg_stemdna_curriculum-v50_vae.pt", "gutenberg_stemdna_curriculum-v49-v4.pt")
                    if is_256
                    else (
                        ("gutenberg_stemdna_curriculum-v46_LOCKED.pt", "gutenberg_stemdna_curriculum-v46.pt")
                        if is_128
                        else ("gutenberg_stemdna_curriculum-v45.pt", "gutenberg_stemdna_curriculum-v44.pt", "gutenberg_stemdna_curriculum-v43.pt")
                    )
                )
            )
            for cand_name in cands:
                cand_p = dirs["models"] / cand_name
                if cand_p.exists():
                    resume_candidate = cand_p
                    break
        if resume_candidate is None:
            raise FileNotFoundError(f"Could not find checkpoint to refine (pass --resume-from).")

        model, prev_payload = load_product_bundle(resume_candidate)
        stage_history = list(prev_payload.get("stage_history", []))
        retention_matrix = dict(prev_payload.get("retention_matrix", {}))
        max_completed_stage = int(prev_payload.get("capability_stage", 24 if is_768 else (23 if is_512 else (22 if is_384 else (21 if is_128 else 20)))))
        if ref_stage_key not in model.stage_id_heads:
            if is_768 or is_512 or is_384 or is_256:
                prev_k = "native_512_cfm" if is_768 else ("native_384_cfm" if is_512 else ("native_256_cfm" if is_384 else "native_128_cfm"))
                warm_k = prev_k if prev_k in model.stage_id_heads else None
                model.ensure_stage_head(ref_stage_key, pooling_mode="mean_last", warm_start_from=warm_k)
                model.stage_active_layers[ref_stage_key] = model.config.n_layers
                model.stage_id_heads[ref_stage_key].weight.requires_grad = False
                max_completed_stage = max(max_completed_stage, 25 if is_768 else (24 if is_512 else (23 if is_384 else 22)))
            else:
                raise RuntimeError(f"Checkpoint {resume_candidate.name} does not contain {ref_stage_key}.")
        if (is_768 or is_512 or is_384 or is_256) and ref_stage_key not in model.stage_embed_deltas:
            prev_k = "native_512_cfm" if is_768 else ("native_384_cfm" if is_512 else ("native_256_cfm" if is_384 else "native_128_cfm"))
            warm_k = prev_k if prev_k in model.stage_embed_deltas else None
            model.ensure_stage_embed_delta(ref_stage_key, warm_start_from=warm_k)
            model.stage_embed_deltas[ref_stage_key].freeze()

        print(f"[Refining Checkpoint] {resume_candidate.name} (Stage {max_completed_stage} | Target={target_res}x{target_res} | Params={sum(p.numel() for p in model.parameters()):,})")
        if is_768 and float(model.vae_2d_768_hr.latent_std.mean().item()) == 1.0 and (float(model.vae_2d_512_hr.latent_std.mean().item()) != 1.0 or float(model.vae_2d_384_hr.latent_std.mean().item()) != 1.0 or float(model.vae_2d_256_hr.latent_std.mean().item()) != 1.0):
            n_vcop = _warm_start_vae768_from_512(model)
            print(f"  [VAE-768-HR Warm-Start] Copied {n_vcop} tensors into vae_2d_768_hr")
        elif is_512 and float(model.vae_2d_512_hr.latent_std.mean().item()) == 1.0 and (float(model.vae_2d_384_hr.latent_std.mean().item()) != 1.0 or float(model.vae_2d_256_hr.latent_std.mean().item()) != 1.0):
            n_vcop = _warm_start_vae512_from_384(model)
            print(f"  [VAE-512-HR Warm-Start] Copied {n_vcop} tensors into vae_2d_512_hr")
        elif is_384 and float(model.vae_2d_384_hr.latent_std.mean().item()) == 1.0 and float(model.vae_2d_256_hr.latent_std.mean().item()) != 1.0:
            n_vcop = _warm_start_vae384_from_256(model)
            print(f"  [VAE-384-HR Warm-Start] Copied {n_vcop} tensors from vae_2d_256_hr")
        if args.vae_pretrain_steps > 0:
            if is_768 or is_512 or is_384 or is_256:
                print(f"\n=== Step A: Training VAE-{target_res}-HR (8x Hybrid Bilinear+Nearest + ModelEMA) ===")
                pretrain_vae256_hr(
                    model,
                    epochs=args.vae_pretrain_steps,
                    lr=min(args.lr, 1.5e-3),
                    curated_jsonl=args.curated_jsonl,
                    inner_size=eff_inner,
                    micro_batch_size=eff_mb,
                    grad_accum_steps=eff_accum,
                    target_res=target_res,
                )
            else:
                print(f"\n=== Step A: Polishing VAE-{target_res}-HR (Shadow-Band + Pyramid Loss) ===")
                pretrain_causal_vae_64(
                    model,
                    steps=args.vae_pretrain_steps,
                    lr=min(args.lr, 1.8e-3),
                    curated_jsonl=args.curated_jsonl,
                    real_only=True,
                    use_hr=True,
                    target_res=target_res,
                )
        else:
            print(f"\n=== Step A: Skipped (Keeping existing frozen VAE-{target_res}-HR weights intact) ===")

        if is_768 or is_512 or is_384 or is_256:
            verify_vae256_reconstruction(model, args.curated_jsonl, dirs["generated"], inner_size=eff_inner, target_res=target_res)
        elif is_128:
            verify_vae128_reconstruction(model, args.curated_jsonl, dirs["generated"])
        print(f"\n=== Step B: Polishing Real-CFM-{target_res}-HR (Latent-Gradient + Mid-Late t Focus) ===")
        real_pairs = load_curated_real_pairs_64(args.curated_jsonl, max_items=256, target_size=target_res, inner_size=(eff_inner if (is_768 or is_512 or is_384 or is_256) else None))
        if is_768:
            raw_cos, para_cos = train_stage_cond_adapter(model, real_pairs, stage_key=ref_stage_key, steps=600, lr=3e-3)
            print(f"  [Real-CFM-768-HR TextCondAdapter] Trained post-backbone adapter (steps=600) | anchor_cos={raw_cos:.4f} | paraphrase_cos={para_cos:.4f}")
        elif is_512 or is_384 or is_256:
            decorrelate_real_captions(model, real_pairs, steps=150, stage_key=ref_stage_key)
            st_num = 24 if is_512 else (23 if is_384 else 22)
            print(f"  [Real-CFM-{target_res}-HR Conditioning] Decorrelated {len(real_pairs)} Stage-{st_num} captions (steps=150)")
            if (f"{ref_stage_key}_refined" not in retention_matrix) or (is_768 and prev_payload.get("_reinit_cfm_768", False)):
                n_copied = _warm_start_cfm768_from_512(model) if is_768 else (_warm_start_cfm512_from_384(model) if is_512 else (_warm_start_cfm384_from_256(model) if is_384 else _warm_start_cfm256_from_128(model)))
                src_nm = "cfm_latent_512_hr_head" if is_768 else ("cfm_latent_384_hr_head" if is_512 else ("cfm_latent_256_hr_head" if is_384 else "cfm_latent_128_hr_head"))
                print(f"  [Real-CFM-{target_res}-HR Warm-Start] Copied {n_copied} spatial/FiLM tensors from {src_nm}")
        pretrain_real_image_cfm64(
            model,
            real_pairs,
            steps=args.cfm64_pretrain_steps,
            batch_size=args.batch_size,
            lr=min(args.lr, 2.5e-3),
            rng=rng,
            stage_key=ref_stage_key,
            target_res=target_res,
            aug_factor=(args.cfm_aug_factor if is_128 else 1),
        )

        final_eval = evaluate_completed_units(model, chunks)
        retention_matrix[f"{ref_stage_key}_refined"] = final_eval["units"]
        save_product_bundle(model, out_path, hw, stage_history, retention_matrix, capability_stage=max_completed_stage)
        eval_json, eval_csv, report_md = write_curriculum_artifacts(
            dirs["evaluations"],
            dirs["reports"],
            run_id,
            hw,
            threads,
            model,
            out_path,
            stage_history,
            final_eval,
            gate_70=args.gate_70,
            gate_100=args.gate_100,
        )
        print(f"\n[Saved Refined] Model: {out_path.name} | Mean Acc: {final_eval['mean_text_id_accuracy']:.4f} | Report: {report_md.name}")
        return 0

    if args.mode == "build_dataset":
        return 0

    if args.mode == "train_curriculum":
        target_units = resolve_target_units(args.stage)

        resume_candidate: Optional[Path] = None
        if args.resume_from:
            cand = dirs["models"] / args.resume_from
            if cand.exists():
                resume_candidate = cand
        elif out_path.exists():
            resume_candidate = out_path
        else:
            for cand_name in ("gutenberg_stemdna_curriculum-v40_LOCKED.pt", "gutenberg_stemdna_curriculum-v40.pt", "gutenberg_stemdna_curriculum-v39_LOCKED.pt", "gutenberg_stemdna_curriculum-v39.pt", "gutenberg_stemdna_curriculum-v38_LOCKED.pt", "gutenberg_stemdna_curriculum-v38.pt", "gutenberg_stemdna_curriculum-v37.pt", "gutenberg_stemdna_curriculum-v36.pt", "gutenberg_stemdna_curriculum-v35.pt", "gutenberg_stemdna_curriculum-v34.pt", "gutenberg_stemdna_curriculum-v32.pt", "gutenberg_stemdna_curriculum-v30.pt", "gutenberg_stemdna_curriculum-v28.pt", "gutenberg_stemdna_curriculum-v27.pt", "gutenberg_stemdna_curriculum-v26.pt", "gutenberg_stemdna_curriculum-v25.pt", "gutenberg_stemdna_curriculum-v24.pt", "gutenberg_stemdna_curriculum-v23.pt", "gutenberg_stemdna_curriculum-v22.pt"):
                cand = dirs["models"] / cand_name
                if cand.exists():
                    resume_candidate = cand
                    break

        max_completed_stage = 0
        if resume_candidate is not None:
            model, prev_payload = load_product_bundle(resume_candidate, expand_to_7_layers=(args.expand_5_to_7 or resume_candidate.name.endswith("-v22.pt")))
            stage_history = list(prev_payload.get("stage_history", []))
            retention_matrix = dict(prev_payload.get("retention_matrix", {}))
            max_completed_stage = int(prev_payload.get("capability_stage", 0))
            print(f"[Resumed Frozen Checkpoint] {resume_candidate.name} (Stage {max_completed_stage})")
        elif base_path.exists():
            model, _ = load_product_bundle(base_path)
            stage_history = []
            retention_matrix = {}
            print(f"[Loaded Open Weights] {base_path.name} (Stage 0 base)")
        else:
            print(f"[Auto-Init] {base_path.name} not found; pretraining fresh 7-layer Stage 0 open weights...")
            model = train_stage0_open_weights(StemDNAConfig(kv_cache_ratio=args.kv_cache_ratio), steps=20, batch_size=4, lr=3e-3, seed=args.seed)
            save_product_bundle(model, base_path, hw, [], {}, capability_stage=0)
            stage_history = []
            retention_matrix = {}
            print(f"[Saved Stage 0 Open Weights] {base_path.name}")
        completed_any = False
        for unit_code, unit_key, unit_desc, major_stage in target_units:
            train_rows = [r for r in chunks[unit_key] if r["split"] == "train"]
            safe_code = unit_code.replace(".", "_")
            print(f"\n=== Focusing {unit_desc} ===")

            warm_src: Optional[str] = None
            if unit_key.startswith("math_") and unit_key != "math_l1_addition":
                if unit_key in SLOT_CONTENT_UNITS and "comp_gen" in model.stage_id_heads:
                    warm_src = "comp_gen"
                elif "math_l1_addition" in model.stage_id_heads:
                    warm_src = "math_l1_addition"
            elif unit_key == "comp_gen" and "math_l1_addition" in model.stage_id_heads:
                warm_src = "math_l1_addition"
            elif unit_key == "multilingual_global" and "multilingual_core" in model.stage_id_heads:
                warm_src = "multilingual_core"
            elif unit_key == "cross_modal_cfm" and "multilingual_global" in model.stage_id_heads:
                warm_src = "multilingual_global"
            elif unit_key == "drama_director" and "cross_modal_cfm" in model.stage_id_heads:
                warm_src = "cross_modal_cfm"
            elif unit_key == "vae_latent_bridge" and "drama_director" in model.stage_id_heads:
                warm_src = "drama_director"
            elif unit_key == "real_image_prep" and "vae_latent_bridge" in model.stage_id_heads:
                warm_src = "vae_latent_bridge"
            elif unit_key == "real_image_cfm" and "real_image_prep" in model.stage_id_heads:
                warm_src = "real_image_prep"
            elif unit_key == "transparent_image_cfm" and "real_image_cfm" in model.stage_id_heads:
                warm_src = "real_image_cfm"
            elif unit_key == "solid_3d_cfm" and "transparent_image_cfm" in model.stage_id_heads:
                warm_src = "transparent_image_cfm"
            elif unit_key == "solid_3d_cfm" and "real_image_cfm" in model.stage_id_heads:
                warm_src = "real_image_cfm"
            elif unit_key == "combine_group_cfm" and "solid_3d_cfm" in model.stage_id_heads:
                warm_src = "solid_3d_cfm"
            elif unit_key == "native_96_cfm" and "combine_group_cfm" in model.stage_id_heads:
                warm_src = "combine_group_cfm"
            elif unit_key == "native_256_cfm" and "native_128_cfm" in model.stage_id_heads:
                warm_src = "native_128_cfm"
            elif unit_key == "native_768_cfm" and "native_512_cfm" in model.stage_id_heads:
                warm_src = "native_512_cfm"
            elif unit_key == "native_512_cfm" and "native_384_cfm" in model.stage_id_heads:
                warm_src = "native_384_cfm"
            elif unit_key == "native_384_cfm" and "native_256_cfm" in model.stage_id_heads:
                warm_src = "native_256_cfm"
            elif unit_key == "native_128_cfm" and "native_96_cfm" in model.stage_id_heads:
                warm_src = "native_96_cfm"
            elif unit_key == "native_128_cfm" and "combine_group_cfm" in model.stage_id_heads:
                warm_src = "combine_group_cfm"
            elif unit_key == "combine_group_cfm" and "transparent_image_cfm" in model.stage_id_heads:
                warm_src = "transparent_image_cfm"
            elif unit_key == "combine_group_cfm" and "real_image_cfm" in model.stage_id_heads:
                warm_src = "real_image_cfm"

            keep_existing_delta = False
            model.expand_for_stage(
                stage_key=unit_key,
                rank=args.stage_rank,
                stage_tag=f"u{safe_code}_{unit_key}_phaseA",
                allow_text_embed=(unit_key == "identity"),
                allow_embed_delta=True,
                freeze_stage_head=False,
                pooling_mode=("slot_content" if unit_key in SLOT_CONTENT_UNITS else ("mean_last" if unit_key in {"multilingual_core", "multilingual_global", "cross_modal_cfm", "drama_director", "vae_latent_bridge", "real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"} else "content_eq")),
                dropout=args.lora_dropout,
                warm_start_from=warm_src,
            )
            if unit_key == "vae_latent_bridge":
                if args.vae_pretrain_steps > 0:
                    pretrain_causal_vae_2d(model, steps=args.vae_pretrain_steps, lr=4e-3)
            elif unit_key == "real_image_prep":
                if args.vae_pretrain_steps > 0:
                    pretrain_causal_vae_64(model, steps=args.vae_pretrain_steps, lr=5e-3, curated_jsonl=args.curated_jsonl)
                if args.cfm64_pretrain_steps > 0:
                    pretrain_cfm_latent_64(model, train_rows, steps=args.cfm64_pretrain_steps, batch_size=args.batch_size, lr=4e-3, rng=rng)
            elif unit_key in {"real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}:
                t_res = 768 if unit_key == "native_768_cfm" else (512 if unit_key == "native_512_cfm" else (384 if unit_key == "native_384_cfm" else (256 if unit_key == "native_256_cfm" else (128 if unit_key == "native_128_cfm" else (96 if unit_key == "native_96_cfm" else 64)))))
                eff_in_tc = 720 if (t_res == 768 and args.inner_size == 240) else (480 if (t_res == 512 and args.inner_size == 240) else (360 if (t_res == 384 and args.inner_size == 240) else args.inner_size))
                eff_mb_tc = 1 if (t_res in {512, 768} and args.micro_batch_size == 4) else (2 if (t_res == 384 and args.micro_batch_size == 4) else args.micro_batch_size)
                eff_ac_tc = 28 if (t_res in {512, 768} and args.grad_accum_steps == 7) else (14 if (t_res == 384 and args.grad_accum_steps == 7) else args.grad_accum_steps)
                if args.vae_pretrain_steps > 0:
                    if unit_key in {"native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"}:
                        pretrain_vae256_hr(model, epochs=args.vae_pretrain_steps, lr=1.2e-3, curated_jsonl=args.curated_jsonl, inner_size=eff_in_tc, micro_batch_size=eff_mb_tc, grad_accum_steps=eff_ac_tc, target_res=t_res)
                    else:
                        pretrain_causal_vae_64(model, steps=args.vae_pretrain_steps, lr=5e-3, curated_jsonl=args.curated_jsonl, real_only=True, use_hr=True, target_res=t_res)
                if args.cfm64_pretrain_steps > 0:
                    real_pairs_pre = load_curated_real_pairs_64(args.curated_jsonl, max_items=256, target_size=t_res, inner_size=(eff_in_tc if t_res in {256, 384, 512, 768} else None))
                    decorrelate_real_captions(model, real_pairs_pre, steps=120, stage_key=unit_key)
            _, _, acc_a, _, steps_a, tok_s_a = run_unit_phase(
                model,
                train_rows,
                chunks[unit_key],
                unit_key=unit_key,
                max_steps=args.max_steps_phase,
                eval_every=args.eval_every,
                target_acc=args.gate_100,
                early_gate_acc=args.gate_70,
                batch_size=args.batch_size,
                lr=args.lr,
                orth_weight=args.orth_weight,
                rng=rng,
                weight_decay=args.weight_decay,
                label_smoothing=0.0,
                vsa_weight=args.vsa_weight,
                repr_min_weight=args.repr_min_weight,
                dynamic_comp_blend=0.0,
                slot_aux_weight=args.slot_aux_weight,
                log_every=args.log_every,
                phase_label="Phase A",
            )
            print(f"  [Phase A] steps={steps_a} | acc={acc_a:.4f} | avg_tok/s={tok_s_a:,.1f}")

            acc_curr = acc_a
            steps_b_total = 0

            if acc_a >= args.gate_70 and acc_a < args.gate_100:
                model.combine_and_freeze_stage(unit_key)
                ckpt_70 = dirs["models"] / f"checkpoint_v18_unit{safe_code}_{unit_key}_70pct.pt"
                save_product_bundle(model, ckpt_70, hw, stage_history, retention_matrix, capability_stage=major_stage)
                print(f"  [Gate >=70% Reached] Froze 70% checkpoint -> {ckpt_70.name}; expanding C-LoRA for 100%...")

                refine_rank = args.refine_rank if args.refine_rank > 0 else max(8, args.stage_rank // 2)
                for r_idx in range(1, args.max_refine_rounds + 1):
                    model.expand_for_stage(
                        stage_key=unit_key,
                        rank=refine_rank,
                        stage_tag=f"u{safe_code}_{unit_key}_phaseB_r{r_idx}",
                        allow_text_embed=False,
                        allow_embed_delta=False,
                        freeze_stage_head=False,
                        pooling_mode=("slot_content" if unit_key in SLOT_CONTENT_UNITS else ("mean_last" if unit_key in {"multilingual_core", "multilingual_global", "cross_modal_cfm", "drama_director", "vae_latent_bridge", "real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"} else "content_eq")),
                        dropout=args.lora_dropout,
                    )
                    _, _, acc_curr, _, steps_r, tok_s_r = run_unit_phase(
                        model,
                        train_rows,
                        chunks[unit_key],
                        unit_key=unit_key,
                        max_steps=args.max_steps_phase,
                        eval_every=args.eval_every,
                        target_acc=args.gate_100,
                        early_gate_acc=None,
                        batch_size=args.batch_size,
                        lr=args.lr * (0.85 ** (r_idx - 1)),
                        orth_weight=args.orth_weight,
                        rng=rng,
                        focus_hard_examples=True,
                        gen_loss_weight=0.0,
                        weight_decay=args.weight_decay,
                        label_smoothing=args.label_smoothing,
                        vsa_weight=args.vsa_weight,
                        repr_min_weight=args.repr_min_weight,
                        dynamic_comp_blend=(args.dynamic_comp_blend if (unit_key in {"comp_gen", "math_l7_decimal"} and not args.no_dynamic_comp) else 0.0),
                        slot_aux_weight=args.slot_aux_weight,
                        log_every=args.log_every,
                        phase_label=f"Phase B R{r_idx}",
                    )
                    steps_b_total += steps_r
                    print(f"  [Phase B C-LoRA Round {r_idx}] steps={steps_r} | acc={acc_curr:.4f} | avg_tok/s={tok_s_r:,.1f}")
                    if acc_curr >= args.gate_100:
                        break
                    model.combine_and_freeze_stage(unit_key)

            if acc_curr < args.gate_100 and not args.allow_incomplete:
                print(
                    f"  [HALTED] Unit {unit_code} ({unit_key}) reached {acc_curr:.4f} (< {args.gate_100:.0%}). "
                    f"Prior frozen checkpoint preserved; not jumping to next level."
                )
                break

            if unit_key in {'real_image_cfm', 'transparent_image_cfm', 'solid_3d_cfm', 'combine_group_cfm', 'native_96_cfm', 'native_128_cfm', 'native_256_cfm', 'native_384_cfm', 'native_512_cfm', 'native_768_cfm'} and args.cfm64_pretrain_steps > 0:
                t_res = 768 if unit_key == 'native_768_cfm' else (512 if unit_key == 'native_512_cfm' else (384 if unit_key == 'native_384_cfm' else (256 if unit_key == 'native_256_cfm' else (128 if unit_key == 'native_128_cfm' else (96 if unit_key == 'native_96_cfm' else 64)))))
                eff_in_cfm = 720 if (t_res == 768 and args.inner_size == 240) else (480 if (t_res == 512 and args.inner_size == 240) else (360 if (t_res == 384 and args.inner_size == 240) else args.inner_size))
                real_pairs = load_curated_real_pairs_64(args.curated_jsonl, max_items=256, target_size=t_res, inner_size=(eff_in_cfm if t_res in {256, 384, 512, 768} else None))
                pretrain_real_image_cfm64(model, real_pairs, steps=args.cfm64_pretrain_steps, batch_size=args.batch_size, lr=5e-3, rng=rng, stage_key=unit_key, target_res=t_res)
            model.combine_and_freeze_stage(unit_key)
            total_params = sum(p.numel() for p in model.parameters())
            ckpt_frozen = dirs["models"] / f"checkpoint_v18_unit{safe_code}_{unit_key}_frozen.pt"
            unit_eval = evaluate_completed_units(model, chunks)
            retention_matrix[unit_key] = unit_eval["units"]
            stage_history.append({
                "unit_code": unit_code,
                "stage_key": unit_key,
                "phase_a_acc": round(acc_a, 4),
                "phase_a_steps": steps_a,
                "phase_b_acc": round(acc_curr, 4),
                "phase_b_steps": steps_b_total,
                "total_params_after": total_params,
            })
            max_completed_stage = max(max_completed_stage, major_stage)
            save_product_bundle(model, ckpt_frozen, hw, stage_history, retention_matrix, capability_stage=max_completed_stage)
            completed_any = True
            print(f"  [Combined & Frozen] {ckpt_frozen.name} | Total Params={total_params:,} | Unit Acc={acc_curr:.4f} -> Jumping to next level")

        if not completed_any:
            print("\n[No New Unit Frozen] Existing frozen checkpoint untouched.")
            return 0

        final_eval = evaluate_completed_units(model, chunks)
        save_product_bundle(model, out_path, hw, stage_history, retention_matrix, capability_stage=max_completed_stage)
        eval_json, eval_csv, report_md = write_curriculum_artifacts(
            dirs["evaluations"],
            dirs["reports"],
            run_id,
            hw,
            threads,
            model,
            out_path,
            stage_history,
            final_eval,
            gate_70=args.gate_70,
            gate_100=args.gate_100,
        )
        print(f"\n[Saved Final] Model: {out_path.name} | Mean Acc: {final_eval['mean_text_id_accuracy']:.4f} | Report: {report_md.name}")

    elif args.mode in {"eval", "infer"}:
        target_path = out_path if out_path.exists() else base_path
        if not target_path.exists():
            raise FileNotFoundError(f"No model found at {target_path}")
        model, _ = load_product_bundle(target_path)
        final_eval = evaluate_completed_units(model, chunks)
        print(f"[Evaluated] {target_path.name} | Mean Acc={final_eval['mean_text_id_accuracy']:.4f}")
        for skey, m in final_eval["units"].items():
            print(f"  - [{m['unit_code']:>3}] {skey:<22}: text_acc={m['text_id_accuracy']:.4f} | loss={m['text_id_loss']:.4f}")
        if args.mode == "infer":
            model.eval()
            with torch.no_grad():
                for skey in final_eval["units"]:
                    sample = chunks[skey][0]
                    tok = torch.tensor([sample["prompt_ids"]], dtype=torch.long)
                    pred = int(model.identify("text", tok, stage_key=skey)["logits"].argmax(dim=-1).item())
                    print(f"  [INFER {skey:<22}] prompt='{sample['prompt']}' | target={sample['label']} | pred={pred}")

    elif args.mode == "generate":
        target_path = None
        if args.resume_from.strip():
            cand = Path(args.resume_from.strip())
            if not cand.exists():
                cand = dirs["models"] / args.resume_from.strip()
            if cand.exists():
                target_path = cand
            else:
                raise FileNotFoundError(f"Requested --resume-from checkpoint not found: {args.resume_from}")
        if target_path is None:
            target_path = out_path if out_path.exists() else (dirs["models"] / "gutenberg_stemdna_curriculum-v26.pt")
        if not target_path.exists():
            target_path = dirs["models"] / "gutenberg_stemdna_curriculum-v25.pt"
        if not target_path.exists():
            raise FileNotFoundError(f"No model found at {target_path}")
        model, _ = load_product_bundle(target_path)
        model.eval()
        stage_key = "native_768_cfm" if "native_768_cfm" in model.stage_id_heads else (
            "native_512_cfm" if "native_512_cfm" in model.stage_id_heads else (
            "native_384_cfm" if "native_384_cfm" in model.stage_id_heads else (
            "native_256_cfm" if "native_256_cfm" in model.stage_id_heads else (
            "native_128_cfm" if "native_128_cfm" in model.stage_id_heads else (
            "native_96_cfm" if "native_96_cfm" in model.stage_id_heads else (
            "combine_group_cfm" if "combine_group_cfm" in model.stage_id_heads else (
            "solid_3d_cfm" if "solid_3d_cfm" in model.stage_id_heads else (
            "transparent_image_cfm" if "transparent_image_cfm" in model.stage_id_heads else (
            "real_image_cfm" if "real_image_cfm" in model.stage_id_heads else (
            "real_image_prep" if "real_image_prep" in model.stage_id_heads else (
            "vae_latent_bridge" if "vae_latent_bridge" in model.stage_id_heads else (
            "drama_director" if "drama_director" in model.stage_id_heads else (
            "cross_modal_cfm" if "cross_modal_cfm" in model.stage_id_heads else (
            "multilingual_global" if "multilingual_global" in model.stage_id_heads else "identity"
        ))))))))))))))
        prompts = (
            [p.strip() for p in args.gen_prompt.split(";") if p.strip()]
            if args.gen_prompt.strip()
            else [
                "T2I L=en square (four)",
                "T2A L=fil parisukat (apat)",
                "T2V L=ja 正方形 (四)",
                "I2V L=es triángulo (cinco)",
            ]
        )
        use_refiner = not args.no_refine
        print(
            f"[CPU CFM Generation] Model={target_path.name} | Stage={stage_key} | "
            f"Solver={args.gen_solver} | Steps={args.gen_steps} | Refiner={'ON' if use_refiner else 'OFF'}"
        )
        hr_stage_active = stage_key in {
            "native_768_cfm", "native_512_cfm", "native_384_cfm", "native_256_cfm",
            "native_128_cfm", "native_96_cfm", "combine_group_cfm", "solid_3d_cfm",
            "transparent_image_cfm", "real_image_cfm",
        }
        curated_only = (
            (bool(args.curated_jsonl) or bool(args.gen_prompt.strip()))
            and not args.include_legacy
            and hr_stage_active
        )
        with torch.no_grad():
            for idx, ptxt in enumerate([] if curated_only else prompts):
                t0 = time.perf_counter()
                tok = torch.tensor([encode_text_utf8_chunk(ptxt, seq_len=56)], dtype=torch.long)
                out_id = model.identify("text", tok, stage_key=stage_key)
                pred_cls = int(out_id["logits"].argmax(dim=-1).item())
                cond = out_id["embedding"]

                img_patches = model.cfm_image_head.sample(
                    cond, n_tokens=4, steps=args.gen_steps, watermark=True, solver=args.gen_solver
                )
                img_gen = unpatchify_image_batch(img_patches, patch_size=model.config.patch_size)[0]
                if use_refiner:
                    img_gen = refine_image_tensor(img_gen, patch_size=model.config.patch_size)
                img_png = dirs["generated"] / f"sample_{idx}_{stage_key}_cls{pred_cls}_img.png"
                save_rgb_png(img_gen, img_png, scale=4)

                aud_spec = model.cfm_audio_head.sample(
                    cond, n_tokens=16, steps=args.gen_steps, watermark=True, solver=args.gen_solver
                )[0]
                if use_refiner:
                    aud_spec = refine_audio_spectrogram(aud_spec)
                aud_wav = dirs["generated"] / f"sample_{idx}_{stage_key}_cls{pred_cls}_aud.wav"
                save_spec_wav(aud_spec, aud_wav)

                vid_tub = model.cfm_video_head.sample(
                    cond, n_tokens=16, steps=args.gen_steps, watermark=True, solver=args.gen_solver
                )
                vid_gen = untubeletify_video_batch(vid_tub, t_step=2, patch_size=model.config.patch_size)[0]
                if use_refiner:
                    vid_gen = refine_video_tensor(vid_gen, patch_size=model.config.patch_size)
                vid_png = dirs["generated"] / f"sample_{idx}_{stage_key}_cls{pred_cls}_vid_f0.png"
                save_rgb_png(vid_gen[:, 0], vid_png, scale=4)

                # Save 4-frame motion filmstrip (frames 0, 2, 5, 7) with 2px dark divider
                sep = torch.zeros(3, vid_gen.size(2), 2, dtype=vid_gen.dtype)
                strip_frames = [vid_gen[:, 0], sep, vid_gen[:, 2], sep, vid_gen[:, 5], sep, vid_gen[:, 7]]
                vid_strip = torch.cat(strip_frames, dim=2)
                vid_strip_png = dirs["generated"] / f"sample_{idx}_{stage_key}_cls{pred_cls}_vid_strip.png"
                save_rgb_png(vid_strip, vid_strip_png, scale=4)

                vae_msg = ""
                vae_std_str = ""
                if "vae_latent_bridge" in model.stage_id_heads:
                    z_gen_norm = model.cfm_latent_head.sample(
                        cond, n_tokens=16, steps=args.gen_steps, watermark=True, solver=args.gen_solver,
                        cfg_scale=args.cfg_scale, latent_clamp=2.2, norm_rescale=True,
                    )
                    z_gen = model.vae_2d.unnormalize_latent(z_gen_norm)
                    vae_img = model.vae_2d.decode(z_gen)[0]
                    vae_std_raw = float(vae_img.std().item())
                    if use_refiner:
                        vae_img = refine_image_tensor(vae_img, patch_size=8, gamma=0.95)
                    vae_png = dirs["generated"] / f"sample_{idx}_{stage_key}_cls{pred_cls}_vae.png"
                    save_rgb_png(vae_img, vae_png, scale=4)
                    vae_msg = f", {vae_png.name}"
                    vae_std_str = f", vae_std={vae_std_raw:.3f}"
                if "real_image_prep" in model.stage_id_heads or "real_image_cfm" in model.stage_id_heads or "transparent_image_cfm" in model.stage_id_heads or "solid_3d_cfm" in model.stage_id_heads or "combine_group_cfm" in model.stage_id_heads:
                    ref_tok = None
                    if ptxt.startswith("I2I") or ptxt.startswith("I2V"):
                        ref_64 = torch.tensor([render_spatial_grid(pred_cls, size=64)], dtype=torch.float32)
                        mu_ref, _ = model.vae_2d_64.encode(ref_64)
                        ref_tok = model.vae_2d_64.normalize_latent(mu_ref).flatten(2).transpose(1, 2)
                    z64_norm = model.cfm_latent_64_head.sample(
                        cond, n_tokens=64, steps=args.gen_steps, watermark=True, solver=args.gen_solver,
                        cfg_scale=args.cfg_scale, latent_clamp=2.2, norm_rescale=True, ref_cond=ref_tok,
                    )
                    z64 = model.vae_2d_64.unnormalize_latent(z64_norm)
                    vae64_img = model.vae_2d_64.decode(z64)[0]
                    vae64_std_raw = float(vae64_img.std().item())
                    if use_refiner:
                        vae64_img = refine_image_tensor(vae64_img, patch_size=8, gamma=0.95)
                    vae64_png = dirs["generated"] / f"sample_{idx}_{stage_key}_cls{pred_cls}_vae64.png"
                    save_rgb_png(vae64_img, vae64_png, scale=2)
                    vae_msg += f", {vae64_png.name}"
                    vae_std_str += f", vae64_std={vae64_std_raw:.3f}"

                img_std = float(img_gen.std().item())
                vid_std = float(vid_gen.std().item())
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"  - [{idx}] '{ptxt}' -> pred_class={pred_cls} ({dt_ms:.1f} ms | img_std={img_std:.3f}, vid_std={vid_std:.3f}{vae_std_str}) | "
                    f"saved: {img_png.name}, {aud_wav.name}, {vid_png.name}, {vid_strip_png.name}{vae_msg}"
                )
            if hr_stage_active and args.gen_prompt.strip():
                t_res = 768 if stage_key == "native_768_cfm" else (512 if stage_key == "native_512_cfm" else (384 if stage_key == "native_384_cfm" else (256 if stage_key == "native_256_cfm" else (128 if stage_key == "native_128_cfm" else (96 if stage_key == "native_96_cfm" else 64)))))
                v_mod = model.vae_2d_768_hr if t_res == 768 else (model.vae_2d_512_hr if t_res == 512 else (model.vae_2d_384_hr if t_res == 384 else (model.vae_2d_256_hr if t_res == 256 else (model.vae_2d_128_hr if t_res == 128 else (model.vae_2d_96_hr if t_res == 96 else model.vae_2d_64_hr)))))
                c_mod = model.cfm_latent_768_hr_head if t_res == 768 else (model.cfm_latent_512_hr_head if t_res == 512 else (model.cfm_latent_384_hr_head if t_res == 384 else (model.cfm_latent_256_hr_head if t_res == 256 else (model.cfm_latent_128_hr_head if t_res == 128 else (model.cfm_latent_96_hr_head if t_res == 96 else model.cfm_latent_64_hr_head)))))
                ds_factor = getattr(v_mod, "downsample_factor", 4)
                n_tok = (t_res // ds_factor) * (t_res // ds_factor)
                res_tag = str(t_res)
                ref_caps, ref_embs = [], None
                if args.curated_jsonl and Path(args.curated_jsonl).exists():
                    eff_in_p = 720 if (t_res == 768 and args.inner_size == 240) else (480 if (t_res == 512 and args.inner_size == 240) else (360 if (t_res == 384 and args.inner_size == 240) else args.inner_size))
                    ref_pairs = load_curated_real_pairs_64(args.curated_jsonl, max_items=64, target_size=t_res, inner_size=(eff_in_p if t_res in {256, 384, 512, 768} else None))
                    if ref_pairs:
                        ref_caps = [c for _, c in ref_pairs]
                        ref_toks = torch.tensor([encode_text_utf8_chunk(c, seq_len=56) for c in ref_caps], dtype=torch.long)
                        ref_embs = F.normalize(model.encode_cfm_text_cond(ref_toks, stage_key=stage_key), dim=-1)
                for p_idx, ptxt in enumerate(prompts):
                    pt0 = time.perf_counter()
                    p_tok = torch.tensor([encode_text_utf8_chunk(ptxt, seq_len=56)], dtype=torch.long)
                    p_cond = model.encode_cfm_text_cond(p_tok, stage_key=stage_key)
                    nn_msg = ""
                    if ref_embs is not None:
                        sims = (F.normalize(p_cond, dim=-1) @ ref_embs.t()).squeeze(0)
                        top_vals, top_idxs = torch.topk(sims, k=min(2, len(ref_caps)))
                        nn_parts = [f"'{ref_caps[int(ti)]}' ({float(tv):.3f})" for tv, ti in zip(top_vals, top_idxs)]
                        nn_msg = f" | nearest=[{', '.join(nn_parts)}]"
                    pz_norm = c_mod.sample(
                        p_cond, n_tokens=n_tok, steps=args.gen_steps, watermark=True, solver=args.gen_solver,
                        cfg_scale=args.cfg_scale, latent_clamp=2.2, norm_rescale=True, ref_cond=None,
                        cfg_cutoff_t=args.cfg_cutoff_t,
                    )
                    p_img = v_mod.decode(v_mod.unnormalize_latent(pz_norm))[0].clamp(0.0, 1.0)
                    p_std = float(p_img.std().item())
                    p_png = dirs["generated"] / f"sample_prompt_{p_idx}_vae{res_tag}.png"
                    if use_refiner:
                        ref_fn = refine_adaptive_tensor if stage_key in {"combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"} else (refine_shaded_3d_tensor if stage_key == "solid_3d_cfm" else refine_line_art_tensor)
                        p_img = ref_fn(p_img, sharpen_alpha=(0.40 if stage_key == "solid_3d_cfm" else 0.65), upscale_factor=(1 if t_res >= 384 else 2))
                        save_rgb_png(p_img, p_png, scale=1)
                    else:
                        save_rgb_png(p_img, p_png, scale=(1 if t_res >= 256 else 2), smooth=True)
                    pdt = (time.perf_counter() - pt0) * 1000.0
                    print(f"  - [prompt_{p_idx}] '{ptxt}' ({pdt:.1f} ms | vae{res_tag}_std={p_std:.3f}{nn_msg}) | saved: {p_png.name}")
            if ("native_768_cfm" in model.stage_id_heads or "native_512_cfm" in model.stage_id_heads or "native_384_cfm" in model.stage_id_heads or "native_256_cfm" in model.stage_id_heads or "native_128_cfm" in model.stage_id_heads or "native_96_cfm" in model.stage_id_heads or "combine_group_cfm" in model.stage_id_heads or "solid_3d_cfm" in model.stage_id_heads or "transparent_image_cfm" in model.stage_id_heads or "real_image_cfm" in model.stage_id_heads) and not args.gen_prompt.strip():
                t_res = 768 if stage_key == "native_768_cfm" else (512 if stage_key == "native_512_cfm" else (384 if stage_key == "native_384_cfm" else (256 if stage_key == "native_256_cfm" else (128 if stage_key == "native_128_cfm" else (96 if stage_key == "native_96_cfm" else 64)))))
                v_mod = model.vae_2d_768_hr if t_res == 768 else (model.vae_2d_512_hr if t_res == 512 else (model.vae_2d_384_hr if t_res == 384 else (model.vae_2d_256_hr if t_res == 256 else (model.vae_2d_128_hr if t_res == 128 else (model.vae_2d_96_hr if t_res == 96 else model.vae_2d_64_hr)))))
                c_mod = model.cfm_latent_768_hr_head if t_res == 768 else (model.cfm_latent_512_hr_head if t_res == 512 else (model.cfm_latent_384_hr_head if t_res == 384 else (model.cfm_latent_256_hr_head if t_res == 256 else (model.cfm_latent_128_hr_head if t_res == 128 else (model.cfm_latent_96_hr_head if t_res == 96 else model.cfm_latent_64_hr_head)))))
                ds_factor = getattr(v_mod, "downsample_factor", 4)
                n_tok = (t_res // ds_factor) * (t_res // ds_factor)
                res_tag = str(t_res)
                eff_in_g = 720 if (t_res == 768 and args.inner_size == 240) else (480 if (t_res == 512 and args.inner_size == 240) else (360 if (t_res == 384 and args.inner_size == 240) else args.inner_size))
                real_pairs = load_curated_real_pairs_64(args.curated_jsonl, max_items=32, target_size=t_res, inner_size=(eff_in_g if t_res in {256, 384, 512, 768} else None))
                for r_idx, (gt_img, r_cap) in enumerate(real_pairs):
                    rt0 = time.perf_counter()
                    rec_msg = ""
                    if args.include_recon:
                        mu_gt, _ = v_mod.encode(gt_img.unsqueeze(0))
                        gt_rec = v_mod.decode(mu_gt)[0].clamp(0.0, 1.0)
                        rec_png = dirs["generated"] / f"sample_real_{r_idx}_recon{res_tag}.png"
                        if use_refiner:
                            ref_fn = refine_adaptive_tensor if stage_key in {"combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"} else (refine_shaded_3d_tensor if stage_key == "solid_3d_cfm" else refine_line_art_tensor)
                            gt_rec_out = ref_fn(gt_rec, sharpen_alpha=(0.35 if stage_key == "solid_3d_cfm" else 0.55), upscale_factor=(1 if t_res >= 384 else 2))
                            save_rgb_png(gt_rec_out, rec_png, scale=1)
                        else:
                            save_rgb_png(gt_rec, rec_png, scale=2, smooth=True)
                        rec_msg = f", {rec_png.name}"

                    r_tok = torch.tensor([encode_text_utf8_chunk(r_cap, seq_len=56)], dtype=torch.long)
                    r_cond = model.encode_cfm_text_cond(r_tok, stage_key=stage_key)
                    rz_norm = c_mod.sample(
                        r_cond, n_tokens=n_tok, steps=args.gen_steps, watermark=True, solver=args.gen_solver,
                        cfg_scale=args.cfg_scale, latent_clamp=2.2, norm_rescale=True, ref_cond=None,
                        cfg_cutoff_t=args.cfg_cutoff_t,
                    )
                    r_img = v_mod.decode(v_mod.unnormalize_latent(rz_norm))[0].clamp(0.0, 1.0)
                    r_std = float(r_img.std().item())
                    r_png = dirs["generated"] / f"sample_real_{r_idx}_vae{res_tag}.png"
                    if use_refiner:
                        ref_fn = refine_adaptive_tensor if stage_key in {"combine_group_cfm", "native_96_cfm", "native_128_cfm", "native_256_cfm", "native_384_cfm", "native_512_cfm", "native_768_cfm"} else (refine_shaded_3d_tensor if stage_key == "solid_3d_cfm" else refine_line_art_tensor)
                        r_img = ref_fn(r_img, sharpen_alpha=(0.40 if stage_key == "solid_3d_cfm" else 0.65), upscale_factor=(1 if t_res >= 384 else 2))
                        save_rgb_png(r_img, r_png, scale=1)
                    else:
                        save_rgb_png(r_img, r_png, scale=(1 if t_res >= 256 else 2), smooth=True)
                    rdt = (time.perf_counter() - rt0) * 1000.0
                    print(f"  - [real_{r_idx}] '{r_cap}' ({rdt:.1f} ms | vae{res_tag}_std={r_std:.3f}) | saved: {r_png.name}{rec_msg}")

    elif args.mode == "drama_pipeline":
        target_path = out_path
        if not target_path.exists():
            for cand_name in ("gutenberg_stemdna_curriculum-v27.pt", "gutenberg_stemdna_curriculum-v26.pt", "gutenberg_stemdna_curriculum-v25.pt"):
                cand = dirs["models"] / cand_name
                if cand.exists():
                    target_path = cand
                    break
        if not target_path.exists():
            raise FileNotFoundError(f"No trained model found in {dirs['models']}")
        model, _ = load_product_bundle(target_path)
        model.eval()
        stage_key = "drama_director" if "drama_director" in model.stage_id_heads else (
            "cross_modal_cfm" if "cross_modal_cfm" in model.stage_id_heads else "multilingual_global"
        )
        storyboard_shots = [
            {"shot_id": 1, "type": "ESTABLISH", "cam": "PAN", "lang": "en", "target_frames": 16, "prompt": "SHOT=ESTABLISH CAM=PAN L=en square (four)"},
            {"shot_id": 2, "type": "DIALOGUE", "cam": "STATIC", "lang": "fil", "target_frames": 22, "prompt": "SHOT=DIALOGUE CAM=STATIC L=fil parisukat (apat)"},
            {"shot_id": 3, "type": "ACTION", "cam": "DOLLY", "lang": "ja", "target_frames": 14, "prompt": "SHOT=ACTION CAM=DOLLY L=ja 三角形 (五)"},
            {"shot_id": 4, "type": "FOLEY", "cam": "TILT", "lang": "es", "target_frames": 20, "prompt": "SHOT=FOLEY CAM=TILT L=es triángulo (cinco)"},
        ]
        print(f"[AI Drama Director] Model={target_path.name} | Stage={stage_key} | Shots={len(storyboard_shots)} | DTW Sync=ON")
        episode_manifest: List[Dict[str, Any]] = []
        with torch.no_grad():
            for shot in storyboard_shots:
                t0 = time.perf_counter()
                tok = torch.tensor([encode_text_utf8_chunk(shot["prompt"], seq_len=56)], dtype=torch.long)
                out_id = model.identify("text", tok, stage_key=stage_key)
                pred_cls = int(out_id["logits"].argmax(dim=-1).item())
                cond = out_id["embedding"]

                # 1. Image-First Keyframe
                kf_patches = model.cfm_image_head.sample(cond, n_tokens=4, steps=args.gen_steps, watermark=True, solver=args.gen_solver)
                kf_img = unpatchify_image_batch(kf_patches, patch_size=model.config.patch_size)[0]
                if not args.no_refine:
                    kf_img = refine_image_tensor(kf_img, patch_size=model.config.patch_size)
                kf_path = dirs["drama"] / f"shot_{shot['shot_id']:02d}_{shot['lang']}_keyframe.png"
                save_rgb_png(kf_img, kf_path, scale=4)

                # 2. Keyframed Video Shot
                vid_tub = model.cfm_video_head.sample(cond, n_tokens=16, steps=args.gen_steps, watermark=True, solver=args.gen_solver)
                vid_gen = untubeletify_video_batch(vid_tub, t_step=2, patch_size=model.config.patch_size)[0]
                if not args.no_refine:
                    vid_gen = refine_video_tensor(vid_gen, patch_size=model.config.patch_size)
                strip_path = dirs["drama"] / f"shot_{shot['shot_id']:02d}_{shot['lang']}_strip.png"
                sep = torch.zeros(3, vid_gen.size(2), 2, dtype=vid_gen.dtype)
                vid_strip = torch.cat([vid_gen[:, 0], sep, vid_gen[:, 2], sep, vid_gen[:, 5], sep, vid_gen[:, 7]], dim=2)
                save_rgb_png(vid_strip, strip_path, scale=4)

                # 3. Audio Stem + DTW Multilingual Sync
                aud_spec = model.cfm_audio_head.sample(cond, n_tokens=16, steps=args.gen_steps, watermark=True, solver=args.gen_solver)[0]
                if not args.no_refine:
                    aud_spec = refine_audio_spectrogram(aud_spec)
                synced_spec, dtw_info = dtw_align_spectrogram(aud_spec, target_frames=shot["target_frames"])
                wav_path = dirs["drama"] / f"shot_{shot['shot_id']:02d}_{shot['lang']}_synced.wav"
                save_spec_wav(synced_spec, wav_path)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                episode_manifest.append({
                    "shot_id": shot["shot_id"],
                    "shot_type": shot["type"],
                    "camera": shot["cam"],
                    "lang": shot["lang"],
                    "pred_concept_id": pred_cls,
                    "keyframe_png": kf_path.name,
                    "video_strip_png": strip_path.name,
                    "synced_wav": wav_path.name,
                    "dtw_sync": dtw_info,
                    "latency_ms": round(dt_ms, 1),
                    "provenance": "SynthID+AudioSeal+C2PA-v2.5",
                })
                print(
                    f"  - Shot {shot['shot_id']:02d} [{shot['type']:<9} | {shot['cam']:<6} | {shot['lang']:<3}] -> cls={pred_cls} | "
                    f"DTW {dtw_info['src_frames']}->{dtw_info['tgt_frames']}f (ratio={dtw_info['stretch_ratio']}, cost={dtw_info['dtw_cost']}) | {dt_ms:.1f} ms"
                )
        manifest_path = dirs["drama"] / "drama_episode_manifest.json"
        manifest_path.write_text(json.dumps({
            "episode": "StemDNA_CPU_MicroDrama_01",
            "model": target_path.name,
            "provenance_policy": "SynthID+AudioSeal+C2PA-v2.5",
            "shots": episode_manifest,
        }, indent=2), encoding="utf-8")
        print(f"[Saved Episode Manifest] {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
