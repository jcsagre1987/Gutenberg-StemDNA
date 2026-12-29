"""
Foundational Capabilities Evaluator & Immutable Archive Generator (v10)
for Gutenberg StemDNA (v21+ / v23+ / v25+ / v26+ / v28+ / v30+ / v32+).

Evaluates ALL completed capabilities in a checkpoint:
  1. Standard curriculum retention & latency (all completed units via evaluate_completed_units)
  2. Exhaustive combinatorial & structural probes for completed foundational units:
     - Stage 1   (identity)            : 8 text glyphs + 8 spatial image grids
     - Stage 2   (sequence)            : 16 step-1 / step-2 sequence patterns
     - Stage 3   (matching_sorting)    : 32 odd-one-out array positions
     - Stage 3.5 (comp_gen)            : 192 compositional combinations + slot unbinding
     - Stage 4.1 (math_l1_addition)    : 36 exhaustive addition pairs
     - Stage 4.2 (math_l2_subtraction) : 64 exhaustive subtraction pairs + slot unbinding
     - Stage 4.3 (math_l3_multiplication): 30 exhaustive multiplication pairs
     - Stage 4.4 (math_l4_division)    : 40 exhaustive division pairs (1- & 2-digit dividend)
     - Stage 4.5 (math_l5_fraction)    : 24 exhaustive fraction pairs
     - Stage 4.6 (math_l6_ratio)       : 96 exhaustive ratio pairs
     - Stage 4.7 (math_l7_decimal)     : 288 exhaustive decimal pairs
     - Stage 5   (logic)               : 232 exhaustive conditional logic cases
     - Stage 6   (spatial)             : 8 spatial shapes + 8 spatial image grids
     - Stage 7   (mm_image)            : 8 shapes + clean/noisy image + CFM velocity MSE
     - Stage 8   (mm_audio)            : 8 tones + clean/noisy audio + CFM velocity MSE
     - Stage 9   (mm_video)            : 8 motions + clean/noisy video + CFM velocity MSE
     - Stage 10  (multilingual_core)   : 96 UTF-8 cases (6 langs x 2 templates x 8 concepts) + image
     - Stage 11  (multilingual_global) : 192 UTF-8 cases (12 langs x 2 templates x 8 concepts) + image
       with per-language / per-script accuracy breakdown.
     - Stage 12  (cross_modal_cfm)     : 480 UTF-8 cases (12 langs x 5 modes [T2I,I2I,T2A,T2V,I2V] x 8 concepts)
       + per-mode / per-language accuracy & Image/Audio/Video CFM velocity MSE.
     - Stage 13  (drama_director)      : 480 UTF-8 cases (12 langs x 5 modes x 8 concepts) + image
       + PosEmbed CFM Image/Audio/Video velocity MSE.
     - Stage 14  (vae_latent_bridge)   : 96 UTF-8 cases (12 langs x 8 concepts) + image
       + 32x32 Causal VAE recon MSE & Latent CFM velocity MSE.
     - Stage 15  (real_image_prep)     : 192 UTF-8 cases (12 langs x 2 modes [T2I,I2I] x 8 concepts) + image
       + 64x64 Causal VAE recon MSE & T2I/I2I Latent-64 CFM velocity MSE.

Automatically saves an immutable, auto-incremented archive record to:
  <work_dir>/foundational_records/foundational_record_XX.md
  <work_dir>/foundational_records/foundational_record_XX.json
(incrementing 01 -> 02 -> ... -> 09 never overwriting prior records).
"""

import argparse
import datetime as _dt
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F


def load_trainer_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("stemdna_trainer", str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load trainer module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stemdna_trainer"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_train_signatures(datasets_dir: Path, unit_code: str, unit_key: str) -> Set[str]:
    safe_code = unit_code.replace(".", "_")
    chunk_file = datasets_dir / f"curriculum_chunk_v18_{safe_code}_{unit_key}.jsonl"
    sigs: Set[str] = set()
    if not chunk_file.exists():
        return sigs
    with chunk_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                sigs.add(" ".join(row.get("prompt", "").strip().split()))
    return sigs


def build_exhaustive_identity() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        glyphs = "*" * label if label > 0 else "0"
        cases.append({
            "prompt": f"S1 ID qty={glyphs} val={label}",
            "label": label,
            "group": "text_glyph",
        })
    return cases


def build_exhaustive_sequence() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for step in (1, 2):
            seq_full = [((label - 3 * step) % 8), ((label - 2 * step) % 8), ((label - step) % 8)]
            cases.append({
                "prompt": f"S2 SEQ next {seq_full}",
                "label": label,
                "group": f"step_{step}",
            })
    return cases


def build_exhaustive_sorting() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        base = (label + 3) % 8
        for pos in range(4):
            arr = [base, base, base, base]
            arr[pos] = (base + 1) % 8
            cases.append({
                "prompt": f"S3 SORT odd {arr} val={label}",
                "label": label,
                "group": f"pos_{pos}",
            })
    return cases


def build_exhaustive_addition() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for a in range(label + 1):
            b = label - a
            cases.append({
                "prompt": f"S4 L1 ADD {a} + {b} =",
                "label": label, "a": a, "b": b, "group": "add_all",
            })
    return cases


def build_exhaustive_subtraction() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for b in range(8):
            a = label + b
            group = "2digit_a" if a >= 10 else "1digit_a"
            cases.append({
                "prompt": f"S4 L2 SUB {a} - {b} =",
                "label": label, "a": a, "b": b, "op": 0, "group": group,
            })
    return cases


def build_exhaustive_multiplication() -> List[Dict[str, Any]]:
    cases = []
    for b in range(1, 8):
        cases.append({"prompt": f"S4 L3 MUL 0 * {b} =", "label": 0, "group": "zero_mul"})
    for a in range(1, 8):
        cases.append({"prompt": f"S4 L3 MUL {a} * 0 =", "label": 0, "group": "zero_mul"})
    for label in range(1, 8):
        for a in range(1, label + 1):
            if label % a == 0:
                b = label // a
                cases.append({
                    "prompt": f"S4 L3 MUL {a} * {b} =",
                    "label": label, "group": "nonzero_mul",
                })
    return cases


def build_exhaustive_division() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for b in range(1, 6):
            a = label * b
            group = "2digit_a" if a >= 10 else "1digit_a"
            cases.append({
                "prompt": f"S4 L4 DIV {a} / {b} =",
                "label": label, "group": group,
            })
    return cases


def build_exhaustive_fraction() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for denom in (2, 3, 4):
            whole = label * denom
            group = "2digit_whole" if whole >= 10 else "1digit_whole"
            cases.append({
                "prompt": f"S4 L5 FRAC 1/{denom} of {whole} =",
                "label": label, "group": group,
            })
    return cases


def build_exhaustive_ratio() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for base_a in range(1, 5):
            for k in range(1, 4):
                cases.append({
                    "prompt": f"S4 L6 RATIO {base_a}:{label} = {base_a * k}:?",
                    "label": label, "group": f"scale_{k}",
                })
    return cases


def build_exhaustive_decimal() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        total_tenths = label * 10
        for a_tenths in range(total_tenths + 1):
            b_tenths = total_tenths - a_tenths
            group = "whole_int" if (a_tenths % 10 == 0 and b_tenths % 10 == 0) else "decimal_tenths"
            cases.append({
                "prompt": f"S4 L7 DEC {a_tenths / 10:.1f} + {b_tenths / 10:.1f} =",
                "label": label, "group": group,
            })
    return cases


def build_exhaustive_logic() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for b in range(8):
            for a in range(b + 1, 9):
                if a == 8 and b < 7:
                    continue
                cases.append({
                    "prompt": f"S5 LOGIC IF {a}>{b} THEN {label} ELSE {(label + 3) % 8}",
                    "label": label,
                    "group": "b7_a8" if a == 8 else "a_gt_b",
                })
    return cases


def build_exhaustive_spatial() -> List[Dict[str, Any]]:
    shapes = ["point", "hline", "vline", "diag", "square", "triangle", "cross", "frame"]
    return [
        {"prompt": f"S6 SPATIAL shape={shapes[label]} id={label}", "label": label, "group": "spatial_shape"}
        for label in range(8)
    ]


def build_exhaustive_mm_image() -> List[Dict[str, Any]]:
    shapes = ["point", "hline", "vline", "diag", "square", "triangle", "cross", "frame"]
    return [
        {"prompt": f"S7 MM_IMG shape={shapes[label]} id={label}", "label": label, "group": "mm_image"}
        for label in range(8)
    ]


def build_exhaustive_mm_audio() -> List[Dict[str, Any]]:
    return [
        {"prompt": f"S8 MM_AUD tone_class={label}", "label": label, "group": "mm_audio"}
        for label in range(8)
    ]


def build_exhaustive_mm_video() -> List[Dict[str, Any]]:
    return [
        {"prompt": f"S9 MM_VID motion_class={label}", "label": label, "group": "mm_video"}
        for label in range(8)
    ]


def build_exhaustive_multilingual(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for lang, spec in concepts_dict.items():
        for tpl in spec["tpl"]:
            for label in range(8):
                prompt = tpl.format(s=spec["shapes"][label], n=spec["nums"][label])
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"lang_{lang}",
                })
    return cases


def build_exhaustive_cross_modal(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    modes = ["T2I", "I2I", "T2A", "T2V", "I2V"]
    for mode_tag in modes:
        for lang, spec in concepts_dict.items():
            for label in range(8):
                prompt = f"{mode_tag} L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"mode_{mode_tag}",
                    "lang": lang,
                })
    return cases


def build_exhaustive_vae_bridge(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for lang, spec in concepts_dict.items():
        for label in range(8):
            prompt = f"VAE L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
            cases.append({
                "prompt": prompt,
                "label": label,
                "group": f"lang_{lang}",
                "lang": lang,
            })
    return cases


def build_exhaustive_real_image_prep(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for mode_tag in ("T2I", "I2I"):
        for lang, spec in concepts_dict.items():
            for label in range(8):
                prompt = f"{mode_tag} IMG64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"mode_{mode_tag}",
                    "lang": lang,
                })
    return cases


def build_exhaustive_real_image_cfm(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for mode_tag in ("T2I", "I2I"):
        for lang, spec in concepts_dict.items():
            for label in range(8):
                prompt = f"{mode_tag} REAL64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"mode_{mode_tag}",
                    "lang": lang,
                })
    return cases


def build_exhaustive_transparent_image_cfm(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for mode_tag in ("T2I", "I2I"):
        for lang, spec in concepts_dict.items():
            for label in range(8):
                prompt = f"{mode_tag} REAL64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"mode_{mode_tag}",
                    "lang": lang,
                })
    return cases


def build_exhaustive_solid_3d_cfm(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for mode_tag in ("T2I", "I2I"):
        for lang, spec in concepts_dict.items():
            for label in range(8):
                prompt = f"{mode_tag} REAL64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"mode_{mode_tag}",
                    "lang": lang,
                })
    return cases


def build_exhaustive_combine_group_cfm(concepts_dict: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, Any]]:
    cases = []
    for mode_tag in ("T2I", "I2I"):
        for lang, spec in concepts_dict.items():
            for label in range(8):
                prompt = f"{mode_tag} REAL64 L={lang} {spec['shapes'][label]} ({spec['nums'][label]})"
                cases.append({
                    "prompt": prompt,
                    "label": label,
                    "group": f"mode_{mode_tag}",
                    "lang": lang,
                })
    return cases


def build_exhaustive_comp_gen() -> List[Dict[str, Any]]:
    cases = []
    for label in range(8):
        for b in range(8):
            a = label + b
            cases.append({
                "prompt": f"S3.5 COMP {a} - {b} =",
                "label": label, "a": a, "b": b, "op": 0, "group": "sub_std",
            })
            cases.append({
                "prompt": f"S3.5 COMP  {a} -  {b} =",
                "label": label, "a": a, "b": b, "op": 0, "group": "sub_jitter",
            })
            cases.append({
                "prompt": f"S3.5 COMP inv {b} + ? = {a}",
                "label": label, "a": a, "b": b, "op": 1, "group": "inv_add",
            })
    return cases


@torch.no_grad()
def evaluate_probe_cases(
    mod: Any,
    model: Any,
    unit_key: str,
    cases: List[Dict[str, Any]],
    train_sigs: Set[str],
    check_image: bool = False,
    check_audio: bool = False,
    check_video: bool = False,
    show_failures: int = 8,
) -> Dict[str, Any]:
    if unit_key not in model.stage_id_heads or not cases:
        return {"available": False, "unit_key": unit_key}

    model.eval()
    is_utf8 = unit_key in {"multilingual_core", "multilingual_global", "cross_modal_cfm", "drama_director", "vae_latent_bridge", "real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"} and hasattr(mod, "encode_text_utf8_chunk")
    enc_fn = mod.encode_text_utf8_chunk if is_utf8 else mod.encode_text_chunk
    p_len = 56 if is_utf8 else mod.PROMPT_SEQ_LEN

    prompt_ids = torch.tensor(
        [enc_fn(c["prompt"], seq_len=p_len) for c in cases],
        dtype=torch.long,
    )
    labels = torch.tensor([c["label"] for c in cases], dtype=torch.long)

    out = model.identify("text", prompt_ids, stage_key=unit_key)
    logits = out["logits"]
    probs = F.softmax(logits, dim=-1)
    preds = logits.argmax(dim=-1)
    confs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)
    correct = (preds == labels)

    img_acc = None
    img_noisy_acc = None
    aud_acc = None
    aud_noisy_acc = None
    vid_acc = None
    vid_noisy_acc = None
    cfm_mse = None
    cfm_image_mse = None
    cfm_audio_mse = None
    cfm_video_mse = None
    vae_recon_mse = None
    mm_rng = random.Random(2026)

    if check_image:
        imgs = torch.tensor([mod.render_spatial_grid(c["label"]) for c in cases], dtype=torch.float32)
        img_out = model.identify("image", imgs, stage_key=unit_key)
        img_acc = float((img_out["logits"].argmax(dim=-1) == labels).float().mean().item())
        if unit_key == "mm_image" and hasattr(model, "cfm_image_head"):
            noisy_imgs = torch.clamp(imgs + torch.randn_like(imgs) * 0.08, 0.0, 1.0)
            img_noisy_acc = float((model.identify("image", noisy_imgs, stage_key=unit_key)["logits"].argmax(dim=-1) == labels).float().mean().item())
            x1 = mod.patchify_image_batch(imgs, model.config.patch_size)
            t_mid = torch.full((x1.size(0), 1), 0.5, dtype=x1.dtype)
            cfm_mse = float(F.mse_loss(model.cfm_image_head(0.5 * x1, t_mid, out["embedding"]), x1).item())

    if check_audio and hasattr(mod, "render_audio_spectrogram"):
        auds = torch.tensor([mod.render_audio_spectrogram(c["label"]) for c in cases], dtype=torch.float32)
        aud_out = model.identify("audio", auds, stage_key=unit_key)
        aud_acc = float((aud_out["logits"].argmax(dim=-1) == labels).float().mean().item())
        noisy_auds = torch.tensor([mod.render_audio_spectrogram(c["label"], jitter=0.08, rng=mm_rng) for c in cases], dtype=torch.float32)
        aud_noisy_acc = float((model.identify("audio", noisy_auds, stage_key=unit_key)["logits"].argmax(dim=-1) == labels).float().mean().item())
        if hasattr(model, "cfm_audio_head"):
            t_mid = torch.full((auds.size(0), 1), 0.5, dtype=auds.dtype)
            cfm_mse = float(F.mse_loss(model.cfm_audio_head(0.5 * auds, t_mid, out["embedding"]), auds).item())

    if check_video and hasattr(mod, "render_video_clip"):
        vids = torch.tensor([mod.render_video_clip(c["label"]) for c in cases], dtype=torch.float32)
        vid_out = model.identify("video", vids, stage_key=unit_key)
        vid_acc = float((vid_out["logits"].argmax(dim=-1) == labels).float().mean().item())
        noisy_vids = torch.tensor([mod.render_video_clip(c["label"], jitter=0.06, rng=mm_rng) for c in cases], dtype=torch.float32)
        vid_noisy_acc = float((model.identify("video", noisy_vids, stage_key=unit_key)["logits"].argmax(dim=-1) == labels).float().mean().item())
        if hasattr(model, "cfm_video_head"):
            x1 = mod.tubeletify_video_batch(vids, 2, model.config.patch_size)
            t_mid = torch.full((x1.size(0), 1), 0.5, dtype=x1.dtype)
            cfm_mse = float(F.mse_loss(model.cfm_video_head(0.5 * x1, t_mid, out["embedding"]), x1).item())

    if unit_key == "vae_latent_bridge" and hasattr(model, "vae_2d") and hasattr(model, "cfm_latent_head"):
        cond = out["embedding"]
        imgs_v = torch.tensor([mod.render_spatial_grid(c["label"]) for c in cases], dtype=torch.float32)
        recon_v, z_v, _, _ = model.vae_2d(imgs_v)
        vae_recon_mse = float(F.mse_loss(recon_v, imgs_v).item())
        z_norm_v = model.vae_2d.normalize_latent(z_v) if hasattr(model.vae_2d, "normalize_latent") else z_v
        z_tok_v = z_norm_v.flatten(2).transpose(1, 2)
        t_mid = torch.full((cond.size(0), 1), 0.5, dtype=cond.dtype)
        cfm_mse = float(F.mse_loss(model.cfm_latent_head(0.5 * z_tok_v, t_mid, cond), z_tok_v).item())

    if unit_key == "real_image_prep" and hasattr(model, "vae_2d_64") and hasattr(model, "cfm_latent_64_head"):
        cond = out["embedding"]
        imgs_64 = torch.tensor([mod.render_spatial_grid(c["label"], size=64) for c in cases], dtype=torch.float32)
        recon_64, z_64, _, _ = model.vae_2d_64(imgs_64)
        vae_recon_mse = float(F.mse_loss(recon_64, imgs_64).item())
        z_tok_64 = model.vae_2d_64.normalize_latent(z_64).flatten(2).transpose(1, 2)
        t_mid = torch.full((cond.size(0), 1), 0.5, dtype=cond.dtype)
        t2i_mse = float(F.mse_loss(model.cfm_latent_64_head(0.5 * z_tok_64, t_mid, cond, ref_cond=None), z_tok_64).item())
        i2i_mse = float(F.mse_loss(model.cfm_latent_64_head(0.5 * z_tok_64, t_mid, cond, ref_cond=z_tok_64), z_tok_64).item())
        cfm_image_mse = t2i_mse
        cfm_video_mse = i2i_mse
        cfm_mse = 0.5 * (t2i_mse + i2i_mse)

    if unit_key in {"real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"} and hasattr(model, "vae_2d_64_hr") and hasattr(model, "cfm_latent_64_hr_head"):
        cond = out["embedding"]
        imgs_64 = torch.tensor([mod.render_spatial_grid(c["label"], size=64) for c in cases], dtype=torch.float32)
        recon_64, z_64, _, _ = model.vae_2d_64_hr(imgs_64)
        vae_recon_mse = float(F.mse_loss(recon_64, imgs_64).item())
        z_tok_64 = model.vae_2d_64_hr.normalize_latent(z_64).flatten(2).transpose(1, 2)
        t_mid = torch.full((cond.size(0), 1), 0.5, dtype=cond.dtype)
        t2i_mse = float(F.mse_loss(model.cfm_latent_64_hr_head(0.5 * z_tok_64, t_mid, cond, ref_cond=None), z_tok_64).item())
        i2i_mse = float(F.mse_loss(model.cfm_latent_64_hr_head(0.5 * z_tok_64, t_mid, cond, ref_cond=z_tok_64), z_tok_64).item())
        cfm_image_mse = t2i_mse
        cfm_video_mse = i2i_mse
        cfm_mse = 0.5 * (t2i_mse + i2i_mse)

    if unit_key in {"cross_modal_cfm", "drama_director"} and hasattr(model, "cfm_image_head"):
        cond = out["embedding"]
        t_mid = torch.full((cond.size(0), 1), 0.5, dtype=cond.dtype)
        imgs_cm = torch.tensor([mod.render_spatial_grid(c["label"]) for c in cases], dtype=torch.float32)
        x1_i = mod.patchify_image_batch(imgs_cm, model.config.patch_size)
        cfm_image_mse = float(F.mse_loss(model.cfm_image_head(0.5 * x1_i, t_mid, cond), x1_i).item())
        auds_cm = torch.tensor([mod.render_audio_spectrogram(c["label"]) for c in cases], dtype=torch.float32)
        cfm_audio_mse = float(F.mse_loss(model.cfm_audio_head(0.5 * auds_cm, t_mid, cond), auds_cm).item())
        vids_cm = torch.tensor([mod.render_video_clip(c["label"]) for c in cases], dtype=torch.float32)
        x1_v = mod.tubeletify_video_batch(vids_cm, 2, model.config.patch_size)
        cfm_video_mse = float(F.mse_loss(model.cfm_video_head(0.5 * x1_v, t_mid, cond), x1_v).item())
        cfm_mse = (cfm_image_mse + cfm_audio_mse + cfm_video_mse) / 3.0

    slot_a_acc = None
    slot_b_acc = None
    slot_op_acc = None
    if "logits_a" in out and "a" in cases[0] and "op" in cases[0]:
        a_tgt = torch.tensor([c["a"] for c in cases], dtype=torch.long)
        b_tgt = torch.tensor([c["b"] for c in cases], dtype=torch.long)
        op_tgt = torch.tensor([c["op"] for c in cases], dtype=torch.long)
        slot_a_acc = float((out["logits_a"].argmax(dim=-1) == a_tgt).float().mean().item())
        slot_b_acc = float((out["logits_b"].argmax(dim=-1) == b_tgt).float().mean().item())
        slot_op_acc = float((out["logits_op"].argmax(dim=-1) == op_tgt).float().mean().item())

    seen_idx, unseen_idx = [], []
    groups: Dict[str, List[int]] = {}
    langs_map: Dict[str, List[int]] = {}
    failures: List[Dict[str, Any]] = []

    for i, c in enumerate(cases):
        norm = " ".join(c["prompt"].strip().split())
        is_seen = norm in train_sigs
        (seen_idx if is_seen else unseen_idx).append(i)
        groups.setdefault(c["group"], []).append(i)
        if "lang" in c:
            langs_map.setdefault(c["lang"], []).append(i)
        if not bool(correct[i].item()):
            failures.append({
                "prompt": c["prompt"],
                "target": c["label"],
                "pred": int(preds[i].item()),
                "conf": round(float(confs[i].item()), 4),
                "seen": is_seen,
                "group": c["group"],
            })

    def subset_acc(idxs: List[int]) -> Tuple[float, int, int]:
        if not idxs:
            return 0.0, 0, 0
        hits = int(correct[idxs].sum().item())
        return hits / len(idxs), hits, len(idxs)

    ov_acc, ov_h, ov_n = subset_acc(list(range(len(cases))))
    se_acc, se_h, se_n = subset_acc(seen_idx)
    un_acc, un_h, un_n = subset_acc(unseen_idx)
    group_stats = {g: subset_acc(idxs) for g, idxs in groups.items()}

    return {
        "available": True,
        "unit_key": unit_key,
        "overall": {"acc": round(ov_acc, 4), "hits": ov_h, "total": ov_n},
        "seen": {"acc": round(se_acc, 4), "hits": se_h, "total": se_n},
        "unseen": {"acc": round(un_acc, 4), "hits": un_h, "total": un_n},
        "groups": {g: {"acc": round(ga, 4), "hits": gh, "total": gn} for g, (ga, gh, gn) in group_stats.items()},
        "langs": {lg: {"acc": round(la, 4), "hits": lh, "total": ln} for lg, idxs in langs_map.items() for (la, lh, ln) in [subset_acc(idxs)]},
        "image_acc": round(img_acc, 4) if img_acc is not None else None,
        "image_noisy_acc": round(img_noisy_acc, 4) if img_noisy_acc is not None else None,
        "audio_acc": round(aud_acc, 4) if aud_acc is not None else None,
        "audio_noisy_acc": round(aud_noisy_acc, 4) if aud_noisy_acc is not None else None,
        "video_acc": round(vid_acc, 4) if vid_acc is not None else None,
        "video_noisy_acc": round(vid_noisy_acc, 4) if vid_noisy_acc is not None else None,
        "cfm_mse": round(cfm_mse, 4) if cfm_mse is not None else None,
        "cfm_image_mse": round(cfm_image_mse, 4) if cfm_image_mse is not None else None,
        "cfm_audio_mse": round(cfm_audio_mse, 4) if cfm_audio_mse is not None else None,
        "cfm_video_mse": round(cfm_video_mse, 4) if cfm_video_mse is not None else None,
        "vae_recon_mse": round(vae_recon_mse, 4) if vae_recon_mse is not None else None,
        "slot_a_acc": round(slot_a_acc, 4) if slot_a_acc is not None else None,
        "slot_b_acc": round(slot_b_acc, 4) if slot_b_acc is not None else None,
        "slot_op_acc": round(slot_op_acc, 4) if slot_op_acc is not None else None,
        "mean_conf": round(float(confs.mean().item()), 4),
        "failures": failures[:show_failures],
        "total_failures": len(failures),
    }


def next_record_number(archive_dir: Path) -> int:
    archive_dir.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for p in archive_dir.glob("foundational_record_*.json"):
        m = re.match(r"foundational_record_(\d+)\.json$", p.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
    for p in archive_dir.glob("foundational_record_*.md"):
        m = re.match(r"foundational_record_(\d+)\.md$", p.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def format_markdown_record(
    rec_num: int,
    timestamp_utc: str,
    model_path: Path,
    payload: Dict[str, Any],
    total_params: int,
    size_mb: float,
    retention_eval: Dict[str, Any],
    probe_results: List[Tuple[str, str, Dict[str, Any]]],
) -> str:
    cfg = payload.get("config", {})
    lines = [
        f"# Foundational Records {rec_num:02d} — Gutenberg StemDNA Capability Archive",
        "",
        "> **Archive Policy**: Immutable baseline score record — **NOT subject to deletion**.",
        "",
        "## Model & Checkpoint Metadata",
        f"- **Record ID**: `Foundational Records {rec_num:02d}`",
        f"- **Timestamp (UTC)**: `{timestamp_utc}`",
        f"- **Model File**: `{model_path.name}` ({size_mb:.2f} MB)",
        f"- **Capability Stage**: `{payload.get('capability_stage', 0)}`",
        f"- **Topology**: `{cfg.get('layer_pattern', 'attn,ssm,attn,ssm,attn')}`",
        f"- **KV Cache Policy**: `kv_cache_ratio={cfg.get('kv_cache_ratio', 0.10)}` (90% capped)",
        f"- **Total Parameters**: `{total_params:,}` (Expanded LoRA Rank: `{cfg.get('lora_rank', 0)}`, Blocks/Layer: `{cfg.get('lora_subspaces', 0)}`)",
        f"- **Mean Curriculum Retention Accuracy**: **{retention_eval['mean_text_id_accuracy']:.4f}**",
        "",
        "## 1. Curriculum Retention Evaluation (Standard Eval Split)",
        "",
        "| Unit | Stage Key | Text ID Acc | Text ID Loss | Text Gen Loss | Image ID Acc | Eval Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for skey, m in retention_eval["units"].items():
        img_str = f"{m['image_id_accuracy']:.4f}" if m["image_id_accuracy"] is not None else "—"
        lines.append(
            f"| {m['unit_code']} | `{skey}` | {m['text_id_accuracy']:.4f} | {m['text_id_loss']:.4f} | "
            f"{m['text_gen_loss']:.4f} | {img_str} | {m['eval_latency_ms']:.2f} |"
        )

    avail_probes = [(code, title, r) for code, title, r in probe_results if r.get("available")]
    if avail_probes:
        lines.extend([
            "",
            "## 2. Exhaustive & Zero-Overlap Capability Probes",
            "",
            "| Unit | Capability Probe | Exhaustive Acc | Hits / Total | Seen Acc | Unseen Acc | Mean Conf | Slot Unbinding (a / b / op) |",
            "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |",
        ])
        for code, title, r in avail_probes:
            ov = r["overall"]
            se = r["seen"]
            un = r["unseen"]
            se_str = f"{se['acc']:.4f} ({se['hits']}/{se['total']})" if se["total"] > 0 else "—"
            un_str = f"{un['acc']:.4f} ({un['hits']}/{un['total']})" if un["total"] > 0 else "— (all in train)"
            if r["slot_a_acc"] is not None:
                slot_str = f"`a={r['slot_a_acc']:.4f}, b={r['slot_b_acc']:.4f}, op={r['slot_op_acc']:.4f}`"
            else:
                slot_str = "—"
            lines.append(
                f"| {code} | {title} | **{ov['acc']:.4f}** | {ov['hits']}/{ov['total']} | "
                f"{se_str} | {un_str} | {r['mean_conf']:.4f} | {slot_str} |"
            )

        mean_probe_acc = sum(r["overall"]["acc"] for _, _, r in avail_probes) / len(avail_probes)
        lines.extend([
            "",
            f"- **Mean Exhaustive Probe Accuracy**: **{mean_probe_acc:.4f}** across {len(avail_probes)} exhaustive suites",
        ])

        mm_rows = [
            (code, title, r) for code, title, r in avail_probes
            if any(r.get(k) is not None for k in ("image_acc", "audio_acc", "video_acc", "cfm_mse"))
        ]
        if mm_rows:
            lines.extend([
                "",
                "### Multimodal & CFM Channel-Robustness Probes",
                "",
                "| Unit | Probe | Clean Modality Acc | Noisy/Channel Acc | CFM Velocity MSE |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ])
            for code, title, r in mm_rows:
                clean_v = r.get("image_acc") if r.get("image_acc") is not None else (r.get("audio_acc") if r.get("audio_acc") is not None else r.get("video_acc"))
                noisy_v = r.get("image_noisy_acc") if r.get("image_noisy_acc") is not None else (r.get("audio_noisy_acc") if r.get("audio_noisy_acc") is not None else r.get("video_noisy_acc"))
                c_str = f"{clean_v:.4f}" if clean_v is not None else "—"
                n_str = f"{noisy_v:.4f}" if noisy_v is not None else "—"
                m_str = f"{r['cfm_mse']:.4f}" if r.get("cfm_mse") is not None else "—"
                lines.append(f"| {code} | {title} | {c_str} | {n_str} | {m_str} |")

        lang_probes = [(code, title, r) for code, title, r in avail_probes if r["unit_key"] in {"multilingual_core", "multilingual_global", "vae_latent_bridge"}]
        for code, title, r in lang_probes:
            lines.extend([
                "",
                f"### Per-Language Breakdown — Stage {code} ({title})",
                "",
                "| Language | Accuracy | Hits / Total |",
                "| :--- | ---: | :---: |",
            ])
            for g, gs in r["groups"].items():
                lang_code = g.replace("lang_", "").upper()
                lines.append(f"| `{lang_code}` | **{gs['acc']:.4f}** | {gs['hits']}/{gs['total']} |")

        vae_probes = [(code, title, r) for code, title, r in avail_probes if r["unit_key"] in {"vae_latent_bridge", "real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"}]
        for code, title, r in vae_probes:
            lines.extend([
                "",
                f"### Causal VAE & Latent CFM Breakdown — Stage {code} ({title})",
                "",
                f"- **VAE Recon MSE**: `{r.get('vae_recon_mse')}` | **Latent CFM MSE**: `{r.get('cfm_mse')}`"
                + (f" (T2I=`{r.get('cfm_image_mse')}`, I2I=`{r.get('cfm_video_mse')}`)" if r["unit_key"] in {"real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"} else ""),
            ])
            if r["unit_key"] in {"real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"}:
                lines.extend([
                    "",
                    "| Mode | Accuracy | Hits / Total |",
                    "| :--- | ---: | :---: |",
                ])
                for g, gs in r["groups"].items():
                    lines.append(f"| `{g.replace('mode_', '')}` | **{gs['acc']:.4f}** | {gs['hits']}/{gs['total']} |")
                if r.get("langs"):
                    lines.extend([
                        "",
                        "| Language | Accuracy | Hits / Total |",
                        "| :--- | ---: | :---: |",
                    ])
                    for lg, lgs in r["langs"].items():
                        lines.append(f"| `{lg.upper()}` | **{lgs['acc']:.4f}** | {lgs['hits']}/{lgs['total']} |")

        cm_probes = [(code, title, r) for code, title, r in avail_probes if r["unit_key"] in {"cross_modal_cfm", "drama_director"}]
        for code, title, r in cm_probes:
            lines.extend([
                "",
                f"### Cross-Modal CFM Breakdown — Stage {code} ({title})",
                "",
                f"- **CFM Image MSE**: `{r.get('cfm_image_mse')}` | **CFM Audio MSE**: `{r.get('cfm_audio_mse')}` | **CFM Video MSE**: `{r.get('cfm_video_mse')}` | **Mean CFM MSE**: `{r.get('cfm_mse')}`",
                "",
                "| Mode | Accuracy | Hits / Total |",
                "| :--- | ---: | :---: |",
            ])
            for g, gs in r["groups"].items():
                mode_code = g.replace("mode_", "")
                lines.append(f"| `{mode_code}` | **{gs['acc']:.4f}** | {gs['hits']}/{gs['total']} |")
            if r.get("langs"):
                lines.extend([
                    "",
                    "| Language | Accuracy | Hits / Total |",
                    "| :--- | ---: | :---: |",
                ])
                for lg, lgs in r["langs"].items():
                    lines.append(f"| `{lg.upper()}` | **{lgs['acc']:.4f}** | {lgs['hits']}/{lgs['total']} |")

        for code, title, r in avail_probes:
            if r["failures"]:
                lines.append("")
                lines.append(f"### Sample Misses — Stage {code} ({title})")
                for f in r["failures"]:
                    tag = "seen" if f["seen"] else "UNSEEN"
                    lines.append(
                        f"- `[{tag}]` `{f['prompt']}` -> target=`{f['target']}`, pred=`{f['pred']}` (conf={f['conf']:.2f})"
                    )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="All-Capabilities Evaluator & Foundational Records Archiver (v13)")
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    parser.add_argument("--trainer", type=str, default="gutenberg_stemdna_curriculum_train-v41.py")
    parser.add_argument("--model", type=str, default="gutenberg_stemdna_curriculum-v41.pt")
    parser.add_argument("--samples-per-stage", type=int, default=384)
    parser.add_argument("--archive-dir", type=str, default="foundational_records")
    parser.add_argument("--show-failures", type=int, default=8)
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    trainer_path = work_dir / args.trainer
    model_path = work_dir / "models" / args.model
    datasets_dir = work_dir / "datasets"
    archive_dir = work_dir / args.archive_dir

    mod = load_trainer_module(trainer_path)
    model, payload = mod.load_product_bundle(model_path)
    chunks = mod.build_or_load_curriculum_chunks(datasets_dir, samples_per_stage=args.samples_per_stage)

    total_params = sum(p.numel() for p in model.parameters())
    size_mb = model_path.stat().st_size / (1024 * 1024) if model_path.exists() else 0.0

    print(f"[Loaded] {model_path.name} (Stage {payload.get('capability_stage', 0)} | {total_params:,} params | {size_mb:.2f} MB)")
    retention_eval = mod.evaluate_completed_units(model, chunks)
    print(f"[Retention Eval] Mean Text ID Accuracy = {retention_eval['mean_text_id_accuracy']:.4f}")
    for skey, m in retention_eval["units"].items():
        img_str = f" | img_acc={m['image_id_accuracy']:.4f}" if m["image_id_accuracy"] is not None else ""
        print(f"  - [{m['unit_code']:>3}] {skey:<22}: text_acc={m['text_id_accuracy']:.4f} | loss={m['text_id_loss']:.4f}{img_str}")

    mm_core_cases = build_exhaustive_multilingual(mod.MULTILINGUAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_CONCEPTS") else []
    mm_global_cases = build_exhaustive_multilingual(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    cm_cases = build_exhaustive_cross_modal(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    vae_cases = build_exhaustive_vae_bridge(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    rip_cases = build_exhaustive_real_image_prep(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    ric_cases = build_exhaustive_real_image_cfm(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    tic_cases = build_exhaustive_transparent_image_cfm(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    s3d_cases = build_exhaustive_solid_3d_cfm(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []
    cg_cases = build_exhaustive_combine_group_cfm(mod.MULTILINGUAL_GLOBAL_CONCEPTS) if hasattr(mod, "MULTILINGUAL_GLOBAL_CONCEPTS") else []

    probe_specs = [
        ("1", "Identity (8 glyphs + 8 grids)", "identity", build_exhaustive_identity(), True, False, False),
        ("2", "Sequence (16 step-1/2 patterns)", "sequence", build_exhaustive_sequence(), False, False, False),
        ("3", "Matching & Sorting (32 odd-one-out)", "matching_sorting", build_exhaustive_sorting(), False, False, False),
        ("3.5", "Compositional Gen (192 combos)", "comp_gen", build_exhaustive_comp_gen(), False, False, False),
        ("4.1", "Addition (36 exhaustive pairs)", "math_l1_addition", build_exhaustive_addition(), False, False, False),
        ("4.2", "Subtraction (64 exhaustive pairs)", "math_l2_subtraction", build_exhaustive_subtraction(), False, False, False),
        ("4.3", "Multiplication (30 exhaustive pairs)", "math_l3_multiplication", build_exhaustive_multiplication(), False, False, False),
        ("4.4", "Division (40 exhaustive pairs)", "math_l4_division", build_exhaustive_division(), False, False, False),
        ("4.5", "Fraction (24 exhaustive pairs)", "math_l5_fraction", build_exhaustive_fraction(), False, False, False),
        ("4.6", "Ratio (96 exhaustive pairs)", "math_l6_ratio", build_exhaustive_ratio(), False, False, False),
        ("4.7", "Decimal (288 exhaustive pairs)", "math_l7_decimal", build_exhaustive_decimal(), False, False, False),
        ("5", "Logic (232 conditional cases)", "logic", build_exhaustive_logic(), False, False, False),
        ("6", "Spatial (8 shapes + 8 grids)", "spatial", build_exhaustive_spatial(), True, False, False),
        ("7", "Multimodal Image (8 shapes + CFM)", "mm_image", build_exhaustive_mm_image(), True, False, False),
        ("8", "Multimodal Audio (8 tones + CFM)", "mm_audio", build_exhaustive_mm_audio(), False, True, False),
        ("9", "Multimodal Video (8 motions + CFM)", "mm_video", build_exhaustive_mm_video(), False, False, True),
        ("10", "Multilingual Core (6 langs, 96 cases)", "multilingual_core", mm_core_cases, True, False, False),
        ("11", "Multilingual Global (12 langs, 192 cases)", "multilingual_global", mm_global_cases, True, False, False),
        ("12", "Cross-Modal CFM (12 langs x 5 modes, 480 cases)", "cross_modal_cfm", cm_cases, False, False, False),
        ("13", "Drama Director + PosEmbed CFM (12 langs x 5 modes, 480 cases)", "drama_director", cm_cases, True, False, False),
        ("14", "2D Causal VAE + Latent CFM (12 langs, 96 cases)", "vae_latent_bridge", vae_cases, True, False, False),
        ("15", "64x64 Causal VAE + I2I Latent CFM (12 langs x 2 modes, 192 cases)", "real_image_prep", rip_cases, True, False, False),
        ("16", "16x16 HR-VAE + Real-Image Caption-to-Latent64 CFM (12 langs x 2 modes, 192 cases)", "real_image_cfm", ric_cases, True, False, False),
        ("17", "Alpha-Composited Transparent-PNG HR-VAE + Latent64 CFM (12 langs x 2 modes, 192 cases)", "transparent_image_cfm", tic_cases, True, False, False),
        ("18", "Shaded 3D Solid-Shape HR-VAE + Latent64 CFM (12 langs x 2 modes, 192 cases)", "solid_3d_cfm", s3d_cases, True, False, False),
        ("19", "Combined Multi-Style 2D/3D HR-VAE + Latent64 CFM (12 langs x 2 modes, 192 cases)", "combine_group_cfm", cg_cases, True, False, False),
    ]

    probe_results: List[Tuple[str, str, Dict[str, Any]]] = []
    print("\n=== Exhaustive Capability Probes ===")
    for ucode, title, ukey, cases, check_img, check_aud, check_vid in probe_specs:
        sigs = load_train_signatures(datasets_dir, ucode, ukey)
        res = evaluate_probe_cases(
            mod, model, ukey, cases, sigs,
            check_image=check_img, check_audio=check_aud, check_video=check_vid,
            show_failures=args.show_failures,
        )
        probe_results.append((ucode, title, res))
        if res.get("available"):
            ov = res["overall"]
            un = res["unseen"]
            un_msg = f" | unseen={un['acc']:.4f} ({un['hits']}/{un['total']})" if un["total"] > 0 else ""
            mm_parts = []
            if res["image_acc"] is not None:
                mm_parts.append(f"img={res['image_acc']:.4f}")
            if res.get("image_noisy_acc") is not None:
                mm_parts.append(f"img_noisy={res['image_noisy_acc']:.4f}")
            if res.get("audio_acc") is not None:
                mm_parts.append(f"aud={res['audio_acc']:.4f}")
            if res.get("audio_noisy_acc") is not None:
                mm_parts.append(f"aud_noisy={res['audio_noisy_acc']:.4f}")
            if res.get("video_acc") is not None:
                mm_parts.append(f"vid={res['video_acc']:.4f}")
            if res.get("video_noisy_acc") is not None:
                mm_parts.append(f"vid_noisy={res['video_noisy_acc']:.4f}")
            if res.get("cfm_mse") is not None:
                mm_parts.append(f"cfm_mse={res['cfm_mse']:.4f}")
            mm_msg = (" | " + " ".join(mm_parts)) if mm_parts else ""
            print(f"  - [{ucode:>3}] {title:<38}: {ov['acc']:.4f} ({ov['hits']}/{ov['total']}){un_msg}{mm_msg}")
            if ukey in {"multilingual_core", "multilingual_global", "vae_latent_bridge"}:
                lang_summary = " ".join(
                    f"{g.replace('lang_', '')}={gs['acc']:.2f}" for g, gs in res["groups"].items()
                )
                print(f"        per-lang: {lang_summary}")
            if ukey == "vae_latent_bridge":
                print(f"        vae_recon_mse={res.get('vae_recon_mse')} | latent_cfm_mse={res.get('cfm_mse')}")
            if ukey in {"real_image_prep", "real_image_cfm", "transparent_image_cfm", "solid_3d_cfm", "combine_group_cfm"}:
                mode_summary = " ".join(
                    f"{g.replace('mode_', '')}={gs['acc']:.2f}" for g, gs in res["groups"].items()
                )
                print(f"        per-mode: {mode_summary}")
                if res.get("langs"):
                    lang_summary = " ".join(f"{lg}={lgs['acc']:.2f}" for lg, lgs in res["langs"].items())
                    print(f"        per-lang: {lang_summary}")
                print(f"        vae64_recon_mse={res.get('vae_recon_mse')} | cfm64_t2i_mse={res.get('cfm_image_mse')} | cfm64_i2i_mse={res.get('cfm_video_mse')}")
            if ukey in {"cross_modal_cfm", "drama_director"}:
                mode_summary = " ".join(
                    f"{g.replace('mode_', '')}={gs['acc']:.2f}" for g, gs in res["groups"].items()
                )
                print(f"        per-mode: {mode_summary}")
                if res.get("langs"):
                    lang_summary = " ".join(f"{lg}={lgs['acc']:.2f}" for lg, lgs in res["langs"].items())
                    print(f"        per-lang: {lang_summary}")
                print(f"        cfm_mse : img={res.get('cfm_image_mse')} aud={res.get('cfm_audio_mse')} vid={res.get('cfm_video_mse')}")

    rec_num = next_record_number(archive_dir)
    ts_utc = _dt.datetime.now(_dt.timezone.utc).isoformat()
    md_path = archive_dir / f"foundational_record_{rec_num:02d}.md"
    json_path = archive_dir / f"foundational_record_{rec_num:02d}.json"

    md_text = format_markdown_record(
        rec_num, ts_utc, model_path, payload, total_params, size_mb, retention_eval, probe_results
    )
    md_path.write_text(md_text, encoding="utf-8")

    json_payload = {
        "record_id": f"Foundational Records {rec_num:02d}",
        "archive_policy": "IMMUTABLE_DO_NOT_DELETE",
        "timestamp_utc": ts_utc,
        "model_file": model_path.name,
        "model_size_mb": round(size_mb, 2),
        "total_params": total_params,
        "capability_stage": payload.get("capability_stage", 0),
        "retention_eval": retention_eval,
        "exhaustive_probes": {ukey: res for _, _, res in probe_results if res.get("available") for ukey in [res["unit_key"]]},
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    print(f"\n[Archived] Foundational Records {rec_num:02d} saved (protected from cleanup):")
    print(f"  - {md_path}")
    print(f"  - {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
