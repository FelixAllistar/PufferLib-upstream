#!/usr/bin/env python3
"""Finlay-style blindness probe evaluator for NetHack `.nhprobe` dumps.

Loads a columnar `.nhprobe` file (magic "NPRB", v1), splits strictly by episode
ID (deterministic sorted 75% train / 25% test by default), and trains both an
L2 linear probe and a 1-hidden-layer MLP probe (256 ReLU, AdamW, cosine LR) on
four representations side-by-side:
    raw_obs | enc_concat | enc_out | rnn_h

For the V7-Lean compact 2496-byte `raw_obs` layout (ocean/nethack/netlib.h),
`--raw-mode unpacked` (default) reverses little-endian C struct packing,
expands bitmask flag fields (condition, intrinsics, inv_state flags, token
flags, crop peaceful bits), and adds generic 9-region (center + 8 compass
octants) cmap (0..95) and glyph-band counts from the 9x9 crop at byte offset
1464 — zero external engine tables and zero label-specific features.

Usage:
    python3 tools/nethack/probe_blindness.py run.nhprobe --out-json probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

torch = None
nn = None
F = None
HAS_TORCH = False


def _ensure_torch() -> bool:
    global torch, nn, F, HAS_TORCH
    if torch is not None:
        return True
    try:
        import torch as _torch
        import torch.nn as _nn
        import torch.nn.functional as _F

        torch, nn, F = _torch, _nn, _F
        HAS_TORCH = True
        return True
    except Exception:
        HAS_TORCH = False
        return False


MAGIC = 0x4252504E  # "NPRB" little-endian
HEADER_FMT = "<16I"
HEADER_BYTES = 64
VERSION = 1
REPS = ("raw_obs", "enc_concat", "enc_out", "rnn_h")

# V7-Lean compact raw_obs layout verified from ocean/nethack/netlib.h (2496 B).
V7_RAW_DIM = 2496
OFF_BLSTATS = 0       # 27 x i32
N_BLSTATS = 27
BL_CONDITION = 25
OFF_EXTRA = 108       # 78 x i32
N_EXTRA = 78
EXTRA_INTRINS = 77
OFF_INV = 420         # 55 x u16
N_INV = 55
OFF_INVST = 530       # 55 x 8 x i8
N_INVST_FIELDS = 8
OFF_INVTRUE = 970     # 55 x u16
OFF_MSG = 1080        # 128 x u8
N_MSG = 128
OFF_TOKM = 1208       # 16 x 8B (species u16, dx i8, dy i8, flags u8, diff u8, speed u8, pad)
OFF_TOKI = 1336       # 16 x 8B (itemrow u16, dx i8, dy i8, oclass u8, flags u8, pad, pad)
N_TOK = 16
TOK_BYTES = 8
OFF_CROP = 1464       # 9 x 9 x u16 row-major (dy=-4..4, dx=-4..4), center=40
CROP_SIDE = 9
CROP_GRID = 81
GLYPH_CMAP_OFF = 2359
CMAP_N = 96
OFF_CROP_PEACE = 1626 # 11 B bitplane for 81 crop tiles
N_CROP_PEACE_BYTES = 11
OFF_TERR_LM = 1637    # 12 x u16
N_TERR_LM = 12
OFF_TERR_SEC8 = 1661  # 432 x u8
N_TERR_SEC8 = 432
OFF_TERR_SEC16 = 2093 # 144 x u16
N_TERR_SEC16 = 144
OFF_RND_BINS = 2381   # 96 x u8
N_RND_BINS = 96
OFF_RND_IDIST = 2477  # 5 x u16
N_RND_IDIST = 5
OFF_EQIDX = 2487      # 7 x u8
N_EQIDX = 7


@dataclass(frozen=True)
class LabelSpec:
    idx: int
    name: str
    group: str
    kind: str         # "binary" | "multiclass" | "regression"
    filt: str         # "all" | ">0" | ">=0"
    is_control: bool = False
    is_hidden_ctrl: bool = False


LABEL_SPECS: tuple[LabelSpec, ...] = (
    LabelSpec(0,  "trap_seen_in_crop",            "trap",    "binary",     "all"),
    LabelSpec(1,  "trap_unseen_in_crop",          "trap",    "binary",     "all", is_hidden_ctrl=True),
    LabelSpec(2,  "trap_seen_occluded_in_crop",   "trap",    "binary",     "all"),
    LabelSpec(3,  "trap_underfoot_seen",          "trap",    "binary",     "all"),
    LabelSpec(4,  "trap_underfoot_ttyp",          "trap",    "multiclass", ">0"),
    LabelSpec(5,  "nearest_seen_trap_ttyp_crop",  "trap",    "multiclass", ">0"),
    LabelSpec(6,  "nearest_seen_trap_coarse_crop","trap",    "multiclass", ">0"),
    LabelSpec(7,  "nearest_seen_trap_dir_crop",   "trap",    "multiclass", ">=0"),
    LabelSpec(8,  "nearest_seen_trap_dir_far",    "trap",    "multiclass", ">=0"),
    LabelSpec(9,  "utrap_active",                 "trap",    "binary",     "all"),
    LabelSpec(10, "utrap_type",                   "trap",    "multiclass", ">0"),
    LabelSpec(11, "adj_mon_attitude",             "mon",     "multiclass", ">0"),
    LabelSpec(12, "nearest_mon_stoning",          "mon",     "binary",     "all"),
    LabelSpec(13, "nearest_mon_breath",           "mon",     "binary",     "all"),
    LabelSpec(14, "nearest_mon_gaze",             "mon",     "binary",     "all"),
    LabelSpec(15, "nearest_mon_magic",            "mon",     "binary",     "all"),
    LabelSpec(16, "nearest_mon_brain_or_drain",   "mon",     "binary",     "all"),
    LabelSpec(17, "nearest_mon_paralyze_or_sleep","mon",     "binary",     "all"),
    LabelSpec(18, "nearest_mon_sleeping_or_fleeing", "mon",  "binary",     "all"),
    LabelSpec(19, "vis_mon_gt_16",                "mon",     "binary",     "all"),
    LabelSpec(20, "altar_align_crop",             "terr",    "multiclass", ">=0"),
    LabelSpec(21, "water_or_lava_far",            "terr",    "binary",     "all"),
    LabelSpec(22, "drawbridge_or_ice_crop",       "terr",    "binary",     "all"),
    LabelSpec(23, "elbereth_underfoot",           "engr",    "binary",     "all"),
    LabelSpec(24, "elbereth_adj",                 "engr",    "binary",     "all"),
    LabelSpec(25, "elbereth_perm",                "engr",    "binary",     ">=0"),
    LabelSpec(26, "any_cursed_worn",              "inv",     "binary",     "all"),
    LabelSpec(27, "best_unworn_arm_better",       "inv",     "binary",     "all"),
    LabelSpec(28, "max_known_wand_charges_gt7",   "inv",     "binary",     ">=0"),
    LabelSpec(29, "corpse_underfoot_rotten",      "inv",     "binary",     ">=0"),
    LabelSpec(30, "any_inv_called",               "inv",     "binary",     "all"),
    LabelSpec(31, "worn_armor_count",             "inv",     "regression", "all"),
    LabelSpec(32, "has_disint_res",               "intr",    "binary",     "all"),
    LabelSpec(33, "has_reflect_or_mr",            "intr",    "binary",     "all"),
    LabelSpec(34, "has_stone_or_free_act",        "intr",    "binary",     "all"),
    LabelSpec(35, "has_poison_or_fire_res",       "control", "binary",     "all", is_control=True),
    LabelSpec(36, "engulfed",                     "state",   "binary",     "all"),
    LabelSpec(37, "prayer_ready",                 "state",   "binary",     "all"),
    LabelSpec(38, "has_unpaid_inv",               "inv",     "binary",     "all"),
    LabelSpec(39, "in_shop",                      "control", "binary",     "all", is_control=True),
)


# ---------------------------------------------------------------------------
# Binary `.nhprobe` loader
# ---------------------------------------------------------------------------

def load_nhprobe(path: str) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """Open a `.nhprobe` file via memmap and validate header + byte size."""
    fsize = os.path.getsize(path)
    if fsize < HEADER_BYTES:
        raise ValueError(f"{path}: too small ({fsize} B < {HEADER_BYTES} B header)")

    with open(path, "rb") as f:
        hdr_raw = struct.unpack(HEADER_FMT, f.read(HEADER_BYTES))

    magic, version, n, raw_dim, concat_dim, enc_dim, rnn_dim, num_labels = hdr_raw[:8]
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic 0x{magic:08X} (expected 0x{MAGIC:08X} 'NPRB')")
    if version != VERSION:
        raise ValueError(f"{path}: unsupported version {version} (expected {VERSION})")
    if n == 0:
        raise ValueError(f"{path}: num_samples == 0")

    expected = HEADER_BYTES + n * (
        4 + 4 + raw_dim + 2 * concat_dim + 2 * enc_dim + 2 * rnn_dim + 4 * num_labels
    )
    if fsize != expected:
        raise ValueError(
            f"{path}: file size mismatch (got {fsize} B, expected {expected} B "
            f"for N={n}, raw={raw_dim}, cat={concat_dim}, enc={enc_dim}, "
            f"rnn={rnn_dim}, labels={num_labels})"
        )

    header = {
        "magic": magic,
        "version": int(version),
        "num_samples": int(n),
        "raw_dim": int(raw_dim),
        "concat_dim": int(concat_dim),
        "enc_dim": int(enc_dim),
        "rnn_dim": int(rnn_dim),
        "num_labels": int(num_labels),
    }

    off = HEADER_BYTES
    def _map(dtype: str, shape: tuple[int, ...], nbytes: int) -> np.ndarray:
        nonlocal off
        arr = np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape)
        off += nbytes
        return arr

    arrays = {
        "ep_ids":     _map("<i4", (n,), n * 4),
        "turns":      _map("<i4", (n,), n * 4),
        "raw_obs":    _map("u1",  (n, raw_dim), n * raw_dim),
        "enc_concat": _map("<f2", (n, concat_dim), n * concat_dim * 2),
        "enc_out":    _map("<f2", (n, enc_dim), n * enc_dim * 2),
        "rnn_h":      _map("<f2", (n, rnn_dim), n * rnn_dim * 2),
        "labels":     _map("<i4", (n, num_labels), n * num_labels * 4),
    }
    return header, arrays


# ---------------------------------------------------------------------------
# Feature unpacking for raw_obs
# ---------------------------------------------------------------------------

def _unpack_bits_u32(vals: np.ndarray, nbits: int) -> np.ndarray:
    u = vals.astype(np.uint32, copy=False)
    shifts = np.arange(nbits, dtype=np.uint32)
    return ((u[..., None] >> shifts) & 1).astype(np.float32)


def _crop_region_ids() -> np.ndarray:
    """Map 81 row-major 9x9 crop indices to 9 regions: 0=center, 1..8=compass."""
    regs = np.zeros(CROP_GRID, dtype=np.int32)
    for p in range(CROP_GRID):
        dy = (p // CROP_SIDE) - (CROP_SIDE // 2)
        dx = (p % CROP_SIDE) - (CROP_SIDE // 2)
        if dy == 0 and dx == 0:
            regs[p] = 0
        else:
            # 8 equal 45-degree wedges centered on N, NE, E, SE, S, SW, W, NW
            ang = math.atan2(dx, -dy)
            sector = int(math.floor((ang + math.pi / 8.0) / (math.pi / 4.0))) % 8
            regs[p] = 1 + sector
    return regs


def _extract_crop_features(crop_u16: np.ndarray) -> np.ndarray:
    """Generic crop glyph features: raw u16 + 9-region cmap(96) & 6-band counts."""
    n = crop_u16.shape[0]
    regs = _crop_region_ids()
    cmap_feats = np.zeros((n, 9, CMAP_N), dtype=np.float32)
    band_feats = np.zeros((n, 9, 6), dtype=np.float32)
    rows = np.arange(n, dtype=np.int64)

    for p in range(CROP_GRID):
        g = crop_u16[:, p]
        r = int(regs[p])

        cm = (g >= GLYPH_CMAP_OFF) & (g < GLYPH_CMAP_OFF + CMAP_N)
        if np.any(cm):
            idx = rows[cm]
            cmap_feats[idx, r, (g[cm] - GLYPH_CMAP_OFF).astype(np.int64)] += 1.0

        band_feats[:, r, 0] += ((g >= 0) & (g < 381))          # visible monster
        band_feats[:, r, 1] += ((g >= 381) & (g < 762))        # pet
        band_feats[:, r, 2] += (g == 762)                      # invisible marker
        band_feats[:, r, 3] += ((g >= 763) & (g < 1144))       # detected monster
        band_feats[:, r, 4] += ((g >= 1144) & (g < 1525))      # corpse
        band_feats[:, r, 5] += ((g >= 1906) & (g < 2359))      # object

    return np.concatenate([
        crop_u16.astype(np.float32),
        cmap_feats.reshape(n, 9 * CMAP_N),
        band_feats.reshape(n, 9 * 6),
    ], axis=1)


def decode_raw_obs(raw_u8: np.ndarray, raw_mode: str, crop_offset: int) -> np.ndarray:
    """Convert raw_obs bytes into float32 features without external engine tables."""
    raw = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    n, d = raw.shape

    if raw_mode == "bytes":
        return raw.astype(np.float32)

    if d != V7_RAW_DIM:
        # Generic fallback: decode explicit crop_offset if given, else plain bytes.
        if crop_offset >= 0 and crop_offset + CROP_GRID * 2 <= d:
            crop = raw[:, crop_offset:crop_offset + CROP_GRID * 2].copy().view("<u2").reshape(n, CROP_GRID)
            before = raw[:, :crop_offset].astype(np.float32)
            after = raw[:, crop_offset + CROP_GRID * 2:].astype(np.float32)
            return np.concatenate([before, _extract_crop_features(crop), after], axis=1)
        return raw.astype(np.float32)

    # Full V7-Lean compact struct unpack (netlib.h).
    bl = raw[:, OFF_BLSTATS:OFF_BLSTATS + N_BLSTATS * 4].copy().view("<i4").reshape(n, N_BLSTATS)
    cond_bits = _unpack_bits_u32(bl[:, BL_CONDITION], 16)

    ex = raw[:, OFF_EXTRA:OFF_EXTRA + N_EXTRA * 4].copy().view("<i4").reshape(n, N_EXTRA)
    intr_bits = _unpack_bits_u32(ex[:, EXTRA_INTRINS], 32)

    inv = raw[:, OFF_INV:OFF_INV + N_INV * 2].copy().view("<u2").reshape(n, N_INV).astype(np.float32)
    invst_i8 = raw[:, OFF_INVST:OFF_INVST + N_INV * N_INVST_FIELDS].copy().view("i1").reshape(n, N_INV, N_INVST_FIELDS)
    invst_flags_bits = _unpack_bits_u32(invst_i8[:, :, 5].astype(np.uint8), 8).reshape(n, N_INV * 8)
    invtrue = raw[:, OFF_INVTRUE:OFF_INVTRUE + N_INV * 2].copy().view("<u2").reshape(n, N_INV).astype(np.float32)
    msg = raw[:, OFF_MSG:OFF_MSG + N_MSG].astype(np.float32)

    tokm_b = raw[:, OFF_TOKM:OFF_TOKM + N_TOK * TOK_BYTES].reshape(n, N_TOK, TOK_BYTES)
    tokm_sp = tokm_b[:, :, 0:2].copy().view("<u2").reshape(n, N_TOK).astype(np.float32)
    tokm_dxdy = tokm_b[:, :, 2:4].copy().view("i1").reshape(n, N_TOK * 2).astype(np.float32)
    tokm_flg_bits = _unpack_bits_u32(tokm_b[:, :, 4], 8).reshape(n, N_TOK * 8)
    tokm_rest = tokm_b[:, :, 4:7].astype(np.float32).reshape(n, N_TOK * 3)

    toki_b = raw[:, OFF_TOKI:OFF_TOKI + N_TOK * TOK_BYTES].reshape(n, N_TOK, TOK_BYTES)
    toki_row = toki_b[:, :, 0:2].copy().view("<u2").reshape(n, N_TOK).astype(np.float32)
    toki_dxdy = toki_b[:, :, 2:4].copy().view("i1").reshape(n, N_TOK * 2).astype(np.float32)
    toki_oc = toki_b[:, :, 4:6].astype(np.float32).reshape(n, N_TOK * 2)
    toki_flg_bits = _unpack_bits_u32(toki_b[:, :, 5], 8).reshape(n, N_TOK * 8)

    c_off = crop_offset if crop_offset >= 0 else OFF_CROP
    crop_u16 = raw[:, c_off:c_off + CROP_GRID * 2].copy().view("<u2").reshape(n, CROP_GRID)
    crop_feats = _extract_crop_features(crop_u16)

    peace_bytes = raw[:, OFF_CROP_PEACE:OFF_CROP_PEACE + N_CROP_PEACE_BYTES]
    crop_peace = np.unpackbits(peace_bytes, axis=1, bitorder="little")[:, :CROP_GRID].astype(np.float32)

    terr_lm = raw[:, OFF_TERR_LM:OFF_TERR_LM + N_TERR_LM * 2].copy().view("<u2").reshape(n, N_TERR_LM).astype(np.float32)
    terr_sec8 = raw[:, OFF_TERR_SEC8:OFF_TERR_SEC8 + N_TERR_SEC8].astype(np.float32)
    terr_sec16 = raw[:, OFF_TERR_SEC16:OFF_TERR_SEC16 + N_TERR_SEC16 * 2].copy().view("<u2").reshape(n, N_TERR_SEC16).astype(np.float32)
    rnd_bins = raw[:, OFF_RND_BINS:OFF_RND_BINS + N_RND_BINS].astype(np.float32)
    rnd_idist = raw[:, OFF_RND_IDIST:OFF_RND_IDIST + N_RND_IDIST * 2].copy().view("<u2").reshape(n, N_RND_IDIST).astype(np.float32)
    eqidx = raw[:, OFF_EQIDX:OFF_EQIDX + N_EQIDX].astype(np.float32)

    return np.concatenate([
        bl.astype(np.float32),
        cond_bits,
        ex.astype(np.float32),
        intr_bits,
        inv,
        invst_i8.astype(np.float32).reshape(n, N_INV * N_INVST_FIELDS),
        invst_flags_bits,
        invtrue,
        msg,
        tokm_sp, tokm_dxdy, tokm_flg_bits, tokm_rest,
        toki_row, toki_dxdy, toki_oc, toki_flg_bits,
        crop_feats,
        crop_peace,
        terr_lm, terr_sec8, terr_sec16, rnd_bins, rnd_idist, eqidx,
    ], axis=1)


# ---------------------------------------------------------------------------
# Metrics (numpy/scipy, zero sklearn hard dependency)
# ---------------------------------------------------------------------------

def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    n = sa.shape[0]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j + 1)
        i = j
    return ranks


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(y.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    s = np.nan_to_num(scores.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    ranks = _rankdata_avg(s)
    rank_sum_pos = float(ranks[y == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def binary_ap(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return None
    s = np.nan_to_num(scores.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, ys.shape[0] + 1, dtype=np.float64)
    return float(prec[ys == 1].sum() / n_pos)


def balanced_acc(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray | None = None) -> float | None:
    cls = np.unique(y_true) if classes is None else classes
    recs = []
    for c in cls:
        m = (y_true == c)
        if np.any(m):
            recs.append(float(np.mean(y_pred[m] == c)))
    return float(np.mean(recs)) if recs else None


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    cls = np.unique(y_true)
    if cls.size == 0:
        return None
    f1s = []
    for c in cls:
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


def regression_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    yt = y_true.astype(np.float64)
    yp = np.nan_to_num(y_pred.astype(np.float64), nan=float(yt.mean()))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot < 1e-12:
        return None
    return 1.0 - ss_res / ss_tot


def _eval_preds(
    kind: str, y_test: np.ndarray, out: np.ndarray, num_classes: int
) -> tuple[float | None, dict[str, float | None]]:
    if kind == "binary":
        scores = out.reshape(-1)
        preds = (scores >= 0.0).astype(np.int64)
        auc = binary_auroc(y_test, scores)
        return auc, {
            "ap": binary_ap(y_test, scores),
            "bal_acc": balanced_acc(y_test, preds, np.array([0, 1])),
        }
    if kind == "multiclass":
        preds = np.argmax(out, axis=1).astype(np.int64)
        mf1 = macro_f1(y_test, preds)
        return mf1, {
            "top1_acc": float(np.mean(preds == y_test)),
            "bal_acc": balanced_acc(y_test, preds),
        }
    preds = out.reshape(-1)
    r2 = regression_r2(y_test, preds)
    mae = float(np.mean(np.abs(y_test.astype(np.float64) - preds.astype(np.float64))))
    return r2, {"mae": mae}


# ---------------------------------------------------------------------------
# Class weights helper
# ---------------------------------------------------------------------------

def _binary_pos_weight(y_tr: np.ndarray) -> float:
    n_pos = float(np.sum(y_tr == 1))
    n_neg = float(y_tr.shape[0] - n_pos)
    if n_pos <= 0.0:
        return 1.0
    return float(np.clip(n_neg / n_pos, 1.0, 20.0))


def _multiclass_weights(y_tr: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (num_classes * counts)
    w = np.clip(w, 0.25, 20.0)
    return w / float(np.mean(w))


# ---------------------------------------------------------------------------
# PyTorch probe trainer
# ---------------------------------------------------------------------------

def _select_device(requested: str, min_vram_mb: int) -> str:
    if not _ensure_torch():
        return "numpy"
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        return "cuda"
    if torch.cuda.is_available():
        try:
            free_b, _total_b = torch.cuda.mem_get_info()
            if free_b >= min_vram_mb * 1024 * 1024:
                return "cuda"
        except Exception:
            pass
    return "cpu"


def _fit_predict_ridge(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, wd: float
) -> np.ndarray:
    """Exact closed-form L2 ridge regression (primal or Woodbury dual)."""
    n_tr, d = x_tr.shape
    y_mean = float(y_tr.mean())
    yc = y_tr.astype(np.float64) - y_mean
    lam = max(wd * n_tr, 1e-2)
    xt64 = x_tr.astype(np.float64, copy=False)
    xe64 = x_te.astype(np.float64, copy=False)
    if d <= n_tr:
        a = xt64.T @ xt64
        a[np.diag_indices(d)] += lam
        w = np.linalg.solve(a, xt64.T @ yc)
        return (xe64 @ w + y_mean).astype(np.float32)
    k = xt64 @ xt64.T
    k[np.diag_indices(n_tr)] += lam
    alpha = np.linalg.solve(k, yc)
    return ((xe64 @ xt64.T) @ alpha + y_mean).astype(np.float32)


def _fit_predict_torch(
    x_tr: Any,
    y_tr_np: np.ndarray,
    x_te: Any,
    kind: str,
    num_classes: int,
    arch: str,
    hidden: int,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    dropout: float,
    seed: int,
) -> np.ndarray:
    device = x_tr.device
    torch.manual_seed(seed)
    n_tr, in_dim = x_tr.shape

    if arch == "lin" and kind == "regression":
        return _fit_predict_ridge(
            x_tr.float().cpu().numpy(), y_tr_np, x_te.float().cpu().numpy(), wd
        )

    if kind == "binary":
        out_dim = 1
        y_tr = torch.from_numpy(y_tr_np.astype(np.float32)).to(device).unsqueeze(1)
        pw = torch.tensor([_binary_pos_weight(y_tr_np)], dtype=torch.float32, device=device)
    elif kind == "multiclass":
        out_dim = num_classes
        y_tr = torch.from_numpy(y_tr_np.astype(np.int64)).to(device)
        cw = torch.from_numpy(_multiclass_weights(y_tr_np, num_classes)).to(device)
    else:
        out_dim = 1
        y_mean = float(y_tr_np.mean())
        y_std = max(float(y_tr_np.std()), 1e-6)
        y_tr = torch.from_numpy(((y_tr_np.astype(np.float32) - y_mean) / y_std)).to(device).unsqueeze(1)

    if arch == "lin":
        model: Any = nn.Linear(in_dim, out_dim).to(device)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        l2_lam = max(wd, 1e-4)
        if n_tr <= 16384:
            # Exact convex L2 logistic/softmax optimum independent of batch size.
            opt_lb = torch.optim.LBFGS(
                model.parameters(), lr=1.0, max_iter=60, line_search_fn="strong_wolfe"
            )
            def closure() -> Any:
                opt_lb.zero_grad(set_to_none=True)
                logits = model(x_tr)
                if kind == "binary":
                    loss = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pw)
                else:
                    loss = F.cross_entropy(logits, y_tr, weight=cw)
                loss = loss + 0.5 * l2_lam * torch.sum(model.weight * model.weight)
                loss.backward()
                return loss
            opt_lb.step(closure)
            model.eval()
            with torch.no_grad():
                pred = model(x_te).float().cpu().numpy()
            if np.all(np.isfinite(pred)):
                return pred
            # Fallback to AdamW if LBFGS hits numerical edge case.
            nn.init.zeros_(model.weight)
            nn.init.zeros_(model.bias)
        eff_epochs = epochs
        eff_wd = wd
        bs = min(batch_size, n_tr)
    else:
        eff_drop = max(dropout, 0.2) if n_tr < 256 else dropout
        eff_wd = max(wd, 5e-2) if n_tr < 256 else wd
        bs = n_tr if n_tr <= 64 else min(batch_size, max(64, n_tr // 4))
        steps_per_ep = max(1, (n_tr + bs - 1) // bs)
        eff_epochs = max(epochs, min(80, 120 // steps_per_ep))
        model = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(eff_drop),
            nn.Linear(hidden, out_dim),
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=eff_wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(eff_epochs, 1))

    model.train()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17)
    for _ in range(eff_epochs):
        if bs >= n_tr:
            batches: tuple[Any, ...] = (None,)
        else:
            perm = torch.randperm(n_tr, generator=gen, device=device)
            batches = tuple(perm[i:i + bs] for i in range(0, n_tr, bs))
        for idx in batches:
            xb = x_tr if idx is None else x_tr[idx]
            yb = y_tr if idx is None else y_tr[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            if kind == "binary":
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw)
            elif kind == "multiclass":
                loss = F.cross_entropy(logits, yb, weight=cw)
            else:
                loss = F.mse_loss(logits, yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        outs = []
        eval_bs = 4096
        for i in range(0, x_te.shape[0], eval_bs):
            outs.append(model(x_te[i:i + eval_bs]).float().cpu().numpy())
    pred = np.concatenate(outs, axis=0)
    if kind == "regression":
        pred = pred * y_std + y_mean
    return pred


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy fallback trainer (when PyTorch is unavailable)
# ---------------------------------------------------------------------------

def _fit_predict_numpy_lin(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    kind: str,
    num_classes: int,
    wd: float,
) -> np.ndarray:
    n_tr, d = x_tr.shape
    if kind == "regression":
        return _fit_predict_ridge(x_tr, y_tr, x_te, wd)

    try:
        from scipy.optimize import minimize as scipy_minimize
    except Exception:
        return _fit_predict_numpy_adam(
            x_tr, y_tr, x_te, kind, num_classes, "lin", 0, 60, 256, 1e-2, wd, 0.0, 0
        )

    lam = max(wd, 1e-3)
    if kind == "binary":
        yb = y_tr.astype(np.float64)
        pw = _binary_pos_weight(y_tr)
        sw = np.where(yb > 0.5, pw, 1.0)
        sw_sum = float(sw.sum())

        def loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = theta[:-1], theta[-1]
            z = np.clip(x_tr @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.sum(sw * (np.logaddexp(0.0, z) - yb * z)) / sw_sum + 0.5 * lam * np.dot(w, w))
            diff = sw * (p - yb) / sw_sum
            gw = x_tr.T @ diff + lam * w
            gb = float(diff.sum())
            return loss, np.append(gw, gb)

        res = scipy_minimize(
            loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B",
            options={"maxiter": 150},
        )
        w, b = res.x[:-1], res.x[-1]
        return (x_te @ w + b).astype(np.float32)

    # Multiclass softmax L-BFGS-B
    cw = _multiclass_weights(y_tr, num_classes).astype(np.float64)
    sw = cw[y_tr]
    sw_sum = float(sw.sum())
    y_oh = np.eye(num_classes, dtype=np.float64)[y_tr]

    def mc_loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        t = theta.reshape(d + 1, num_classes)
        w, b = t[:-1], t[-1]
        z = x_tr @ w + b
        z -= z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / ez.sum(axis=1, keepdims=True)
        loss = float(-np.sum(sw[:, None] * y_oh * np.log(np.maximum(p, 1e-12))) / sw_sum + 0.5 * lam * np.sum(w * w))
        diff = sw[:, None] * (p - y_oh) / sw_sum
        gw = x_tr.T @ diff + lam * w
        gb = diff.sum(axis=0)
        return loss, np.vstack([gw, gb[None, :]]).ravel()

    res = scipy_minimize(
        mc_loss_grad, np.zeros((d + 1) * num_classes, dtype=np.float64),
        jac=True, method="L-BFGS-B", options={"maxiter": 120},
    )
    t = res.x.reshape(d + 1, num_classes)
    return (x_te @ t[:-1] + t[-1]).astype(np.float32)


def _fit_predict_numpy_adam(
    x_tr: np.ndarray,
    y_tr_np: np.ndarray,
    x_te: np.ndarray,
    kind: str,
    num_classes: int,
    arch: str,
    hidden: int,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    dropout: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_tr, d = x_tr.shape
    out_dim = num_classes if kind == "multiclass" else 1
    xf = x_tr.astype(np.float32, copy=False)
    xtf = x_te.astype(np.float32, copy=False)

    if kind == "regression":
        y_mean = float(y_tr_np.mean())
        y_std = max(float(y_tr_np.std()), 1e-6)
        yt = ((y_tr_np.astype(np.float32) - y_mean) / y_std)[:, None]
    elif kind == "binary":
        yt = y_tr_np.astype(np.float32)[:, None]
        pw = np.float32(_binary_pos_weight(y_tr_np))
    else:
        cw = _multiclass_weights(y_tr_np, num_classes).astype(np.float32)

    if arch == "lin":
        params = [np.zeros((d, out_dim), np.float32), np.zeros((out_dim,), np.float32)]
    else:
        s1 = np.float32(math.sqrt(2.0 / d))
        s2 = np.float32(math.sqrt(2.0 / hidden))
        params = [
            rng.standard_normal((d, hidden)).astype(np.float32) * s1,
            np.zeros((hidden,), np.float32),
            rng.standard_normal((hidden, out_dim)).astype(np.float32) * s2,
            np.zeros((out_dim,), np.float32),
        ]

    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    bs = n_tr if n_tr <= batch_size else batch_size
    eff_epochs = max(epochs, 50) if (arch == "mlp" and n_tr < 256) else epochs
    eff_drop = max(dropout, 0.2) if (arch == "mlp" and n_tr < 256) else dropout

    for ep in range(eff_epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(eff_epochs, 1)))
        perm = rng.permutation(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            xb = xf[idx]
            nb = xb.shape[0]
            if arch == "lin":
                logits = xb @ params[0] + params[1]
            else:
                z1 = xb @ params[0] + params[1]
                h = np.maximum(z1, 0.0)
                if eff_drop > 0.0:
                    mask = (rng.random(h.shape) >= eff_drop).astype(np.float32) / np.float32(1.0 - eff_drop)
                    h = h * mask
                logits = h @ params[2] + params[3]

            if kind == "binary":
                yb = yt[idx]
                p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
                sw = np.where(yb > 0.5, pw, np.float32(1.0))
                dlog = sw * (p - yb) / np.float32(nb)
            elif kind == "multiclass":
                yb = y_tr_np[idx]
                zc = logits - logits.max(axis=1, keepdims=True)
                ez = np.exp(zc)
                p = ez / ez.sum(axis=1, keepdims=True)
                p[np.arange(nb), yb] -= 1.0
                sw = cw[yb][:, None]
                dlog = (p * sw) / np.float32(nb)
            else:
                dlog = (2.0 / np.float32(nb)) * (logits - yt[idx])

            if arch == "lin":
                grads = [xb.T @ dlog, dlog.sum(axis=0)]
            else:
                gw2 = h.T @ dlog
                gb2 = dlog.sum(axis=0)
                dh = dlog @ params[2].T
                if eff_drop > 0.0:
                    dh = dh * mask
                dz1 = dh * (z1 > 0.0)
                grads = [xb.T @ dz1, dz1.sum(axis=0), gw2, gb2]

            step += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1 ** step
            bc2 = 1.0 - b2 ** step
            for k in range(len(params)):
                if k % 2 == 0:
                    params[k] *= np.float32(1.0 - cur_lr * wd)
                m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] * grads[k])
                params[k] -= cur_lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

    if arch == "lin":
        pred = xtf @ params[0] + params[1]
    else:
        pred = np.maximum(xtf @ params[0] + params[1], 0.0) @ params[2] + params[3]
    if kind == "regression":
        pred = pred * y_std + y_mean
    return pred.astype(np.float32)


# ---------------------------------------------------------------------------
# Verdict tagging
# ---------------------------------------------------------------------------

def _skill(score: float | None, kind: str, k_eval: int) -> float | None:
    if score is None:
        return None
    if kind == "binary":
        return (score - 0.5) / 0.5
    if kind == "multiclass":
        chance = 1.0 / max(k_eval, 2)
        return (score - chance) / max(1.0 - chance, 1e-6)
    return max(0.0, score)


def _best(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def compute_verdict(
    spec: LabelSpec,
    scores: dict[str, dict[str, float | None]],
    k_eval: int,
    status: str,
) -> str:
    if status != "ok":
        return "LOW-N"
    if spec.is_control:
        return "CONTROL"

    s_raw = _skill(scores["raw_obs"]["best"], spec.kind, k_eval)
    s_cat = _skill(scores["enc_concat"]["best"], spec.kind, k_eval)
    s_enc = _skill(scores["enc_out"]["best"], spec.kind, k_eval)
    s_rnn = _skill(scores["rnn_h"]["best"], spec.kind, k_eval)
    if s_raw is None or s_cat is None or s_enc is None or s_rnn is None:
        return "LOW-N"

    s_in = max(s_raw, s_cat)
    if s_in < 0.30:
        return "RNN-RECOVERED" if s_rnn >= 0.35 else "ENV-BLIND"

    # Info is present in raw_obs or enc_concat.
    dropped = (s_enc < 0.30) or (s_enc < 0.70 and s_enc < s_in - 0.15)
    if dropped:
        if s_rnn >= 0.35 and s_rnn >= s_enc + 0.15:
            return "RNN-RECOVERED"
        return "ENC-BOTTLENECK"
    return "VISIBLE"


# ---------------------------------------------------------------------------
# Standardization helper
# ---------------------------------------------------------------------------

def _standardize_pair(
    x_all: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_tr = np.nan_to_num(x_all[tr_idx].astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    x_te = np.nan_to_num(x_all[te_idx].astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    mean = x_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_tr.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    x_tr -= mean
    x_tr /= std
    np.clip(x_tr, -10.0, 10.0, out=x_tr)
    x_te -= mean
    x_te /= std
    np.clip(x_te, -10.0, 10.0, out=x_te)
    return x_tr, x_te


def _split_episodes(
    ep_ids: np.ndarray, train_frac: float, split_mode: str, max_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    uniq = np.unique(ep_ids)
    if uniq.size < 2:
        raise ValueError(
            f"Need at least 2 distinct episodes for episode-level split, got {uniq.size}"
        )
    if split_mode == "shuffled_eps":
        rng = np.random.default_rng(seed)
        uniq = rng.permutation(uniq)
    else:
        uniq = np.sort(uniq)

    n_ep_tr = int(round(train_frac * uniq.size))
    n_ep_tr = max(1, min(uniq.size - 1, n_ep_tr))
    tr_eps = uniq[:n_ep_tr]
    te_eps = uniq[n_ep_tr:]

    tr_mask = np.isin(ep_ids, tr_eps)
    te_mask = np.isin(ep_ids, te_eps)
    tr_idx = np.flatnonzero(tr_mask)
    te_idx = np.flatnonzero(te_mask)

    if max_samples > 0 and (tr_idx.size + te_idx.size) > max_samples:
        rng = np.random.default_rng(seed + 1)
        tr_cap = max(1, int(round(max_samples * (tr_idx.size / (tr_idx.size + te_idx.size)))))
        te_cap = max(1, max_samples - tr_cap)
        if tr_idx.size > tr_cap:
            tr_idx = np.sort(rng.choice(tr_idx, size=tr_cap, replace=False))
        if te_idx.size > te_cap:
            te_idx = np.sort(rng.choice(te_idx, size=te_cap, replace=False))

    return tr_idx, te_idx, tr_eps, te_eps


def _parse_only(only: str, specs: tuple[LabelSpec, ...]) -> list[LabelSpec]:
    if not only:
        return list(specs)
    tokens = [t.strip() for t in only.split(",") if t.strip()]
    out = []
    for sp in specs:
        for t in tokens:
            if (t.isdigit() and int(t) == sp.idx) or (not t.isdigit() and t in sp.name):
                out.append(sp)
                break
    return out


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _fmt(val: float | None) -> str:
    return "  -  " if val is None else f"{val:5.3f}"


def _fmt_delta(val: float | None) -> str:
    return "  -   " if val is None else f"{val:+6.3f}"


def _print_table(report: dict[str, Any]) -> None:
    hdr = report["header"]
    cfg = report["config"]
    spl = report["split"]
    print(
        f"=== NetHack Blindness Probe ({report['input']}) ===\n"
        f"N={hdr['num_samples']} (train={spl['num_samples_train']} / {spl['num_episodes_train']} eps, "
        f"test={spl['num_samples_test']} / {spl['num_episodes_test']} eps, split={cfg['split_mode']})\n"
        f"dims: raw={hdr['raw_dim']}->{cfg['raw_feat_dim']} ({cfg['raw_mode']}), "
        f"concat={hdr['concat_dim']}, enc={hdr['enc_dim']}, rnn={hdr['rnn_dim']} | "
        f"backend={cfg['backend']} ({cfg['device']}) | time={report['elapsed_sec']:.1f}s\n"
    )
    print(
        f"{'#':>2} {'label':<30} {'M':>3} {'nTe':>6} {'pos%':>5} | "
        f"{'raw L/M':^11} | {'cat L/M':^11} | {'enc L/M':^11} | {'rnn L/M':^11} | "
        f"{'d_enc':>6} {'verdict':<14}"
    )
    print("-" * 127)
    for row in report["labels"]:
        m_tag = {"binary": "AUC", "multiclass": "mF1", "regression": " R2"}[row["kind"]]
        pos_s = "  -  " if row["kind"] != "binary" or row["n_test"] == 0 else f"{100.0 * row['n_pos_test'] / row['n_test']:4.1f}%"
        if row["status"] != "ok":
            reason = row["skip_reason"] or "skip"
            msg = f"N/A ({reason})"
            print(
                f"{row['idx']:>2} {row['name']:<30} {m_tag:>3} {row['n_test']:>6} {pos_s:>5} | "
                f"{msg:^53} | {'  -   ':>6} {row['verdict']:<14}"
            )
            continue
        r = row["results"]
        pair = lambda k: f"{_fmt(r[k]['lin'])}/{_fmt(r[k]['mlp'])}"
        print(
            f"{row['idx']:>2} {row['name']:<30} {m_tag:>3} {row['n_test']:>6} {pos_s:>5} | "
            f"{pair('raw_obs')} | {pair('enc_concat')} | {pair('enc_out')} | {pair('rnn_h')} | "
            f"{_fmt_delta(row['delta_enc_best'])} {row['verdict']:<14}"
        )

    s = report["summary"]
    print("-" * 127)
    counts_str = "  ".join(f"{k}={v}" for k, v in s["counts"].items())
    print(f"Summary: {counts_str}")
    print(
        f"Sanity: controls_ok={s['controls_ok']} | "
        f"hidden_trap_ctrl_blind={s['hidden_trap_ctrl_blind']}"
    )
    print(
        "Legend: L/M = Linear/MLP probe (AUROC for binary, macro-F1 for multiclass, R^2 for regression); "
        "d_enc = best(enc_out) - best(raw_obs). "
        "Verdicts use skill-normalized thresholds (binary AUROC: 0.65/0.85)."
    )


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    header, arrays = load_nhprobe(args.probe_path)
    if header["num_labels"] < len(LABEL_SPECS):
        raise ValueError(
            f"Expected >= {len(LABEL_SPECS)} labels, got {header['num_labels']}"
        )

    ep_ids = np.asarray(arrays["ep_ids"], dtype=np.int32)
    tr_idx, te_idx, tr_eps, te_eps = _split_episodes(
        ep_ids, args.train_frac, args.split_mode, args.max_samples, args.seed
    )

    device = "numpy" if args.backend == "numpy" else _select_device(args.device, args.min_vram_mb)
    backend = "numpy" if device == "numpy" else "torch"
    if backend == "torch" and args.threads > 0:
        torch.set_num_threads(args.threads)

    if not args.quiet:
        print(
            f"Loaded {args.probe_path}: N={header['num_samples']}, "
            f"train={tr_idx.size} ({tr_eps.size} eps), test={te_idx.size} ({te_eps.size} eps), "
            f"backend={backend} ({device})",
            file=sys.stderr,
        )

    # Decode & standardize all 4 representations once on the train split.
    raw_idx_all = np.concatenate([tr_idx, te_idx])
    raw_sub = decode_raw_obs(arrays["raw_obs"][raw_idx_all], args.raw_mode, args.crop_offset)
    n_tr_all = tr_idx.size
    loc_tr = np.arange(n_tr_all, dtype=np.int64)
    loc_te = np.arange(n_tr_all, n_tr_all + te_idx.size, dtype=np.int64)
    raw_feat_dim = int(raw_sub.shape[1])

    rep_np: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "raw_obs": _standardize_pair(raw_sub, loc_tr, loc_te),
    }
    del raw_sub

    for rep in ("enc_concat", "enc_out", "rnn_h"):
        arr = np.asarray(arrays[rep])
        if not np.all(np.isfinite(arr[tr_idx])) or not np.all(np.isfinite(arr[te_idx])):
            print(f"warning: non-finite values detected in {rep}; replacing with 0", file=sys.stderr)
        rep_np[rep] = _standardize_pair(arr, tr_idx, te_idx)

    rep_tensors: dict[str, tuple[Any, Any]] | None = None
    if backend == "torch":
        try:
            rep_tensors = {
                k: (
                    torch.from_numpy(v[0]).to(device, non_blocking=False),
                    torch.from_numpy(v[1]).to(device, non_blocking=False),
                )
                for k, v in rep_np.items()
            }
        except RuntimeError as e:
            if device == "cuda" and args.device == "auto":
                print(f"warning: CUDA alloc failed ({e}); falling back to CPU", file=sys.stderr)
                device = "cpu"
                rep_tensors = {
                    k: (torch.from_numpy(v[0]), torch.from_numpy(v[1]))
                    for k, v in rep_np.items()
                }
            else:
                raise

    labels_tr_all = np.asarray(arrays["labels"][tr_idx], dtype=np.int32)
    labels_te_all = np.asarray(arrays["labels"][te_idx], dtype=np.int32)
    specs = _parse_only(args.only, LABEL_SPECS)

    rows_out: list[dict[str, Any]] = []
    for spec in specs:
        y_tr_raw = labels_tr_all[:, spec.idx]
        y_te_raw = labels_te_all[:, spec.idx]

        if spec.filt == ">0":
            m_tr = y_tr_raw > 0
            m_te = y_te_raw > 0
        elif spec.filt == ">=0":
            m_tr = y_tr_raw >= 0
            m_te = y_te_raw >= 0
        else:
            m_tr = np.ones(y_tr_raw.shape[0], dtype=bool)
            m_te = np.ones(y_te_raw.shape[0], dtype=bool)

        sub_tr = np.flatnonzero(m_tr)
        sub_te = np.flatnonzero(m_te)
        y_tr = y_tr_raw[sub_tr]
        y_te = y_te_raw[sub_te]

        # For multiclass conditional evaluation, drop test labels absent from train.
        k_tr = int(np.unique(y_tr).size) if y_tr.size else 0
        k_te = int(np.unique(y_te).size) if y_te.size else 0
        n_pos_tr = int(np.sum(y_tr == 1)) if spec.kind == "binary" else 0
        n_pos_te = int(np.sum(y_te == 1)) if spec.kind == "binary" else 0
        unseen_te = 0
        remap_classes: np.ndarray | None = None
        if spec.kind == "multiclass" and y_tr.size and y_te.size:
            remap_classes = np.unique(y_tr)
            keep_te = np.isin(y_te, remap_classes)
            unseen_te = int(y_te.size - keep_te.sum())
            if unseen_te > 0:
                sub_te = sub_te[keep_te]
                y_te = y_te[keep_te]
                k_te = int(np.unique(y_te).size) if y_te.size else 0

        skip_reason: str | None = None
        if sub_te.size < args.min_eval or sub_tr.size < args.min_eval:
            skip_reason = f"n<{args.min_eval}"
        elif spec.kind == "binary":
            if n_pos_tr == 0 or n_pos_tr == y_tr.size or n_pos_te == 0 or n_pos_te == y_te.size:
                skip_reason = "1-cls"
            elif min(n_pos_tr, y_tr.size - n_pos_tr) < args.min_pos or min(n_pos_te, y_te.size - n_pos_te) < args.min_pos:
                skip_reason = f"pos<{args.min_pos}"
        elif spec.kind == "multiclass":
            if k_tr < 2 or k_te < 2:
                skip_reason = "1-cls"
        elif spec.kind == "regression":
            if float(np.std(y_tr)) < 1e-6 or float(np.std(y_te)) < 1e-6:
                skip_reason = "const"

        chance = 0.5 if spec.kind == "binary" else (1.0 / max(k_te, 2) if spec.kind == "multiclass" else 0.0)
        entry: dict[str, Any] = {
            "idx": spec.idx,
            "name": spec.name,
            "group": spec.group,
            "kind": spec.kind,
            "metric": {"binary": "AUROC", "multiclass": "macro_f1", "regression": "R2"}[spec.kind],
            "filter": spec.filt,
            "is_control": spec.is_control,
            "is_hidden_ctrl": spec.is_hidden_ctrl,
            "n_train": int(sub_tr.size),
            "n_test": int(sub_te.size),
            "n_pos_train": n_pos_tr if spec.kind == "binary" else None,
            "n_pos_test": n_pos_te if spec.kind == "binary" else None,
            "k_classes_train": k_tr if spec.kind != "regression" else None,
            "k_classes_test": k_te if spec.kind != "regression" else None,
            "n_test_unseen_classes": unseen_te if spec.kind == "multiclass" else 0,
            "chance": chance,
            "status": "skip" if skip_reason else "ok",
            "skip_reason": skip_reason,
            "results": {},
            "delta_enc_lin": None,
            "delta_enc_mlp": None,
            "delta_enc_best": None,
            "delta_concat_best": None,
            "delta_rnn_enc_best": None,
            "verdict": "LOW-N",
        }

        if skip_reason is not None:
            rows_out.append(entry)
            continue

        if spec.kind == "multiclass" and remap_classes is not None:
            y_tr_fit = np.searchsorted(remap_classes, y_tr).astype(np.int64)
            y_te_eval = np.searchsorted(remap_classes, y_te).astype(np.int64)
            num_cls = int(remap_classes.size)
        else:
            y_tr_fit = y_tr.astype(np.int64 if spec.kind == "binary" else np.float32)
            y_te_eval = y_te.astype(np.int64 if spec.kind == "binary" else np.float32)
            num_cls = 2 if spec.kind == "binary" else 1

        if backend == "torch":
            t_tr_idx = torch.from_numpy(sub_tr).to(device) if sub_tr.size < n_tr_all else None
            t_te_idx = torch.from_numpy(sub_te).to(device) if sub_te.size < te_idx.size else None

        res: dict[str, dict[str, Any]] = {}
        for rep_i, rep in enumerate(REPS):
            rep_seed = args.seed * 1000 + spec.idx * 17 + rep_i
            if backend == "torch" and rep_tensors is not None:
                xt_all, xe_all = rep_tensors[rep]
                xt = xt_all if t_tr_idx is None else xt_all[t_tr_idx]
                xe = xe_all if t_te_idx is None else xe_all[t_te_idx]
                pred_lin = _fit_predict_torch(
                    xt, y_tr_fit, xe, spec.kind, num_cls, "lin",
                    args.hidden, args.epochs_lin, args.batch_size,
                    args.lr_lin, args.wd_lin, 0.0, rep_seed,
                )
                pred_mlp = _fit_predict_torch(
                    xt, y_tr_fit, xe, spec.kind, num_cls, "mlp",
                    args.hidden, args.epochs_mlp, args.batch_size,
                    args.lr_mlp, args.wd_mlp, args.dropout, rep_seed + 101,
                )
            else:
                xn_tr, xn_te = rep_np[rep]
                xt = xn_tr if sub_tr.size == n_tr_all else xn_tr[sub_tr]
                xe = xn_te if sub_te.size == te_idx.size else xn_te[sub_te]
                pred_lin = _fit_predict_numpy_lin(xt, y_tr_fit, xe, spec.kind, num_cls, args.wd_lin)
                pred_mlp = _fit_predict_numpy_adam(
                    xt, y_tr_fit, xe, spec.kind, num_cls, "mlp",
                    args.hidden, args.epochs_mlp, args.batch_size,
                    args.lr_mlp, args.wd_mlp, args.dropout, rep_seed + 101,
                )

            m_lin, aux_lin = _eval_preds(spec.kind, y_te_eval, pred_lin, num_cls)
            m_mlp, aux_mlp = _eval_preds(spec.kind, y_te_eval, pred_mlp, num_cls)
            res[rep] = {
                "lin": m_lin,
                "mlp": m_mlp,
                "best": _best(m_lin, m_mlp),
                "lin_aux": aux_lin,
                "mlp_aux": aux_mlp,
            }

        entry["results"] = res
        d_sub = lambda a, b: None if (a is None or b is None) else float(a - b)
        entry["delta_enc_lin"] = d_sub(res["enc_out"]["lin"], res["raw_obs"]["lin"])
        entry["delta_enc_mlp"] = d_sub(res["enc_out"]["mlp"], res["raw_obs"]["mlp"])
        entry["delta_enc_best"] = d_sub(res["enc_out"]["best"], res["raw_obs"]["best"])
        entry["delta_concat_best"] = d_sub(res["enc_concat"]["best"], res["raw_obs"]["best"])
        entry["delta_rnn_enc_best"] = d_sub(res["rnn_h"]["best"], res["enc_out"]["best"])
        entry["verdict"] = compute_verdict(spec, res, k_te, "ok")
        rows_out.append(entry)

        if not args.quiet:
            print(
                f"  [{spec.idx:>2}/39] {spec.name:<30} "
                f"raw={_fmt(res['raw_obs']['best'])} enc={_fmt(res['enc_out']['best'])} "
                f"rnn={_fmt(res['rnn_h']['best'])} -> {entry['verdict']}",
                file=sys.stderr,
            )

    counts: dict[str, int] = {
        "VISIBLE": 0, "ENC-BOTTLENECK": 0, "RNN-RECOVERED": 0,
        "ENV-BLIND": 0, "CONTROL": 0, "LOW-N": 0,
    }
    for row in rows_out:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1

    ctrls = [r for r in rows_out if r["is_control"] and r["status"] == "ok"]
    controls_ok: bool | None = None
    if ctrls:
        controls_ok = all(
            (r["results"]["raw_obs"]["best"] or 0.0) >= 0.75
            and (r["results"]["enc_out"]["best"] or 0.0) >= 0.75
            for r in ctrls
        )
    hidden_ctrls = [r for r in rows_out if r["is_hidden_ctrl"] and r["status"] == "ok"]
    hidden_blind: bool | None = (
        all(r["verdict"] == "ENV-BLIND" for r in hidden_ctrls) if hidden_ctrls else None
    )

    elapsed = time.perf_counter() - t0
    report = {
        "schema": "nhprobe_blindness_v1",
        "input": args.probe_path,
        "header": header,
        "config": {
            "split_mode": args.split_mode,
            "train_frac": args.train_frac,
            "raw_mode": args.raw_mode,
            "raw_feat_dim": raw_feat_dim,
            "crop_offset": args.crop_offset if args.crop_offset >= 0 else (OFF_CROP if header["raw_dim"] == V7_RAW_DIM else -1),
            "backend": backend,
            "device": device,
            "hidden": args.hidden,
            "epochs_lin": args.epochs_lin,
            "epochs_mlp": args.epochs_mlp,
            "batch_size": args.batch_size,
            "lr_lin": args.lr_lin,
            "lr_mlp": args.lr_mlp,
            "wd_lin": args.wd_lin,
            "wd_mlp": args.wd_mlp,
            "dropout": args.dropout,
            "min_eval": args.min_eval,
            "min_pos": args.min_pos,
            "max_samples": args.max_samples,
            "seed": args.seed,
        },
        "split": {
            "num_episodes_total": int(tr_eps.size + te_eps.size),
            "num_episodes_train": int(tr_eps.size),
            "num_episodes_test": int(te_eps.size),
            "num_samples_train": int(tr_idx.size),
            "num_samples_test": int(te_idx.size),
            "train_ep_range": [int(tr_eps.min()), int(tr_eps.max())],
            "test_ep_range": [int(te_eps.min()), int(te_eps.max())],
        },
        "elapsed_sec": round(elapsed, 3),
        "summary": {
            "counts": counts,
            "controls_ok": controls_ok,
            "hidden_trap_ctrl_blind": hidden_blind,
            "bottlenecks": [r["name"] for r in rows_out if r["verdict"] == "ENC-BOTTLENECK"],
            "env_blind": [r["name"] for r in rows_out if r["verdict"] == "ENV-BLIND"],
            "rnn_recovered": [r["name"] for r in rows_out if r["verdict"] == "RNN-RECOVERED"],
        },
        "labels": rows_out,
    }

    _print_table(report)
    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote JSON report to {args.out_json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Finlay-style blindness probe evaluator for NetHack .nhprobe dumps."
    )
    p.add_argument("probe_path", help="Path to input .nhprobe binary file")
    p.add_argument("--out-json", default="", help="Write structured JSON report to this path")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--min-vram-mb", type=int, default=512, help="Min free VRAM for auto CUDA selection")
    p.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")
    p.add_argument("--raw-mode", choices=("unpacked", "bytes"), default="unpacked")
    p.add_argument("--crop-offset", type=int, default=-1, help="Override u16 9x9 crop byte offset (-1=auto)")
    p.add_argument("--split-mode", choices=("sorted", "shuffled_eps"), default="sorted")
    p.add_argument("--train-frac", type=float, default=0.75)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs-lin", type=int, default=35)
    p.add_argument("--epochs-mlp", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr-lin", type=float, default=3e-3)
    p.add_argument("--lr-mlp", type=float, default=1e-3)
    p.add_argument("--wd-lin", type=float, default=1e-2)
    p.add_argument("--wd-mlp", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--min-eval", type=int, default=20, help="Min train/test rows per label")
    p.add_argument("--min-pos", type=int, default=5, help="Min positive/negative rows for binary labels")
    p.add_argument("--max-samples", type=int, default=0, help="Optional cap on total sampled rows (0=all)")
    p.add_argument("--only", default="", help="Comma-separated label indices or name substrings")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="PyTorch CPU thread count (0=default)")
    p.add_argument("--quiet", action="store_true")
    return p


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
