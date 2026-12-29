      
"""Standalone Pure-PyTorch Golden Reference for W4A8-G64 Operator Primitives.

Scope:
  1. Per-token symmetric INT8 dynamic quantization / dequantization (with optional input smooth scale).
  2. W4A8-G64 INT4-in-INT8 weight packing, 256x256 tile-frame layout (34,816 B/tile),
     and hardware-exact mod-256 signed INT8 dequantization.
  3. Standalone W4A8-G64 GroupedGEMM (both from BF16 activations and from pre-quantized INT8 tensors),
     covering Stage-A (expansion-width) and Stage-B (projection-width) operator shapes independently.
  4. Expert-Parallel (EP) INT8 Dispatch and BF16 / INT8 Combine + ascending peer-order FP32 Fold.

Default Real Operator Geometry Preset (ep16_h3840):
  EP=16, E=384 (L=24/rank), top_k=8, max_rows=512, typical_rows_sweep=(64, 128, 256, 480, 512)
  - Stage-A / Expansion-width GEMM : K=3840, N=2560 (125,337,600 B tile frames/rank; 3,904 B INT8 Dispatch)
  - Stage-B / Projection-width GEMM: K=1280, N=3840 ( 62,668,800 B tile frames/rank; 7,680 B BF16 / 3,904 B INT8 Combine)

Additional Generic Presets:
  ep16_h4096, ep32_h4096, ep32_h5120

Dependencies:
  Python standard library + PyTorch only (zero external dependencies).

Run built-in real-dimension + toy EP4 self-verification directly on CPU:
  python3 w4a8_g64_op_golden.py
  python3 w4a8_g64_op_golden.py --preset ep32_h5120
  python3 w4a8_g64_op_golden.py --list-presets
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

G64_GROUP_SIZE: int = 64
G64_MAX_GROUP_SCALE: int = 17
G64_TILE_DIM: int = 256
G64_TILE_NIBBLE_BYTES: int = 32768  # 256(N) x 256(K) / 2
G64_TILE_SCALE_BYTES: int = 1024  # (256 / 64) x 256
G64_TILE_BIAS_BYTES: int = 1024  # (256 / 64) x 256
G64_TILE_FRAME_BYTES: int = G64_TILE_NIBBLE_BYTES + G64_TILE_SCALE_BYTES + G64_TILE_BIAS_BYTES  # 34,816 B
DISPATCH_META_BYTES: int = 64
DEFAULT_ROWS_SWEEP: tuple[int, ...] = (64, 128, 256, 480, 512)


# ---------------------------------------------------------------------------
# 0. Parameterized Geometry, Real-Dimension Presets, and Byte-Footprint Helpers
# ---------------------------------------------------------------------------


def align_up(value: int, alignment: int) -> int:
    """Round non-negative integer value up to the next multiple of alignment."""
    if value < 0 or alignment <= 0:
        raise ValueError(f"Expected value >= 0 and alignment > 0, got value={value}, alignment={alignment}")
    return ((value + alignment - 1) // alignment) * alignment


def _canonical_combine_mode(combine_mode: str) -> str:
    mode = combine_mode.strip().lower()
    if mode in ("bf16", "int8"):
        return mode
    raise ValueError(f"Unsupported combine_mode={repr(combine_mode)}; expected 'bf16' or 'int8'")


def dispatch_int8_packet_bytes(k_dim: int) -> int:
    """Per-token wire packet width for INT8 Dispatch: align_up(K, 64) + 64 B metadata."""
    if k_dim <= 0:
        raise ValueError(f"k_dim must be positive, got {k_dim}")
    return align_up(k_dim, 64) + DISPATCH_META_BYTES


def combine_packet_bytes(dim: int, combine_mode: str) -> int:
    """Per-token wire packet width for Combine (BF16: 2*D; INT8: align_up(D + 4, 64))."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    canonical = _canonical_combine_mode(combine_mode)
    if canonical == "bf16":
        return dim * 2
    return align_up(dim + 4, 64)


def g64_weight_footprint_bytes(
    num_local_experts: int,
    k_dim: int,
    n_dim: int,
    *,
    has_input_smooth: bool = False,
    shared_input_smooth: bool = True,
) -> dict[str, int]:
    """Exact per-rank weight byte footprint for a single W4A8-G64 matrix [E_local, K, N]."""
    if num_local_experts <= 0 or k_dim <= 0 or n_dim <= 0:
        raise ValueError("num_local_experts, k_dim, and n_dim must be positive")
    if k_dim % G64_TILE_DIM != 0 or n_dim % G64_TILE_DIM != 0:
        raise ValueError(
            f"256x256 tile-frame accounting requires K and N divisible by {G64_TILE_DIM}, got K={k_dim}, N={n_dim}"
        )
    n_tiles = n_dim // G64_TILE_DIM
    k_tiles = k_dim // G64_TILE_DIM
    tile_frame_bytes = num_local_experts * n_tiles * k_tiles * G64_TILE_FRAME_BYTES
    channel_scale_bytes = num_local_experts * n_dim * 4
    if not has_input_smooth:
        smooth_scale_bytes = 0
    elif shared_input_smooth:
        smooth_scale_bytes = k_dim * 4
    else:
        smooth_scale_bytes = num_local_experts * k_dim * 4
    return {
        "n_tiles": n_tiles,
        "k_tiles": k_tiles,
        "tile_frame_bytes": tile_frame_bytes,
        "channel_scale_bytes": channel_scale_bytes,
        "smooth_scale_bytes": smooth_scale_bytes,
        "total_bytes": tile_frame_bytes + channel_scale_bytes + smooth_scale_bytes,
    }


@dataclass(frozen=True)
class OpGeometryConfig:
    """Real-dimension geometry for standalone W4A8-G64 GroupedGEMM and EP Dispatch/Combine primitives.

    Covers both standalone operator GEMM shapes independently with zero activation or cascade coupling:
      - Stage-A / Expansion-width GEMM : (k_dim_a, n_dim_a), default (3840, 2560)
      - Stage-B / Projection-width GEMM: (k_dim_b, n_dim_b), default (1280, 3840)
    """

    name: str = "ep16_h3840"
    ep_size: int = 16
    num_experts: int = 384
    k_dim_a: int = 3840
    n_dim_a: int = 2560
    k_dim_b: int = 1280
    n_dim_b: int = 3840
    top_k: int = 8
    max_rows: int = 512
    typical_rows_sweep: tuple[int, ...] = DEFAULT_ROWS_SWEEP
    group_size: int = G64_GROUP_SIZE

    def __post_init__(self) -> None:
        if self.ep_size <= 0 or self.num_experts <= 0 or self.num_experts % self.ep_size != 0:
            raise ValueError("num_experts must be positively divisible by ep_size")
        if self.group_size != G64_GROUP_SIZE:
            raise ValueError(f"W4A8-G64 requires group_size={G64_GROUP_SIZE}, got {self.group_size}")
        for label, dim in (
            ("k_dim_a", self.k_dim_a),
            ("n_dim_a", self.n_dim_a),
            ("k_dim_b", self.k_dim_b),
            ("n_dim_b", self.n_dim_b),
        ):
            if dim <= 0 or dim % self.group_size != 0:
                raise ValueError(f"{label} must be a positive multiple of {self.group_size}, got {dim}")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must lie in [1, num_experts]")
        if self.max_rows <= 0:
            raise ValueError("max_rows must be positive")
        if any(r <= 0 or r > self.max_rows for r in self.typical_rows_sweep):
            raise ValueError(f"All typical_rows_sweep entries must lie in [1, {self.max_rows}]")

    @property
    def local_experts(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def stage_a_shape(self) -> tuple[int, int]:
        """(K, N) for Stage-A / Expansion-width standalone W4A8-G64 GroupedGEMM."""
        return (self.k_dim_a, self.n_dim_a)

    @property
    def stage_b_shape(self) -> tuple[int, int]:
        """(K, N) for Stage-B / Projection-width standalone W4A8-G64 GroupedGEMM."""
        return (self.k_dim_b, self.n_dim_b)

    @property
    def worst_case_local_hits(self) -> int:
        return self.ep_size * self.max_rows * self.top_k

    @property
    def worst_case_expert_hits(self) -> int:
        return self.ep_size * self.max_rows

    @property
    def dispatch_packet_bytes(self) -> int:
        return dispatch_int8_packet_bytes(self.k_dim_a)

    def combine_packet_bytes(self, combine_mode: str, *, dim: int | None = None) -> int:
        width = self.n_dim_b if dim is None else dim
        return combine_packet_bytes(width, combine_mode)

    def stage_a_weight_footprint_bytes(
        self,
        *,
        has_input_smooth: bool = False,
        shared_input_smooth: bool = True,
    ) -> dict[str, int]:
        return g64_weight_footprint_bytes(
            self.local_experts,
            self.k_dim_a,
            self.n_dim_a,
            has_input_smooth=has_input_smooth,
            shared_input_smooth=shared_input_smooth,
        )

    def stage_b_weight_footprint_bytes(
        self,
        *,
        has_input_smooth: bool = False,
        shared_input_smooth: bool = False,
    ) -> dict[str, int]:
        return g64_weight_footprint_bytes(
            self.local_experts,
            self.k_dim_b,
            self.n_dim_b,
            has_input_smooth=has_input_smooth,
            shared_input_smooth=shared_input_smooth,
        )

    def summary_lines(self) -> tuple[str, ...]:
        fp_a = self.stage_a_weight_footprint_bytes(has_input_smooth=True, shared_input_smooth=True)
        fp_b = self.stage_b_weight_footprint_bytes(has_input_smooth=True, shared_input_smooth=False)
        return (
            (
                f"Preset     : {self.name} | EP={self.ep_size}, E={self.num_experts} "
                f"(L={self.local_experts}/rank), top_k={self.top_k}, max_rows={self.max_rows}, "
                f"rows_sweep={self.typical_rows_sweep}"
            ),
            (
                f"Stage-A    : K={self.k_dim_a}, N={self.n_dim_a} | "
                f"tile_frames={self.local_experts}x{fp_a['n_tiles']}x{fp_a['k_tiles']}x{G64_TILE_FRAME_BYTES}"
                f"={fp_a['tile_frame_bytes']:,} B/rank | "
                f"channel_scale={fp_a['channel_scale_bytes']:,} B | Dispatch INT8={self.dispatch_packet_bytes:,} B/tok"
            ),
            (
                f"Stage-B    : K={self.k_dim_b}, N={self.n_dim_b} | "
                f"tile_frames={self.local_experts}x{fp_b['n_tiles']}x{fp_b['k_tiles']}x{G64_TILE_FRAME_BYTES}"
                f"={fp_b['tile_frame_bytes']:,} B/rank | "
                f"channel_scale={fp_b['channel_scale_bytes']:,} B | "
                f"Combine BF16={self.combine_packet_bytes('bf16'):,} B/tok, "
                f"INT8={self.combine_packet_bytes('int8'):,} B/tok"
            ),
            (
                f"Capacity   : worst_case_local_hits={self.worst_case_local_hits:,} rows/rank, "
                f"worst_case_expert_hits={self.worst_case_expert_hits:,} rows/expert"
            ),
        )


W4A8G64OpConfig = OpGeometryConfig

GEOMETRY_PRESETS: dict[str, OpGeometryConfig] = {
    "ep16_h3840": OpGeometryConfig(
        name="ep16_h3840",
        ep_size=16,
        num_experts=384,
        k_dim_a=3840,
        n_dim_a=2560,
        k_dim_b=1280,
        n_dim_b=3840,
        top_k=8,
        max_rows=512,
        typical_rows_sweep=DEFAULT_ROWS_SWEEP,
    ),
    "ep16_h4096": OpGeometryConfig(
        name="ep16_h4096",
        ep_size=16,
        num_experts=384,
        k_dim_a=4096,
        n_dim_a=3072,
        k_dim_b=1536,
        n_dim_b=4096,
        top_k=8,
        max_rows=512,
        typical_rows_sweep=DEFAULT_ROWS_SWEEP,
    ),
    "ep32_h4096": OpGeometryConfig(
        name="ep32_h4096",
        ep_size=32,
        num_experts=384,
        k_dim_a=4096,
        n_dim_a=3072,
        k_dim_b=1536,
        n_dim_b=4096,
        top_k=8,
        max_rows=512,
        typical_rows_sweep=DEFAULT_ROWS_SWEEP,
    ),
    "ep32_h5120": OpGeometryConfig(
        name="ep32_h5120",
        ep_size=32,
        num_experts=384,
        k_dim_a=5120,
        n_dim_a=3072,
        k_dim_b=1536,
        n_dim_b=5120,
        top_k=8,
        max_rows=512,
        typical_rows_sweep=DEFAULT_ROWS_SWEEP,
    ),
}


def get_geometry_preset(name: str = "ep16_h3840") -> OpGeometryConfig:
    """Look up a real-dimension geometry preset by generic name ('default' -> 'ep16_h3840')."""
    key = name.strip().lower()
    if key == "default":
        key = "ep16_h3840"
    if key not in GEOMETRY_PRESETS:
        valid = ", ".join(GEOMETRY_PRESETS.keys())
        raise ValueError(f"Unknown geometry preset {repr(name)}; expected 'default' or one of: {valid}")
    return GEOMETRY_PRESETS[key]


# ---------------------------------------------------------------------------
# 1. Per-Token Symmetric INT8 Quantization and Dequantization
# ---------------------------------------------------------------------------


def quantize_per_token_int8(
    x_bf16: torch.Tensor,
    smooth_scale: torch.Tensor | None = None,
    *,
    mode: str = "dispatch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric INT8 dynamic quantization along the last dimension.

    Args:
      x_bf16: Input tensor of shape [..., K] (BF16 or FP32).
      smooth_scale: Optional pre-quantization multiplicative scale broadcastable to [..., K].
      mode:
        - "dispatch"       : Standard dynamic INT8 quantization using FP32 tensor division
                             for scale = peak / 127.0 and inv = 127.0 / max(peak, 1e-32)
                             (0 when scale <= 1e-32), symmetric clamp [-127, 127].
        - "combine"        : Peer-local FP32 weighted-sum Combine quantization:
                             scale = peak / 127.0; q = round(x / max(scale, 1e-30)).
        - "bf16_roundtrip" : Peak computed in FP32, activation cast through BF16 before
                             scaling by reciprocal(max(scale, fp32_tiny)).

    Returns:
      (q_int8 [..., K] int8, token_scale_fp32 [..., 1] float32).
    """
    x = x_bf16.float()
    if smooth_scale is not None:
        if smooth_scale.shape[-1] != x.shape[-1]:
            raise ValueError(
                f"smooth_scale last dim {smooth_scale.shape[-1]} mismatches input last dim {x.shape[-1]}"
            )
        x = x * smooth_scale.to(device=x.device, dtype=torch.float32)

    peak = x.abs().amax(dim=-1, keepdim=True)
    if mode == "dispatch":
        limit = torch.full_like(peak, 127.0)
        scale = torch.div(peak, limit)
        inverse = torch.where(scale > 1e-32, torch.div(limit, peak.clamp_min(1e-32)), 0.0)
        quantized = (x * inverse).round().clamp(-127.0, 127.0).to(torch.int8)
        return quantized, scale
    if mode == "combine":
        scale = peak / 127.0
        quantized = (x / scale.clamp_min(1e-30)).round().clamp(-127.0, 127.0).to(torch.int8)
        return quantized, scale
    if mode == "bf16_roundtrip":
        scale = peak * (1.0 / 127.0)
        x_bf = x.to(torch.bfloat16).float()
        inverse = scale.clamp_min(torch.finfo(torch.float32).tiny).reciprocal()
        quantized = (x_bf * inverse).round().clamp(-127.0, 127.0).to(torch.int8)
        return quantized, scale
    raise ValueError(
        f"Unsupported INT8 quant mode={repr(mode)}; expected 'dispatch', 'combine', or 'bf16_roundtrip'"
    )


def dequantize_per_token_int8(q_int8: torch.Tensor, token_scale_fp32: torch.Tensor) -> torch.Tensor:
    """Dequantize per-token symmetric INT8 tensor [..., K] using FP32 scale [..., 1] -> FP32."""
    scale = token_scale_fp32.to(device=q_int8.device, dtype=torch.float32)
    if scale.ndim == q_int8.ndim - 1:
        scale = scale.unsqueeze(-1)
    return q_int8.float() * scale


# ---------------------------------------------------------------------------
# 2. W4A8-G64 Weight Packing, 256x256 Tile Frames, and Exact Mod-256 Dequant
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class G64Int4WeightPack:
    """Packed W4A8-G64 INT4-in-INT8 weight tensors for a group of E experts [E, K, N]."""

    fused_weight: torch.Tensor  # [E, N, K//2] int8 (flat order per expert: [K//64, N, 32] uint8)
    group_scale: torch.Tensor  # [E, K//64, N] uint8 in [0, 17]
    group_bias: torch.Tensor  # [E, K//64, N] uint8 = (128 - group_zero * group_scale) & 0xFF
    channel_scale: torch.Tensor  # [E, N] float32
    input_smooth_scale: torch.Tensor | None = None  # optional [K] (shared) or [E, K] (per-expert) float32

    @property
    def num_experts(self) -> int:
        return int(self.fused_weight.shape[0])

    @property
    def n_dim(self) -> int:
        return int(self.fused_weight.shape[1])

    @property
    def k_dim(self) -> int:
        return int(self.fused_weight.shape[2]) * 2

    def slice_experts(self, start: int, end: int) -> G64Int4WeightPack:
        """Return a view covering experts [start:end] (for per-rank local expert sharding)."""
        smooth = self.input_smooth_scale
        if smooth is not None and smooth.ndim == 2:
            smooth = smooth[start:end]
        return G64Int4WeightPack(
            fused_weight=self.fused_weight[start:end],
            group_scale=self.group_scale[start:end],
            group_bias=self.group_bias[start:end],
            channel_scale=self.channel_scale[start:end],
            input_smooth_scale=smooth,
        )


def prepare_g64_fused_weight(raw_packed_ekn: torch.Tensor) -> torch.Tensor:
    """Convert raw packed-K INT4 nibbles [E, K//2, N] (int8) to fused G64 layout [E, N, K//2].

    Input byte j stores low nibble = k=2j and high nibble = k=2j+1.
    Output packs each 64-K group into 32 bytes where low nibbles hold k_in_grp=0..31 and
    high nibbles hold k_in_grp=32..63 (underlying flat storage per expert: [K//64, N, 32]).
    """
    if raw_packed_ekn.ndim != 3 or raw_packed_ekn.dtype is not torch.int8:
        raise ValueError("Expected 3D int8 raw_packed_ekn [E, K//2, N]")
    experts, half_k, n_out = raw_packed_ekn.shape
    k_in = 2 * half_k
    if k_in % G64_GROUP_SIZE != 0 or n_out % G64_GROUP_SIZE != 0:
        raise ValueError(f"G64 requires K and N divisible by {G64_GROUP_SIZE}, got K={k_in}, N={n_out}")
    packed = torch.empty_like(raw_packed_ekn)
    for e in range(experts):
        blocks = raw_packed_ekn[e].view(torch.uint8).reshape(k_in // G64_GROUP_SIZE, 2, 16, n_out)
        first, second = blocks[:, 0], blocks[:, 1]
        even = (first & 0x0F) | ((second & 0x0F) << 4)
        odd = (first >> 4) | (second & 0xF0)
        physical = torch.stack((even, odd), dim=2).flatten(1, 2).transpose(1, 2).contiguous()
        packed[e].view(torch.uint8).copy_(physical.reshape(half_k, n_out))
    return packed.reshape(experts, n_out, half_k).contiguous()


def prepare_g64_fused_bias(group_scale: torch.Tensor, group_zero: torch.Tensor) -> torch.Tensor:
    """Encode affine uint8 group_zero into G64 uint8 group_bias = (128 - gz * gs) & 0xFF."""
    if group_scale.shape != group_zero.shape:
        raise ValueError("group_scale and group_zero shapes must match")
    if group_scale.dtype is not torch.uint8 or group_zero.dtype is not torch.uint8:
        raise TypeError("group_scale and group_zero must be uint8")
    if group_scale.numel() > 0 and int(group_scale.max().item()) > G64_MAX_GROUP_SCALE:
        raise ValueError(f"group_scale must lie in [0, {G64_MAX_GROUP_SCALE}]")
    return ((128 - group_zero.to(torch.int32) * group_scale.to(torch.int32)) & 0xFF).to(torch.uint8).contiguous()


def pack_affine_uint4_g64(
    q4_unsigned: torch.Tensor,
    group_scale: torch.Tensor,
    group_zero: torch.Tensor,
    channel_scale: torch.Tensor,
    *,
    input_smooth_scale: torch.Tensor | None = None,
) -> G64Int4WeightPack:
    """Pack logical unsigned 4-bit weights [E, K, N] in [0, 15] with affine (gs, gz) into G64Int4WeightPack."""
    if q4_unsigned.ndim != 3:
        raise ValueError(f"Expected 3D unsigned INT4 tensor [E, K, N], got {tuple(q4_unsigned.shape)}")
    if q4_unsigned.numel() > 0 and (int(q4_unsigned.min().item()) < 0 or int(q4_unsigned.max().item()) > 15):
        raise ValueError("Unsigned INT4 nibbles must lie in [0, 15]")
    nibbles = q4_unsigned.to(torch.uint8)
    raw_packed = (nibbles[:, 0::2, :] | (nibbles[:, 1::2, :] << 4)).view(torch.int8).contiguous()
    gs = group_scale.to(torch.uint8).contiguous()
    gz = group_zero.to(torch.uint8).contiguous()
    return G64Int4WeightPack(
        fused_weight=prepare_g64_fused_weight(raw_packed),
        group_scale=gs,
        group_bias=prepare_g64_fused_bias(gs, gz),
        channel_scale=channel_scale.to(torch.float32).contiguous(),
        input_smooth_scale=None if input_smooth_scale is None else input_smooth_scale.to(torch.float32).contiguous(),
    )


def pack_signed_int4_g64(
    w_signed_int4: torch.Tensor,
    group_scale: torch.Tensor,
    channel_scale: torch.Tensor,
    *,
    input_smooth_scale: torch.Tensor | None = None,
) -> G64Int4WeightPack:
    """Pack logical symmetric signed INT4 weights [E, K, N] in [-8, 7] into a G64Int4WeightPack.

    Sets unsigned nibble q4 = w_s4 + 8 and group_zero = 8 so decoded INT8 is w_s4 * group_scale.
    """
    if w_signed_int4.ndim != 3:
        raise ValueError(f"Expected 3D signed INT4 tensor [E, K, N], got {tuple(w_signed_int4.shape)}")
    if w_signed_int4.numel() > 0 and (int(w_signed_int4.min().item()) < -8 or int(w_signed_int4.max().item()) > 7):
        raise ValueError("Signed INT4 weights must lie in [-8, 7]")
    nibbles = (w_signed_int4.to(torch.int32) + 8).to(torch.uint8)
    gs = group_scale.to(torch.uint8).contiguous()
    gz = torch.full_like(gs, 8, dtype=torch.uint8)
    return pack_affine_uint4_g64(
        nibbles,
        gs,
        gz,
        channel_scale,
        input_smooth_scale=input_smooth_scale,
    )


def pack_g64_tile_frames(weights: G64Int4WeightPack) -> torch.Tensor:
    """Pack G64 weights into hardware 256x256 tile frames [E, N//256, K//256, 34816] (uint8).

    Each 34,816 B frame holds:
      [0     : 32768) : 4 K-groups x 256 N x 32 B fused nibbles (32,768 B)
      [32768 : 33792) : 4 K-groups x 256 N x  1 B group_scale   ( 1,024 B)
      [33792 : 34816) : 4 K-groups x 256 N x  1 B group_bias    ( 1,024 B)
    """
    e = weights.num_experts
    n_dim = weights.n_dim
    k_dim = weights.k_dim
    if k_dim % G64_TILE_DIM != 0 or n_dim % G64_TILE_DIM != 0:
        raise ValueError(f"Tile packing requires K and N divisible by {G64_TILE_DIM}, got K={k_dim}, N={n_dim}")
    n_tiles = n_dim // G64_TILE_DIM
    k_tiles = k_dim // G64_TILE_DIM
    groups_per_tile = G64_TILE_DIM // G64_GROUP_SIZE  # 4

    nib = (
        weights.fused_weight.contiguous()
        .view(torch.uint8)
        .reshape(e, k_tiles, groups_per_tile, n_tiles, G64_TILE_DIM, 32)
        .permute(0, 3, 1, 2, 4, 5)
        .reshape(e, n_tiles, k_tiles, G64_TILE_NIBBLE_BYTES)
    )
    gs = (
        weights.group_scale.contiguous()
        .reshape(e, k_tiles, groups_per_tile, n_tiles, G64_TILE_DIM)
        .permute(0, 3, 1, 2, 4)
        .reshape(e, n_tiles, k_tiles, G64_TILE_SCALE_BYTES)
    )
    gb = (
        weights.group_bias.contiguous()
        .reshape(e, k_tiles, groups_per_tile, n_tiles, G64_TILE_DIM)
        .permute(0, 3, 1, 2, 4)
        .reshape(e, n_tiles, k_tiles, G64_TILE_BIAS_BYTES)
    )
    return torch.cat((nib, gs, gb), dim=-1).contiguous()


def unpack_g64_tile_frames(tile_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of pack_g64_tile_frames: [E, N//256, K//256, 34816] -> (fused_weight, group_scale, group_bias)."""
    if tile_frames.ndim != 4 or tile_frames.shape[-1] != G64_TILE_FRAME_BYTES or tile_frames.dtype is not torch.uint8:
        raise ValueError(f"Expected uint8 tile_frames [E, N_tiles, K_tiles, {G64_TILE_FRAME_BYTES}]")
    e, n_tiles, k_tiles, _ = tile_frames.shape
    groups_per_tile = G64_TILE_DIM // G64_GROUP_SIZE  # 4
    n_dim = n_tiles * G64_TILE_DIM
    k_dim = k_tiles * G64_TILE_DIM
    groups = k_dim // G64_GROUP_SIZE

    nib = tile_frames[..., :G64_TILE_NIBBLE_BYTES]
    gs = tile_frames[..., G64_TILE_NIBBLE_BYTES : G64_TILE_NIBBLE_BYTES + G64_TILE_SCALE_BYTES]
    gb = tile_frames[..., G64_TILE_NIBBLE_BYTES + G64_TILE_SCALE_BYTES :]

    fused_weight = (
        nib.reshape(e, n_tiles, k_tiles, groups_per_tile, G64_TILE_DIM, 32)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(e, n_dim, k_dim // 2)
        .view(torch.int8)
    )
    group_scale = (
        gs.reshape(e, n_tiles, k_tiles, groups_per_tile, G64_TILE_DIM)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(e, groups, n_dim)
    )
    group_bias = (
        gb.reshape(e, n_tiles, k_tiles, groups_per_tile, G64_TILE_DIM)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(e, groups, n_dim)
    )
    return fused_weight, group_scale, group_bias


def dequant_w4_g64(
    fused_weight: torch.Tensor,
    group_scale: torch.Tensor,
    group_bias: torch.Tensor,
    channel_scale: torch.Tensor | None = None,
    *,
    group_size: int = G64_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode one expert's W4A8-G64 weight to exact signed INT8 values [K, N] (int32) and optional FP32.

    Exact hardware mod-256 decode per element in K-group g = k // 64:
        w_int8[k, n] = ((nibble[k, n] * int32(group_scale[g, n]) + int32(group_bias[g, n])) & 0xFF) - 128
    """
    if group_size != G64_GROUP_SIZE:
        raise ValueError(f"W4A8-G64 requires group_size={G64_GROUP_SIZE}, got {group_size}")
    n_out, half_k = fused_weight.shape
    k_in = half_k * 2
    groups = k_in // group_size
    packed = fused_weight.contiguous().view(torch.uint8).reshape(groups, n_out, 32).transpose(1, 2)
    nibbles = torch.cat((packed & 0x0F, packed >> 4), dim=1).to(torch.int32)
    decoded_int8 = (
        ((nibbles * group_scale.to(torch.int32).unsqueeze(1) + group_bias.to(torch.int32).unsqueeze(1)) & 0xFF) - 128
    ).reshape(k_in, n_out)
    w_fp32 = None if channel_scale is None else decoded_int8.float() * channel_scale.float().unsqueeze(0)
    return decoded_int8, w_fp32


# ---------------------------------------------------------------------------
# 3. Standalone W4A8-G64 GroupedGEMM Primitives
# ---------------------------------------------------------------------------


def w4a8_g64_grouped_gemm_from_quantized(
    q_int8: torch.Tensor,
    token_scale_fp32: torch.Tensor,
    expert_counts: torch.Tensor,
    weights: G64Int4WeightPack,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Standalone W4A8-G64 GroupedGEMM from pre-quantized INT8 activations [T, K] and scales [T, 1].

    Computes per-expert:
        acc = q_int8[slice] @ w_int8[e]       (exact INT32-equivalent dot product)
        y   = (acc * channel_scale[e]) * token_scale[slice]
    and casts to output_dtype (default bfloat16).
    """
    if q_int8.ndim != 2 or q_int8.dtype is not torch.int8:
        raise ValueError(f"Expected 2D int8 q_int8 [T, K], got {tuple(q_int8.shape)} ({q_int8.dtype})")
    total_tokens, k_dim = q_int8.shape
    if k_dim != weights.k_dim:
        raise ValueError(f"Activation k_dim={k_dim} mismatches weights.k_dim={weights.k_dim}")

    scales = token_scale_fp32.to(device=q_int8.device, dtype=torch.float32)
    if scales.ndim == 1:
        scales = scales.unsqueeze(-1)
    if scales.shape != (total_tokens, 1):
        raise ValueError(f"Expected token_scale_fp32 shape ({total_tokens}, 1), got {tuple(scales.shape)}")

    counts = expert_counts.to(dtype=torch.int64, device="cpu").reshape(-1)
    if counts.shape[0] != weights.num_experts:
        raise ValueError(f"expert_counts length {counts.shape[0]} mismatches weights.num_experts={weights.num_experts}")
    if int(counts.sum().item()) != total_tokens:
        raise ValueError(f"sum(expert_counts)={int(counts.sum().item())} mismatches q_int8 rows={total_tokens}")

    out = torch.empty((total_tokens, weights.n_dim), dtype=output_dtype, device=q_int8.device)
    offset = 0
    for e in range(weights.num_experts):
        cnt = int(counts[e].item())
        if cnt < 0:
            raise ValueError(f"Negative expert count {cnt} at expert {e}")
        if cnt == 0:
            continue
        w_i8, _ = dequant_w4_g64(
            weights.fused_weight[e],
            weights.group_scale[e],
            weights.group_bias[e],
        )
        a_q = q_int8[offset : offset + cnt]
        a_s = scales[offset : offset + cnt]
        if a_q.device.type == "cpu":
            acc_fp32 = torch.matmul(a_q.to(torch.int32), w_i8.to(device=a_q.device)).to(torch.float32)
        else:
            acc_fp32 = torch.matmul(a_q.float(), w_i8.to(device=a_q.device, dtype=torch.float32))
        cs = weights.channel_scale[e].to(device=q_int8.device, dtype=torch.float32)
        y_fp32 = (acc_fp32 * cs) * a_s
        out[offset : offset + cnt] = y_fp32.to(output_dtype)
        offset += cnt
    return out


def w4a8_g64_grouped_gemm_golden(
    x_bf16: torch.Tensor,
    expert_counts: torch.Tensor,
    weights: G64Int4WeightPack,
    input_smooth_scale: torch.Tensor | None = None,
    *,
    quant_mode: str = "dispatch",
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Standalone W4A8-G64 GroupedGEMM from BF16 activations [T, K] -> BF16 (or FP32) [T, N].

    Supports optional shared [K] or per-expert [E, K] input_smooth_scale applied before
    per-token dynamic INT8 quantization.
    """
    if x_bf16.ndim != 2:
        raise ValueError(f"Expected 2D x_bf16 [T, K], got {tuple(x_bf16.shape)}")
    smooth = input_smooth_scale if input_smooth_scale is not None else weights.input_smooth_scale

    if smooth is None or smooth.ndim == 1 or (smooth.ndim == 2 and smooth.shape[0] == 1):
        smooth_1d = None if smooth is None else smooth.reshape(-1)
        q_int8, token_scale = quantize_per_token_int8(x_bf16, smooth_scale=smooth_1d, mode=quant_mode)
        return w4a8_g64_grouped_gemm_from_quantized(
            q_int8,
            token_scale,
            expert_counts,
            weights,
            output_dtype=output_dtype,
        )

    if smooth.ndim != 2 or smooth.shape != (weights.num_experts, weights.k_dim):
        raise ValueError(
            f"Expected input_smooth_scale shape ({weights.k_dim},) or ({weights.num_experts}, {weights.k_dim}), "
            f"got {tuple(smooth.shape)}"
        )

    total_tokens = x_bf16.shape[0]
    counts = expert_counts.to(dtype=torch.int64, device="cpu").reshape(-1)
    if counts.shape[0] != weights.num_experts or int(counts.sum().item()) != total_tokens:
        raise ValueError("expert_counts shape or sum mismatches x_bf16 and weights")

    q_all = torch.empty((total_tokens, weights.k_dim), dtype=torch.int8, device=x_bf16.device)
    s_all = torch.empty((total_tokens, 1), dtype=torch.float32, device=x_bf16.device)
    offset = 0
    for e in range(weights.num_experts):
        cnt = int(counts[e].item())
        if cnt == 0:
            continue
        q_e, s_e = quantize_per_token_int8(
            x_bf16[offset : offset + cnt],
            smooth_scale=smooth[e],
            mode=quant_mode,
        )
        q_all[offset : offset + cnt] = q_e
        s_all[offset : offset + cnt] = s_e
        offset += cnt
    return w4a8_g64_grouped_gemm_from_quantized(
        q_all,
        s_all,
        expert_counts,
        weights,
        output_dtype=output_dtype,
    )


# ---------------------------------------------------------------------------
# 4. Standalone EP INT8 Dispatch and BF16 / INT8 Combine + Ascending FP32 Fold
# ---------------------------------------------------------------------------


def _resolve_num_experts(rank_topk_ids: torch.Tensor, ep_size: int, num_experts: int | None) -> int:
    if num_experts is not None:
        if num_experts <= 0 or num_experts % ep_size != 0:
            raise ValueError(f"num_experts={num_experts} must be positively divisible by ep_size={ep_size}")
        return int(num_experts)
    max_id = int(rank_topk_ids.max().item()) if rank_topk_ids.numel() > 0 else -1
    return align_up(max(max_id + 1, ep_size), ep_size)


@dataclass(frozen=True)
class Int8DispatchResult:
    """Outputs of standalone EP per-token INT8 Dispatch primitive."""

    packet_q_int8: torch.Tensor  # [EP, M, K] int8 (source-side quantized once before fan-out)
    packet_scale_fp32: torch.Tensor  # [EP, M, 1] float32 (embedded in 64 B dispatch metadata)
    packet_bytes: int  # align_up(K, 64) + 64
    rank_buckets_q_int8: tuple[torch.Tensor, ...]  # len=EP, each [rank_hits_r, K] int8
    rank_buckets_scale_fp32: tuple[torch.Tensor, ...]  # len=EP, each [rank_hits_r, 1] float32
    rank_bucket_src_tokens: tuple[torch.Tensor, ...]  # len=EP, each [rank_hits_r] int64
    rank_bucket_slots: tuple[torch.Tensor, ...]  # len=EP, each [rank_hits_r] int64
    expert_counts: torch.Tensor  # [EP, local_experts] int64
    comm_stats: dict[str, Any]


@dataclass(frozen=True)
class CombineFoldResult:
    """Outputs of standalone EP Combine + strict ascending peer-order (0..EP-1) FP32 Fold."""

    output: torch.Tensor  # [EP, M, D] bfloat16
    combine_mode: str
    packet_bytes: int
    comm_stats: dict[str, Any]


def ep_dispatch_int8_golden(
    rank_hidden_bf16: torch.Tensor,
    rank_topk_ids: torch.Tensor,
    smooth_scale: torch.Tensor | None = None,
    *,
    num_experts: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> Int8DispatchResult:
    """Standalone EP per-token INT8 Dispatch primitive.

    Quantizes each source token once into INT8 + FP32 scale (packet width align_up(K, 64) + 64 B),
    deduplicates wire transfers per unique (src_token, dst_rank) pair, and materializes per-rank
    expert-grouped activation buckets and histograms.
    """
    if rank_hidden_bf16.ndim != 3:
        raise ValueError(f"Expected 3D rank_hidden_bf16 [EP, M, K], got {tuple(rank_hidden_bf16.shape)}")
    ep, rows, k_dim = rank_hidden_bf16.shape
    if rank_topk_ids.ndim != 3 or rank_topk_ids.shape[:2] != (ep, rows):
        raise ValueError(f"rank_topk_ids shape {tuple(rank_topk_ids.shape)} mismatches [EP={ep}, M={rows}, top_k]")

    total_experts = _resolve_num_experts(rank_topk_ids, ep, num_experts)
    local_experts = total_experts // ep
    device = rank_hidden_bf16.device
    total_tokens = ep * rows
    top_k = rank_topk_ids.shape[2]

    hidden_bf16 = rank_hidden_bf16.to(torch.bfloat16).contiguous()
    topk_ids = rank_topk_ids.to(dtype=torch.int32, device=device).contiguous()
    active = (
        torch.ones((ep, rows), dtype=torch.bool, device=device)
        if token_mask is None
        else token_mask.to(dtype=torch.bool, device=device).contiguous()
    )
    if active.shape != (ep, rows):
        raise ValueError(f"token_mask shape {tuple(active.shape)} mismatches ({ep}, {rows})")

    if smooth_scale is not None and smooth_scale.ndim != 1:
        raise ValueError(f"Dispatch shared smooth_scale must be 1D [K], got {tuple(smooth_scale.shape)}")

    packet_q, packet_s = quantize_per_token_int8(hidden_bf16, smooth_scale=smooth_scale, mode="dispatch")
    flat_q = packet_q.reshape(total_tokens, k_dim)
    flat_s = packet_s.reshape(total_tokens, 1)
    flat_ids = topk_ids.reshape(total_tokens, top_k)
    flat_active = active.reshape(total_tokens)

    valid_hit = (flat_ids >= 0) & (flat_ids < total_experts) & flat_active[:, None]
    dst_ranks_per_hit = torch.where(valid_hit, flat_ids // local_experts, torch.full_like(flat_ids, -1))
    src_rank_per_tok = torch.arange(ep, device=device).repeat_interleave(rows)

    unique_total_packets = 0
    unique_remote_packets = 0
    for dst_r in range(ep):
        hit_dst = (dst_ranks_per_hit == dst_r).any(dim=-1)
        unique_total_packets += int(hit_dst.sum().item())
        unique_remote_packets += int((hit_dst & (src_rank_per_tok != dst_r)).sum().item())

    expert_counts = torch.zeros((ep, local_experts), dtype=torch.int64, device=device)
    buckets_q: list[torch.Tensor] = []
    buckets_s: list[torch.Tensor] = []
    buckets_tok: list[torch.Tensor] = []
    buckets_slot: list[torch.Tensor] = []

    for dst_r in range(ep):
        tok_parts: list[torch.Tensor] = []
        slot_parts: list[torch.Tensor] = []
        for local_e in range(local_experts):
            global_e = dst_r * local_experts + local_e
            hit_tok, hit_slot = torch.where((flat_ids == global_e) & flat_active[:, None])
            expert_counts[dst_r, local_e] = int(hit_tok.numel())
            if hit_tok.numel() > 0:
                tok_parts.append(hit_tok)
                slot_parts.append(hit_slot)
        if tok_parts:
            all_tok = torch.cat(tok_parts, dim=0)
            all_slot = torch.cat(slot_parts, dim=0)
            buckets_q.append(flat_q[all_tok].contiguous())
            buckets_s.append(flat_s[all_tok].contiguous())
            buckets_tok.append(all_tok)
            buckets_slot.append(all_slot)
        else:
            buckets_q.append(torch.empty((0, k_dim), dtype=torch.int8, device=device))
            buckets_s.append(torch.empty((0, 1), dtype=torch.float32, device=device))
            buckets_tok.append(torch.empty((0,), dtype=torch.int64, device=device))
            buckets_slot.append(torch.empty((0,), dtype=torch.int64, device=device))

    pkt_bytes = dispatch_int8_packet_bytes(k_dim)
    rank_hits = expert_counts.sum(dim=1)
    mean_rank_hits = float(rank_hits.float().mean().item()) if ep > 0 else 0.0
    max_rank_hits = int(rank_hits.max().item()) if ep > 0 else 0

    return Int8DispatchResult(
        packet_q_int8=packet_q.contiguous(),
        packet_scale_fp32=packet_s.contiguous(),
        packet_bytes=pkt_bytes,
        rank_buckets_q_int8=tuple(buckets_q),
        rank_buckets_scale_fp32=tuple(buckets_s),
        rank_bucket_src_tokens=tuple(buckets_tok),
        rank_bucket_slots=tuple(buckets_slot),
        expert_counts=expert_counts,
        comm_stats={
            "unique_dispatch_packets": unique_total_packets,
            "remote_dispatch_packets": unique_remote_packets,
            "dispatch_packet_bytes": pkt_bytes,
            "total_remote_dispatch_bytes": unique_remote_packets * pkt_bytes,
            "total_hits": int(expert_counts.sum().item()),
            "max_rank_hits": max_rank_hits,
            "rank_skew_ratio": (max_rank_hits / mean_rank_hits) if mean_rank_hits > 0.0 else 0.0,
            "max_expert_hits": int(expert_counts.max().item()),
        },
    )


def ep_combine_fold_golden(
    rank_expert_outputs_bf16: Sequence[torch.Tensor],
    rank_topk_ids: torch.Tensor,
    rank_topk_weights: torch.Tensor,
    combine_mode: str = "bf16",
    *,
    num_experts: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> CombineFoldResult:
    """Standalone EP Combine + strict ascending peer-order (0..EP-1) FP32 Fold primitive.

    Each rank pre-reduces weighted local-expert outputs in FP32, encodes its peer payload as
    BF16 (2*D B) or symmetric per-token INT8 (align_up(D + 4, 64) B), and folds all EP peers in
    strict ascending rank order (0 -> EP - 1) in FP32 before casting once to BF16.
    """
    canonical_comb = _canonical_combine_mode(combine_mode)
    if rank_topk_ids.ndim != 3 or rank_topk_weights.shape != rank_topk_ids.shape:
        raise ValueError("rank_topk_ids and rank_topk_weights must share shape [EP, M, top_k]")
    ep, rows, top_k = rank_topk_ids.shape
    if len(rank_expert_outputs_bf16) != ep:
        raise ValueError(f"Expected {ep} per-rank expert output tensors, got {len(rank_expert_outputs_bf16)}")

    out_dim = int(rank_expert_outputs_bf16[0].shape[-1])
    device = rank_expert_outputs_bf16[0].device
    for r, tensor in enumerate(rank_expert_outputs_bf16):
        if tensor.ndim != 2 or int(tensor.shape[1]) != out_dim:
            raise ValueError(f"Rank {r} expert output shape {tuple(tensor.shape)} mismatches [hits, {out_dim}]")

    total_experts = _resolve_num_experts(rank_topk_ids, ep, num_experts)
    local_experts = total_experts // ep
    total_tokens = ep * rows

    topk_ids = rank_topk_ids.to(dtype=torch.int32, device=device).contiguous()
    topk_weights = rank_topk_weights.to(dtype=torch.float32, device=device).contiguous()
    active = (
        torch.ones((ep, rows), dtype=torch.bool, device=device)
        if token_mask is None
        else token_mask.to(dtype=torch.bool, device=device).contiguous()
    )
    if active.shape != (ep, rows):
        raise ValueError(f"token_mask shape {tuple(active.shape)} mismatches ({ep}, {rows})")

    flat_ids = topk_ids.reshape(total_tokens, top_k)
    flat_weights = topk_weights.reshape(total_tokens, top_k)
    flat_active = active.reshape(total_tokens)

    valid_hit = (flat_ids >= 0) & (flat_ids < total_experts) & flat_active[:, None]
    dst_ranks_per_hit = torch.where(valid_hit, flat_ids // local_experts, torch.full_like(flat_ids, -1))
    src_rank_per_tok = torch.arange(ep, device=device).repeat_interleave(rows)

    unique_total_packets = 0
    unique_remote_packets = 0
    peer_payloads: list[torch.Tensor] = []

    for dst_r in range(ep):
        hit_dst = (dst_ranks_per_hit == dst_r).any(dim=-1)
        unique_total_packets += int(hit_dst.sum().item())
        unique_remote_packets += int((hit_dst & (src_rank_per_tok != dst_r)).sum().item())

        rank_out = rank_expert_outputs_bf16[dst_r].to(device=device, dtype=torch.bfloat16)
        local_contrib = torch.zeros((total_tokens, out_dim), dtype=torch.float32, device=device)
        offset = 0
        for local_e in range(local_experts):
            global_e = dst_r * local_experts + local_e
            hit_tok, hit_slot = torch.where((flat_ids == global_e) & flat_active[:, None])
            num_hits = int(hit_tok.numel())
            if num_hits == 0:
                continue
            expert_out = rank_out[offset : offset + num_hits]
            offset += num_hits
            local_contrib.index_add_(0, hit_tok, expert_out.float() * flat_weights[hit_tok, hit_slot, None])
        if offset != rank_out.shape[0]:
            raise ValueError(
                f"Rank {dst_r} output row count {rank_out.shape[0]} mismatches routed hits {offset}"
            )

        if canonical_comb == "int8":
            comb_q, comb_s = quantize_per_token_int8(local_contrib, mode="combine")
            peer_payloads.append(dequantize_per_token_int8(comb_q, comb_s))
        else:
            peer_payloads.append(local_contrib.to(torch.bfloat16).float())

    # Strict ascending peer-order (0 -> EP - 1) FP32 fold -> BF16
    folded = torch.zeros((total_tokens, out_dim), dtype=torch.float32, device=device)
    for dst_r in range(ep):
        folded = folded + peer_payloads[dst_r]
    output_ep = folded.to(torch.bfloat16).reshape(ep, rows, out_dim).contiguous()

    pkt_bytes = combine_packet_bytes(out_dim, canonical_comb)
    return CombineFoldResult(
        output=output_ep,
        combine_mode=canonical_comb,
        packet_bytes=pkt_bytes,
        comm_stats={
            "combine_mode": canonical_comb,
            "unique_combine_packets": unique_total_packets,
            "remote_combine_packets": unique_remote_packets,
            "combine_packet_bytes": pkt_bytes,
            "total_remote_combine_bytes": unique_remote_packets * pkt_bytes,
        },
    )


# ---------------------------------------------------------------------------
# 5. Deterministic Data Helpers, Real-Dimension Verification, and Self-Test
# ---------------------------------------------------------------------------


def _det_uniform(shape: tuple[int, ...], salt: int) -> torch.Tensor:
    """Deterministic pseudo-random values in (0, 1) using pure integer hashing."""
    numel = math.prod(shape)
    idx = torch.arange(numel, dtype=torch.int64) + int(salt) * 1315423911
    h = (idx * 1664525 + 1013904223) & 0x7FFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0x7FFFFFFF
    return ((h.to(torch.float64) + 0.5) / float(0x80000000)).to(torch.float32).reshape(shape)


def _det_normal(shape: tuple[int, ...], salt: int) -> torch.Tensor:
    """Deterministic standard-normal tensor via Box-Muller on hashed uniforms."""
    u1 = _det_uniform(shape, salt=salt).clamp(1e-6, 1.0 - 1e-6)
    u2 = _det_uniform(shape, salt=salt + 17)
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)


def _det_randint(low: int, high: int, shape: tuple[int, ...], salt: int, dtype: torch.dtype) -> torch.Tensor:
    u = _det_uniform(shape, salt=salt)
    return (low + torch.floor(u * float(high - low)).to(torch.int64)).clamp(low, high - 1).to(dtype)


def _cosine_and_snr(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    r = reference.float().reshape(-1)
    cos = float(F.cosine_similarity(a, r, dim=0).item())
    snr_db = 20.0 * math.log10(max(float(r.norm().item()), 1e-12) / max(float((a - r).norm().item()), 1e-12))
    return cos, snr_db


def _make_synthetic_weights(
    num_experts: int,
    k_dim: int,
    n_dim: int,
    *,
    salt: int = 101,
    with_shared_smooth: bool = False,
) -> G64Int4WeightPack:
    q4 = _det_randint(0, 16, (num_experts, k_dim, n_dim), salt=salt, dtype=torch.uint8)
    gs = _det_randint(1, 5, (num_experts, k_dim // G64_GROUP_SIZE, n_dim), salt=salt + 1, dtype=torch.uint8)
    gz = _det_randint(6, 10, (num_experts, k_dim // G64_GROUP_SIZE, n_dim), salt=salt + 2, dtype=torch.uint8)
    cs = _det_uniform((num_experts, n_dim), salt=salt + 3) * 0.01 + 0.002
    smooth = (_det_uniform((k_dim,), salt=salt + 4) * 0.4 + 0.8) if with_shared_smooth else None
    return pack_affine_uint4_g64(q4, gs, gz, cs, input_smooth_scale=smooth)


def _make_routing(
    ep_size: int,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    salt: int = 201,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = _det_uniform((ep_size, num_tokens, num_experts), salt=salt)
    _, idx = torch.topk(scores, k=top_k, dim=-1)
    weights = torch.softmax(_det_normal((ep_size, num_tokens, top_k), salt=salt + 1), dim=-1)
    return idx.to(torch.int32).contiguous(), weights.to(torch.float32).contiguous()


def _check_wrapped_bias_edge() -> None:
    """Verify exact mod-256 wrap when group_zero * group_scale > 128 (gs=17, gz=10, gb=214)."""
    k_dim, n_dim = 64, 64
    gs = torch.full((1, k_dim // G64_GROUP_SIZE, n_dim), 17, dtype=torch.uint8)
    gz = torch.full((1, k_dim // G64_GROUP_SIZE, n_dim), 10, dtype=torch.uint8)
    gb = prepare_g64_fused_bias(gs, gz)
    assert int(gb[0, 0, 0].item()) == 214, f"Expected wrapped bias 214, got {int(gb[0, 0, 0].item())}"

    q4 = (torch.arange(k_dim, dtype=torch.uint8) % 16).view(1, k_dim, 1).expand(1, k_dim, n_dim).contiguous()
    cs = torch.ones((1, n_dim), dtype=torch.float32)
    pack = pack_affine_uint4_g64(q4, gs, gz, cs)
    decoded, _ = dequant_w4_g64(pack.fused_weight[0], pack.group_scale[0], pack.group_bias[0])

    expected_hw = ((q4[0].to(torch.int32) * 17 + 214) & 0xFF) - 128
    assert torch.equal(decoded, expected_hw)
    in_range = q4[0] >= 3
    assert torch.equal(decoded[in_range], (q4[0][in_range].to(torch.int32) - 10) * 17)


def _check_analytic_exact(k_dim: int, n_dim: int) -> None:
    """Closed-form 0-ULP check on arbitrary 256-aligned (K, N) with symmetric signed INT4 packing."""
    w_s4 = torch.ones((1, k_dim, n_dim), dtype=torch.int32)
    w_s4[:, :, 0::2] = -2
    w_s4[:, :, 1::2] = 3
    gs = torch.full((1, k_dim // G64_GROUP_SIZE, n_dim), 2, dtype=torch.uint8)
    # Choose channel_scale = 1 / (k_dim // 2) so exact result is 4 * w_s4 * row_scale
    cs = torch.full((1, n_dim), 2.0 / float(k_dim), dtype=torch.float32)
    pack = pack_signed_int4_g64(w_s4, gs, cs)

    row_scales = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.bfloat16)[:, None]
    x = torch.ones((4, k_dim), dtype=torch.bfloat16) * row_scales
    counts = torch.tensor([4], dtype=torch.int64)
    y = w4a8_g64_grouped_gemm_golden(x, counts, pack)
    assert torch.equal(y[:, 0::2].float(), (-8.0 * row_scales.float()).expand(4, n_dim // 2))
    assert torch.equal(y[:, 1::2].float(), (12.0 * row_scales.float()).expand(4, n_dim // 2))


def _check_real_dimension_primitives(cfg: OpGeometryConfig) -> None:
    """Fast CPU verification at exact real operator dimensions and EP/expert topology."""
    fp_a = cfg.stage_a_weight_footprint_bytes(has_input_smooth=True, shared_input_smooth=True)
    fp_b = cfg.stage_b_weight_footprint_bytes(has_input_smooth=True, shared_input_smooth=False)
    if cfg.name == "ep16_h3840":
        assert cfg.ep_size == 16 and cfg.num_experts == 384 and cfg.local_experts == 24 and cfg.top_k == 8
        assert fp_a["tile_frame_bytes"] == 125_337_600
        assert fp_b["tile_frame_bytes"] == 62_668_800
        assert cfg.dispatch_packet_bytes == 3_904
        assert cfg.combine_packet_bytes("bf16") == 7_680
        assert cfg.combine_packet_bytes("int8") == 3_904
        assert cfg.worst_case_local_hits == 65_536
        assert cfg.worst_case_expert_hits == 8_192

    # 1. Exact closed-form check at real Stage-A and Stage-B shapes
    _check_analytic_exact(cfg.k_dim_a, cfg.n_dim_a)
    _check_analytic_exact(cfg.k_dim_b, cfg.n_dim_b)
    print(
        f"  [PASS] real-dim analytic GroupedGEMM Stage-A ({cfg.k_dim_a}x{cfg.n_dim_a}) "
        f"& Stage-B ({cfg.k_dim_b}x{cfg.n_dim_b}): 0-ULP"
    )

    # 2. Real-dim 2-expert Stage-A and Stage-B tile-frame bijection + GroupedGEMM parity
    subset_e = 2
    counts_sub = torch.tensor([6, 10], dtype=torch.int64)
    total_rows_sub = int(counts_sub.sum().item())

    w_a = _make_synthetic_weights(subset_e, cfg.k_dim_a, cfg.n_dim_a, salt=1101, with_shared_smooth=True)
    frames_a = pack_g64_tile_frames(w_a)
    assert frames_a.shape == (subset_e, cfg.n_dim_a // G64_TILE_DIM, cfg.k_dim_a // G64_TILE_DIM, G64_TILE_FRAME_BYTES)
    ufw_a, ugs_a, ugb_a = unpack_g64_tile_frames(frames_a)
    assert torch.equal(ufw_a, w_a.fused_weight) and torch.equal(ugs_a, w_a.group_scale) and torch.equal(ugb_a, w_a.group_bias)

    x_a = (_det_normal((total_rows_sub, cfg.k_dim_a), salt=1111) * 0.25).to(torch.bfloat16)
    qa, sa = quantize_per_token_int8(x_a, smooth_scale=w_a.input_smooth_scale, mode="dispatch")
    out_a_q = w4a8_g64_grouped_gemm_from_quantized(qa, sa, counts_sub, w_a)
    out_a_bf = w4a8_g64_grouped_gemm_golden(x_a, counts_sub, w_a)
    assert out_a_q.shape == (total_rows_sub, cfg.n_dim_a) and torch.equal(out_a_q, out_a_bf)

    w_b = _make_synthetic_weights(subset_e, cfg.k_dim_b, cfg.n_dim_b, salt=1201, with_shared_smooth=False)
    frames_b = pack_g64_tile_frames(w_b)
    assert frames_b.shape == (subset_e, cfg.n_dim_b // G64_TILE_DIM, cfg.k_dim_b // G64_TILE_DIM, G64_TILE_FRAME_BYTES)
    ufw_b, ugs_b, ugb_b = unpack_g64_tile_frames(frames_b)
    assert torch.equal(ufw_b, w_b.fused_weight) and torch.equal(ugs_b, w_b.group_scale) and torch.equal(ugb_b, w_b.group_bias)

    per_expert_smooth_b = _det_uniform((subset_e, cfg.k_dim_b), salt=1211) * 0.4 + 0.8
    x_b = (_det_normal((total_rows_sub, cfg.k_dim_b), salt=1221) * 0.25).to(torch.bfloat16)
    out_b = w4a8_g64_grouped_gemm_golden(x_b, counts_sub, w_b, input_smooth_scale=per_expert_smooth_b)
    assert out_b.shape == (total_rows_sub, cfg.n_dim_b) and bool(torch.isfinite(out_b).all().item())
    print(
        f"  [PASS] real-dim 256x256 tile-frame bijection & subset GroupedGEMM "
        f"(Stage-A {tuple(frames_a.shape)}, Stage-B {tuple(frames_b.shape)}): 0-ULP"
    )

    # 3. Full real EP topology routing + INT8 Dispatch + BF16/INT8 Combine/Fold verification
    rows_per_rank = 4
    x_ep = (_det_normal((cfg.ep_size, rows_per_rank, cfg.k_dim_a), salt=1301) * 0.25).to(torch.bfloat16)
    topk_ids, topk_weights = _make_routing(cfg.ep_size, rows_per_rank, cfg.num_experts, cfg.top_k, salt=1311)
    disp = ep_dispatch_int8_golden(
        x_ep,
        topk_ids,
        smooth_scale=w_a.input_smooth_scale,
        num_experts=cfg.num_experts,
    )
    assert disp.packet_bytes == cfg.dispatch_packet_bytes
    assert disp.expert_counts.shape == (cfg.ep_size, cfg.local_experts)
    assert int(disp.expert_counts.sum().item()) == cfg.ep_size * rows_per_rank * cfg.top_k

    # Synthetic per-rank Stage-B-width outputs matching exact routed hits on every EP rank
    rank_outs_b = [
        (_det_normal((int(disp.expert_counts[r].sum().item()), cfg.n_dim_b), salt=1400 + r) * 0.25).to(torch.bfloat16)
        for r in range(cfg.ep_size)
    ]
    comb_bf16 = ep_combine_fold_golden(
        rank_outs_b,
        topk_ids,
        topk_weights,
        combine_mode="bf16",
        num_experts=cfg.num_experts,
    )
    comb_bf16_replay = ep_combine_fold_golden(
        rank_outs_b,
        topk_ids,
        topk_weights,
        combine_mode="bf16",
        num_experts=cfg.num_experts,
    )
    comb_int8 = ep_combine_fold_golden(
        rank_outs_b,
        topk_ids,
        topk_weights,
        combine_mode="int8",
        num_experts=cfg.num_experts,
    )
    assert comb_bf16.packet_bytes == cfg.combine_packet_bytes("bf16")
    assert comb_int8.packet_bytes == cfg.combine_packet_bytes("int8")
    assert comb_bf16.output.shape == (cfg.ep_size, rows_per_rank, cfg.n_dim_b)
    assert torch.equal(comb_bf16.output, comb_bf16_replay.output)
    cos_i8, snr_i8 = _cosine_and_snr(comb_int8.output, comb_bf16.output)
    assert cos_i8 > 0.999 and snr_i8 > 35.0
    print(
        f"  [PASS] real-dim EP={cfg.ep_size} E={cfg.num_experts} (L={cfg.local_experts}) top_k={cfg.top_k} "
        f"Dispatch ({disp.packet_bytes} B) & Combine ({comb_bf16.packet_bytes}/{comb_int8.packet_bytes} B): "
        f"det=0, cos={cos_i8:.7f}, SNR={snr_i8:.2f} dB"
    )


def _check_toy_ep4_e2e() -> None:
    """Full end-to-end EP4 check materializing all experts (Dispatch -> GroupedGEMM -> Combine/Fold)."""
    ep_size, num_experts, k_dim, n_dim, top_k, num_tokens = 4, 8, 256, 256, 2, 6
    local_experts = num_experts // ep_size

    x_zero = torch.zeros((2, k_dim), dtype=torch.bfloat16)
    qz, sz = quantize_per_token_int8(x_zero)
    assert int(qz.abs().max().item()) == 0 and float(sz.abs().max().item()) == 0.0
    assert bool(torch.isfinite(dequantize_per_token_int8(qz, sz)).all().item())

    weights = _make_synthetic_weights(num_experts, k_dim, n_dim, salt=101, with_shared_smooth=True)
    x_ep = (_det_normal((ep_size, num_tokens, k_dim), salt=301) * 0.25).to(torch.bfloat16)
    topk_ids, topk_weights = _make_routing(ep_size, num_tokens, num_experts, top_k, salt=201)

    disp = ep_dispatch_int8_golden(x_ep, topk_ids, smooth_scale=weights.input_smooth_scale, num_experts=num_experts)
    assert int(disp.expert_counts.sum().item()) == ep_size * num_tokens * top_k

    rank_outs_from_q: list[torch.Tensor] = []
    flat_x = x_ep.reshape(ep_size * num_tokens, k_dim)
    for r in range(ep_size):
        local_w = weights.slice_experts(r * local_experts, (r + 1) * local_experts)
        out_q = w4a8_g64_grouped_gemm_from_quantized(
            disp.rank_buckets_q_int8[r],
            disp.rank_buckets_scale_fp32[r],
            disp.expert_counts[r],
            local_w,
        )
        out_bf16 = w4a8_g64_grouped_gemm_golden(
            flat_x[disp.rank_bucket_src_tokens[r]],
            disp.expert_counts[r],
            local_w,
            input_smooth_scale=weights.input_smooth_scale,
        )
        assert torch.equal(out_q, out_bf16), f"Rank {r} quantized vs bf16 GroupedGEMM diverged"
        rank_outs_from_q.append(out_q)

    comb_bf16 = ep_combine_fold_golden(rank_outs_from_q, topk_ids, topk_weights, combine_mode="bf16", num_experts=num_experts)
    comb_int8 = ep_combine_fold_golden(rank_outs_from_q, topk_ids, topk_weights, combine_mode="int8", num_experts=num_experts)
    cos_i8, snr_i8 = _cosine_and_snr(comb_int8.output, comb_bf16.output)
    assert cos_i8 > 0.999 and snr_i8 > 35.0

    mask = torch.ones((ep_size, num_tokens), dtype=torch.bool)
    mask[:, -1] = False
    disp_m = ep_dispatch_int8_golden(x_ep, topk_ids, num_experts=num_experts, token_mask=mask)
    assert int(disp_m.expert_counts.sum().item()) == ep_size * (num_tokens - 1) * top_k
    outs_m = [
        w4a8_g64_grouped_gemm_from_quantized(
            disp_m.rank_buckets_q_int8[r],
            disp_m.rank_buckets_scale_fp32[r],
            disp_m.expert_counts[r],
            weights.slice_experts(r * local_experts, (r + 1) * local_experts),
        )
        for r in range(ep_size)
    ]
    comb_m = ep_combine_fold_golden(outs_m, topk_ids, topk_weights, combine_mode="bf16", num_experts=num_experts, token_mask=mask)
    assert int(torch.count_nonzero(comb_m.output[:, -1, :]).item()) == 0
    print(f"  [PASS] full EP4 E2E (Dispatch -> GroupedGEMM -> Combine/Fold + token_mask): cos={cos_i8:.7f}, SNR={snr_i8:.2f} dB")


def _run_self_test(preset: str = "ep16_h3840") -> None:
    cfg = get_geometry_preset(preset)
    print("=== W4A8-G64 Standalone Operator Primitives Self-Test ===")
    for line in cfg.summary_lines():
        print(line)

    _check_wrapped_bias_edge()
    print("  [PASS] wrapped group_bias edge (gs=17, gz=10, gb=214): exact mod-256 decode")

    _check_real_dimension_primitives(cfg)
    _check_toy_ep4_e2e()
    print("ALL W4A8-G64 OPERATOR PRIMITIVE SELF-TESTS PASSED.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Pure-PyTorch W4A8-G64 Operator Golden Reference.")
    parser.add_argument(
        "--preset",
        default="ep16_h3840",
        choices=("default", *GEOMETRY_PRESETS.keys()),
        help="Real-dimension geometry preset (default: ep16_h3840).",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Print exact geometry, packet-width, and weight-footprint summaries for all presets and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.list_presets:
        for preset_cfg in GEOMETRY_PRESETS.values():
            for line in preset_cfg.summary_lines():
                print(line)
            print()
        return
    _run_self_test(preset=args.preset)


if __name__ == "__main__":
    main()

    