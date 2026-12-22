from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

GROUP_PAD = 16
CHUNK, BLOCK_W, BLOCK_C = 512, 32, 64


@triton.jit
def _o_partial(P, V, OUT, W, stride_ph, stride_vk, stride_vw, stride_ok, stride_os,
               G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr, BW: tl.constexpr):
    kv = tl.program_id(0)
    sp = tl.program_id(1)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    acc = tl.zeros((GP, D), dtype=tl.float32)
    for w0 in range(sp * CHUNK, sp * CHUNK + CHUNK, BW):
        w = w0 + tl.arange(0, BW)
        wm = w < W
        pt = tl.load(P + (kv * G + g)[:, None] * stride_ph + w[None, :], mask=(g[:, None] < G) & wm[None, :], other=0.0)
        vt = tl.load(V + kv * stride_vk + w[:, None] * stride_vw + d[None, :], mask=wm[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(pt, vt, input_precision="ieee")
    tl.store(OUT + kv * stride_ok + sp * stride_os + g[:, None] * D + d[None, :], acc, mask=g[:, None] < G)


@triton.jit
def _dist(P, V, O, COLS, DISPLACEMENT, REMOVAL, NC, stride_ph, stride_vk, stride_vw, stride_ok, stride_sk,
          G: tl.constexpr, D: tl.constexpr, BC: tl.constexpr):
    kv = tl.program_id(0)
    ct = tl.program_id(1)
    i = ct * BC + tl.arange(0, BC)
    im = i < NC
    d = tl.arange(0, D)
    col = tl.load(COLS + i, mask=im, other=0)
    vc = tl.load(V + kv * stride_vk + col[:, None] * stride_vw + d[None, :], mask=im[:, None], other=0.0).to(tl.float32)
    displacement = tl.zeros((BC,), dtype=tl.float32)
    removal = tl.zeros((BC,), dtype=tl.float32)
    for h in tl.static_range(G):
        o = tl.load(O + kv * stride_ok + h * D + d)
        diff = vc - o[None, :]
        dist = tl.sqrt(tl.sum(diff * diff, axis=1))
        a = tl.load(P + (kv * G + h) * stride_ph + col, mask=im, other=0.0)
        displacement += dist
        removal += a / tl.maximum(1.0 - a, 1e-6) * dist
    tl.store(DISPLACEMENT + kv * stride_sk + i, displacement, mask=im)
    tl.store(REMOVAL + kv * stride_sk + i, removal, mask=im)


def supported(n_heads: int, n_kv: int, head_dim: int) -> bool:
    g = n_heads // n_kv
    return n_heads % n_kv == 0 and g <= GROUP_PAD and head_dim >= 16 and head_dim & (head_dim - 1) == 0


def removal_signals(p: torch.Tensor, values: torch.Tensor, cols: torch.Tensor,
                    n_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
    n_kv, width, head_dim = (int(x) for x in values.shape)
    if p.dtype != torch.float32 or p.stride(1) != 1 or values.stride(2) != 1 or int(p.shape[1]) != width:
        raise ValueError("fused Removal scores need float32 p with contiguous rows over the value buffer's width")
    g, n_cols = n_heads // n_kv, int(cols.numel())
    n_split = triton.cdiv(width, CHUNK)
    f32 = dict(dtype=torch.float32, device=p.device)
    o_part = torch.empty((n_kv, n_split, g, head_dim), **f32)
    displacement_p = torch.empty((n_kv, n_cols), **f32)
    removal_p = torch.empty((n_kv, n_cols), **f32)
    _o_partial[(n_kv, n_split)](
        p, values, o_part, width, p.stride(0), values.stride(0), values.stride(1), o_part.stride(0), o_part.stride(1),
        G=g, GP=GROUP_PAD, D=head_dim, CHUNK=CHUNK, BW=BLOCK_W)
    o = o_part.sum(dim=1)
    _dist[(n_kv, triton.cdiv(n_cols, BLOCK_C))](
        p, values, o, cols, displacement_p, removal_p, n_cols, p.stride(0), values.stride(0), values.stride(1),
        o.stride(0), displacement_p.stride(0), G=g, D=head_dim, BC=BLOCK_C)
    return displacement_p.sum(dim=0, keepdim=True) / n_heads, removal_p.sum(dim=0, keepdim=True) / n_heads
