from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from models import PerLayerKV, extract_kv, rotary_fns, shift_positions, slice_kv

ALIGN = 16


class Phases:

    def __init__(self):
        self.marks: List[Tuple[str, torch.cuda.Event]] = []
        self._start = torch.cuda.Event(enable_timing=True)
        self._start.record()

    def mark(self, name: str) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.marks.append((name, ev))

    def report(self) -> Dict[str, float]:
        torch.cuda.synchronize()
        out: Dict[str, float] = {}
        prev = self._start
        for name, ev in self.marks:
            out[name] = out.get(name, 0.0) + prev.elapsed_time(ev)
            prev = ev
        return out


PHASES: Optional[Phases] = None


def _mark(name: str) -> None:
    if PHASES is not None:
        PHASES.mark(name)


_ARENA: Dict[tuple, tuple] = {}
SCORE_IMPL = os.environ.get("TTFT_SCORE_IMPL", "eager")
SCORE_QK = os.environ.get("TTFT_SCORE_QK", "grouped")
THIN_IMPL = os.environ.get("TTFT_THIN_IMPL", "eager")
THIN_ATTN = os.environ.get("TTFT_THIN_ATTN", "expanded")
ARENA_STEP = 2048


def kv_buffers(n_layers: int, n_kv: int, width: int, head_dim: int, dtype, device):
    key = (n_layers, n_kv, head_dim, dtype, str(device))
    have = _ARENA.get(key)
    if have is None or have[0] < width:
        _ARENA.pop(key, None)
        full = -(-width // ARENA_STEP) * ARENA_STEP
        groups = [[torch.empty((1, n_kv, full, head_dim), dtype=dtype, device=device) for _ in range(n_layers)]
                  for _ in range(4)]
        have = _ARENA[key] = (full, *groups)
    keys, values, ckeys, cvalues = ([t[:, :, :width] for t in group] for group in have[1:])
    for t in keys + values:
        t.zero_()
    return keys, values, ckeys, cvalues


class ScatterCache:

    def __init__(self, keys: List[torch.Tensor], values: List[torch.Tensor]):
        self.keys, self.values = keys, values
        self.rows: Optional[torch.Tensor] = None

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.keys[layer_idx][:, :, self.rows] = key_states
        self.values[layer_idx][:, :, self.rows] = value_states
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0


def _span_positions(spans: Sequence[Tuple[int, int]], device) -> Tuple[torch.Tensor, torch.Tensor]:
    msg, gaps, prev = [], [], 0
    for s, e in spans:
        gaps.append(torch.arange(prev, s, device=device))
        msg.append(torch.arange(s, e, device=device))
        prev = e
    return torch.cat(msg), torch.cat(gaps)


class Receiver:

    def __init__(self, model, r_ids: torch.Tensor, spans: Sequence[Tuple[int, int]], msg_kvs: Sequence[PerLayerKV]):
        device = model.device
        self.model, self.spans = model, [(int(s), int(e)) for s, e in spans]
        self.ids = r_ids.to(device)
        self.total = int(r_ids.shape[1])
        self.last_end = self.spans[-1][1]
        self.width = -(-self.total // ALIGN) * ALIGN
        k0, _ = msg_kvs[0][0]
        keys, values, self.compact_keys, self.compact_values = kv_buffers(
            len(msg_kvs[0]), int(k0.shape[1]), self.width, int(k0.shape[3]), k0.dtype, device)
        self.cache = ScatterCache(keys, values)
        for (s, e), kv_local in zip(self.spans, msg_kvs):
            for layer, (k, v) in enumerate(shift_positions(kv_local, s, model)):
                self.cache.keys[layer][:, :, s:e] = k
                self.cache.values[layer][:, :, s:e] = v
        is_msg = torch.zeros(self.total, dtype=torch.bool, device=device)
        for s, e in self.spans:
            is_msg[s:e] = True
        self.is_msg = is_msg
        self.msg_pos, self.head_blank = _span_positions(self.spans, device)
        self.tail_pos = torch.arange(self.last_end, self.total, device=device)
        self.blank_pos = torch.cat([self.head_blank, self.tail_pos])
        self.sizes = [e - s for s, e in self.spans]
        _mark("splice")

    def embed(self, rows: torch.Tensor) -> torch.Tensor:
        return self.model.model.embed_tokens(self.ids[:, rows])

    def band(self) -> "LayerBand":
        return LayerBand(self.model, self.cache, self.width)


import os as _os

ATTN_BACKEND = _os.environ.get("TTFT_ATTN", "sdpa")
FLEX_MIN_ROWS = int(_os.environ.get("TTFT_FLEX_MIN_ROWS", "512"))
_FLEX: Dict[str, object] = {}


def _flex_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout: float = 0.0, **kwargs):
    from torch.nn.attention.flex_attention import flex_attention
    fn = _FLEX.get("fn")
    if fn is None:
        fn = _FLEX["fn"] = torch.compile(flex_attention, dynamic=True)
    out = fn(query, key, value, block_mask=attention_mask, scale=scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


def rows_device_is_cuda(model) -> bool:
    return getattr(model, "device", torch.device("cpu")).type == "cuda"


def _register_flex() -> None:
    if _FLEX.get("registered"):
        return
    from transformers import AttentionInterface
    AttentionInterface.register("banded_flex", _flex_attention_forward)
    _FLEX["registered"] = True


def _thin_pre(hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, w_in: torch.Tensor, eps: float, w_q: torch.Tensor,
              w_k: torch.Tensor, w_v: torch.Tensor, n_heads: int, n_kv: int, head_dim: int):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    h = _rms_norm(hidden, w_in, eps)
    n_rows = int(h.shape[1])
    q = F.linear(h, w_q).view(1, n_rows, n_heads, head_dim).transpose(1, 2)
    k = F.linear(h, w_k).view(1, n_rows, n_kv, head_dim).transpose(1, 2)
    v = F.linear(h, w_v).view(1, n_rows, n_kv, head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def _thin_post(hidden: torch.Tensor, q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, mask: torch.Tensor,
               w_o: torch.Tensor, w_post: torch.Tensor, eps: float, w_gate: torch.Tensor, w_up: torch.Tensor,
               w_down: torch.Tensor, n_heads: int, n_kv: int, head_dim: int) -> torch.Tensor:
    from transformers.models.llama.modeling_llama import repeat_kv
    g = n_heads // n_kv
    n_rows = int(q.shape[2])
    if THIN_ATTN == "cudnn_gqa" and q.is_cuda and not _CUDNN_GQA_FAILED:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        W = int(k_buf.shape[-2]); base_k = k_buf._base if k_buf._base is not None else k_buf; base_v = v_buf._base if v_buf._base is not None else v_buf
        Wp = int(base_k.shape[-2])
        Rp = -(-n_rows // THIN_ROW_BUCKET) * THIN_ROW_BUCKET
        mp = _padded_mask(mask, n_rows, W, Rp, Wp)
        qp = q if Rp == n_rows else torch.cat([q, q.new_zeros((1, q.shape[1], Rp - n_rows, head_dim))], dim=2)
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                a = F.scaled_dot_product_attention(qp, base_k[:, :, :Wp], base_v[:, :, :Wp], attn_mask=mp, dropout_p=0.0,
                                                   scale=head_dim ** -0.5, is_causal=False, enable_gqa=True)
            a = a[:, :, :n_rows]
        except RuntimeError as e:
            _CUDNN_GQA_FAILED.append(str(e)[:200]); print(f"[banded] cuDNN GQA attention unavailable, falling back to expanded: {str(e)[:120]}", flush=True)
            a = None
        if a is not None:
            a = a.transpose(1, 2).contiguous().reshape(1, n_rows, -1).contiguous()
            hidden = hidden + F.linear(a, w_o)
            h = _rms_norm(hidden, w_post, eps)
            return hidden + F.linear(F.silu(F.linear(h, w_gate)) * F.linear(h, w_up), w_down)
    if True:
        a = F.scaled_dot_product_attention(q, repeat_kv(k_buf, g), repeat_kv(v_buf, g), attn_mask=mask[:, :, :, :k_buf.shape[-2]],
                                           dropout_p=0.0, scale=head_dim ** -0.5, is_causal=False)
    a = a.transpose(1, 2).contiguous().reshape(1, n_rows, -1).contiguous()
    hidden = hidden + F.linear(a, w_o)
    h = _rms_norm(hidden, w_post, eps)
    return hidden + F.linear(F.silu(F.linear(h, w_gate)) * F.linear(h, w_up), w_down)


_COMPILED_THIN = None
_CUDNN_GQA_FAILED: list = []
THIN_ROW_BUCKET = int(os.environ.get("TTFT_THIN_ROW_BUCKET", "64"))
_PADDED_MASKS: dict = {}


def _padded_mask(mask: torch.Tensor, n_rows: int, W: int, Rp: int, Wp: int) -> torch.Tensor:
    key = (mask.data_ptr(), n_rows, W, Rp, Wp)
    hit = _PADDED_MASKS.get(key)
    if hit is not None:
        return hit
    if Rp == n_rows and Wp == W:
        out = mask
    else:
        out = torch.full((1, 1, Rp, Wp), torch.finfo(mask.dtype).min, dtype=mask.dtype, device=mask.device)
        out[:, :, :n_rows, :W] = mask[:, :, :, :W]
        if Rp > n_rows:
            out[:, :, n_rows:, :] = 0
    _PADDED_MASKS.clear(); _PADDED_MASKS[key] = out
    return out


def _thin_layer(layer, hidden, mask, pos_emb, rows, k_buf, v_buf):
    global _COMPILED_THIN
    attn, mlp = layer.self_attn, layer.mlp
    nh, nkv, hd = int(attn.config.num_attention_heads), int(attn.config.num_key_value_heads), int(attn.head_dim)
    eps = float(layer.input_layernorm.variance_epsilon)
    pre_args = (hidden, pos_emb[0].contiguous(), pos_emb[1].contiguous(), layer.input_layernorm.weight, eps,
                attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, nh, nkv, hd)
    if THIN_IMPL == "lean":
        pre, post = _thin_pre, _thin_post
    elif THIN_IMPL == "compiled":
        if _COMPILED_THIN is None:
            import torch._dynamo
            import torch._inductor.config as _ic
            _ic.emulate_precision_casts = True
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
            _COMPILED_THIN = (torch.compile(_thin_pre, dynamic=True, fullgraph=False), torch.compile(_thin_post, dynamic=True, fullgraph=False))
        pre, post = _COMPILED_THIN
    else:
        raise ValueError(f"TTFT_THIN_IMPL must be eager, lean or compiled, not {THIN_IMPL!r}")
    q, k, v = pre(*pre_args)
    k_buf[:, :, rows] = k
    v_buf[:, :, rows] = v
    return post(hidden, q, k_buf, v_buf, mask, attn.o_proj.weight, layer.post_attention_layernorm.weight, eps,
                mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight, nh, nkv, hd)


class LayerBand:

    def __init__(self, model, cache: ScatterCache, width: int):
        self.model, self.cache, self.width = model, cache, width
        self.rotary = rotary_fns(model)[0]
        self.block_cols: Optional[torch.Tensor] = None
        self.block_from: Optional[int] = None
        self.flex = ATTN_BACKEND == "flex" and rows_device_is_cuda(model)
        if self.flex:
            _register_flex()

    def set_rows(self, rows: torch.Tensor, hidden: torch.Tensor) -> None:
        self.rows, self.hidden = rows, hidden
        use_flex = self.flex and int(rows.numel()) >= FLEX_MIN_ROWS
        if self.flex:
            self.model.config._attn_implementation = "banded_flex" if use_flex else "sdpa"
        if use_flex:
            from torch.nn.attention.flex_attention import create_block_mask
            blocked_cols, block_from = self.block_cols, self.block_from

            def mask_mod(b, h, q_idx, kv_idx):
                q_pos = rows[q_idx]
                ok = kv_idx <= q_pos
                if blocked_cols is not None:
                    ok = ok & ~((q_pos >= block_from) & blocked_cols[kv_idx])
                return ok
            self.mask = create_block_mask(mask_mod, None, None, int(rows.numel()), self.width, device=rows.device,
                                          _compile=False)
        else:
            cols = torch.arange(self.width, device=rows.device)
            blocked = cols.unsqueeze(0) > rows.unsqueeze(1)
            if self.block_cols is not None:
                blocked |= (rows >= self.block_from).unsqueeze(1) & self.block_cols.unsqueeze(0)
            mask = torch.zeros(blocked.shape, dtype=hidden.dtype, device=rows.device)
            self.mask = mask.masked_fill_(blocked, torch.finfo(hidden.dtype).min).view(1, 1, *blocked.shape)
        self.pos_emb = self.rotary(hidden, rows.unsqueeze(0))

    def keep(self, index: torch.Tensor) -> None:
        self.set_rows(self.rows[index], self.hidden[:, index])

    def add(self, rows: torch.Tensor, hidden: torch.Tensor) -> None:
        order = torch.argsort(torch.cat([self.rows, rows]))
        self.set_rows(torch.cat([self.rows, rows])[order], torch.cat([self.hidden, hidden], dim=1)[:, order])

    def run(self, layer_idx: int) -> None:
        self.cache.rows = self.rows
        if THIN_IMPL != "eager" and self.model.config._attn_implementation == "sdpa" and self.mask.dtype != torch.bool:
            self.hidden = _thin_layer(self.model.model.layers[layer_idx], self.hidden, self.mask, self.pos_emb, self.rows,
                                      self.cache.keys[layer_idx], self.cache.values[layer_idx])
            return
        out = self.model.model.layers[layer_idx](
            self.hidden, attention_mask=self.mask, position_ids=self.rows.unsqueeze(0), past_key_values=self.cache,
            use_cache=True, cache_position=self.rows, position_embeddings=self.pos_emb)
        self.hidden = out[0] if isinstance(out, (tuple, list)) else out

    def last_logits(self) -> torch.Tensor:
        if self.flex:
            self.model.config._attn_implementation = "sdpa"
        return self.model.lm_head(self.model.model.norm(self.hidden[:, -1:]))[0, -1].float()


def _full_pass(rc: Receiver, rows: torch.Tensor, phase: str = "forward") -> torch.Tensor:
    band = rc.band()
    band.set_rows(rows, rc.embed(rows))
    for layer in range(rc.model.config.num_hidden_layers):
        band.run(layer)
    logits = band.last_logits()
    _mark(phase)
    return logits


@torch.no_grad()
def reuse_floor_receiver(rc: Receiver) -> Tuple[torch.Tensor, Dict]:
    logits = _full_pass(rc, torch.cat([rc.head_blank, rc.tail_pos]))
    n = int(rc.msg_pos.numel())
    return logits, {"n_msg": n, "n_recomputed": 0, "n_retained": n, "passes": 1, "cache_rows_after": rc.total}


def dense_masked_receiver(rc: Receiver) -> Tuple[torch.Tensor, Dict]:
    rows = torch.arange(rc.total, device=rc.ids.device)
    return _full_pass(rc, rows), {"n_msg": int(rc.msg_pos.numel()), "n_recomputed": int(rc.msg_pos.numel()), "passes": 1}


def _normalise(s: torch.Tensor, n: int) -> torch.Tensor:
    total = s.sum()
    return torch.where(total > 0, s / total, torch.full_like(s, 1.0 / n))


def attunekv_select(score: torch.Tensor, sizes: Sequence[int], *, b: float = 0.10, rho: Optional[float] = 0.50,
                    retention_score: Optional[torch.Tensor] = None,
                    as_mask: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    s = score.float().clamp(min=0)
    n = int(s.numel())
    if n != sum(sizes):
        raise ValueError("score length does not match message sizes")
    p = _normalise(s, n)
    r_idx = torch.argsort(p, descending=True)[:min(n, int(math.ceil(b * n)))] if b > 0 else \
        torch.empty(0, dtype=torch.long, device=s.device)
    if rho is None:
        keep = torch.ones(n, dtype=torch.bool, device=s.device)
    else:
        sr = (retention_score if retention_score is not None else score).float().clamp(min=0).to(s.device)
        pr = _normalise(sr, n)
        keep = torch.zeros(n, dtype=torch.bool, device=s.device)
        keep[torch.argsort(pr, descending=True)[:min(n, int(math.ceil(rho * n)))]] = True
        keep[r_idx] = True
    return r_idx.sort().values, (keep if as_mask else torch.nonzero(keep).flatten())


def _attention_mass(layer, q_hidden: torch.Tensor, pos_emb, keys: torch.Tensor, past: int, cols: torch.Tensor,
                    values: Optional[torch.Tensor] = None):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    attn = layer.self_attn
    n_rows = int(q_hidden.shape[1])
    n_heads, head_dim = attn.config.num_attention_heads, attn.head_dim
    q = attn.q_proj(layer.input_layernorm(q_hidden)).view(1, n_rows, n_heads, head_dim).transpose(1, 2)
    cos, sin = pos_emb
    q, _ = apply_rotary_pos_emb(q, torch.zeros(1, 1, n_rows, head_dim, dtype=q.dtype, device=q.device), cos, sin)
    k = repeat_kv(keys, n_heads // keys.shape[1])
    logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
    logits[:, :, :, past:] += torch.triu(torch.full((n_rows, n_rows), float("-inf"), device=q.device), diagonal=1)
    p = torch.softmax(logits.float(), dim=-1)
    mass = p[0, :, :, cols].mean(dim=0)
    if values is None:
        return mass, None, None
    displacement, removal = _retention_signals(p[0], values, cols, n_heads)
    return mass, displacement, removal


RETENTION_KERNEL = os.environ.get("TTFT_RETENTION_KERNEL", "fused")
_FUSED: Dict[str, object] = {}


def _fused_kernels():
    if "module" not in _FUSED:
        try:
            from methods import fused_removal
        except ImportError:
            fused_removal = None
        _FUSED["module"] = fused_removal
    return _FUSED["module"]


def _fused_applies(n_rows: int, values: torch.Tensor, n_heads: int) -> bool:
    if RETENTION_KERNEL != "fused" or n_rows != 1 or not values.is_cuda:
        return False
    kernels = _fused_kernels()
    return kernels is not None and kernels.supported(n_heads, int(values.shape[1]), int(values.shape[3]))


def _retention_signals(p: torch.Tensor, values: torch.Tensor, cols: torch.Tensor, n_heads: int):
    if _fused_applies(int(p.shape[1]), values, n_heads):
        return _fused_kernels().removal_signals(p[:, 0], values[0], cols, n_heads)
    return _removal_signals(p, values, cols, n_heads)


def _removal_signals(p: torch.Tensor, values: torch.Tensor, cols: torch.Tensor, n_heads: int):
    n_rows, n_cols = int(p.shape[1]), int(cols.numel())
    n_kv = int(values.shape[1])
    g = n_heads // n_kv
    if RETENTION_KERNEL == "reference":
        from transformers.models.llama.modeling_llama import repeat_kv
        v_full = repeat_kv(values, g)[0].float()
        o = torch.matmul(p, v_full)
        dist = (v_full[:, cols].unsqueeze(1) - o.unsqueeze(2)).norm(dim=-1)
    else:
        v = values[0].float()
        o_g = torch.matmul(p.reshape(n_kv, g * n_rows, -1), v)
        v_c = v[:, cols]
        d2 = (v_c.pow(2).sum(-1).unsqueeze(2) - 2.0 * torch.matmul(v_c, o_g.transpose(1, 2))
              + o_g.pow(2).sum(-1).unsqueeze(1))
        dist = d2.clamp_min(0.0).sqrt().permute(0, 2, 1).reshape(n_heads, n_rows, n_cols)
    ai = p[:, :, cols]
    return dist.mean(dim=0), (ai / (1.0 - ai).clamp_min(1e-6) * dist).mean(dim=0)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(dt)


def _score_probs(q_hidden: torch.Tensor, w_norm: torch.Tensor, eps: float, w_q: torch.Tensor, cos: torch.Tensor,
                 sin: torch.Tensor, keys: torch.Tensor, cols: torch.Tensor, n_heads: int, head_dim: int):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    n_rows = int(q_hidden.shape[1])
    n_kv = int(keys.shape[1])
    g = n_heads // n_kv
    q = F.linear(_rms_norm(q_hidden, w_norm, eps), w_q).view(1, n_rows, n_heads, head_dim).transpose(1, 2)
    q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
    if SCORE_QK == "expanded":
        from transformers.models.llama.modeling_llama import repeat_kv
        logits = torch.matmul(q, repeat_kv(keys, g).transpose(-1, -2))[0] / math.sqrt(head_dim)
    else:
        logits = torch.matmul(q[0].reshape(n_kv, g * n_rows, head_dim), keys[0].transpose(-1, -2)) / math.sqrt(head_dim)
        logits = logits.view(n_heads, n_rows, -1)
    p = torch.softmax(logits.float(), dim=-1)
    return p[:, :, cols].mean(dim=0), p


def _score_lean(q_hidden: torch.Tensor, w_norm: torch.Tensor, eps: float, w_q: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor, keys: torch.Tensor, values: Optional[torch.Tensor], cols: torch.Tensor,
                n_heads: int, head_dim: int):
    mass, p = _score_probs(q_hidden, w_norm, eps, w_q, cos, sin, keys, cols, n_heads, head_dim)
    if values is None:
        return mass, None, None
    displacement, removal = _removal_signals(p, values, cols, n_heads)
    return mass, displacement, removal


_COMPILED_SCORE = None
_COMPILED_PROBS = None


def _compile(fn):
    import torch._dynamo
    import torch._inductor.config as _ic
    _ic.emulate_precision_casts = True
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    return torch.compile(fn, dynamic=True, fullgraph=False)


def _score_fused(args: tuple):
    global _COMPILED_PROBS
    q_hidden, w_norm, eps, w_q, cos, sin, keys, values, cols, n_heads, head_dim = args
    fn = _score_probs
    if SCORE_IMPL == "compiled":
        if _COMPILED_PROBS is None:
            _COMPILED_PROBS = _compile(_score_probs)
        fn = _COMPILED_PROBS
    mass, p = fn(q_hidden, w_norm, eps, w_q, cos, sin, keys, cols, n_heads, head_dim)
    displacement, removal = _fused_kernels().removal_signals(p[:, 0], values[0], cols, n_heads)
    return mass, displacement, removal


def _score_layer(layer, q_hidden, pos_emb, keys, past: int, cols, values):
    global _COMPILED_SCORE
    if SCORE_IMPL == "eager" or int(q_hidden.shape[1]) != 1:
        return _attention_mass(layer, q_hidden, pos_emb, keys, past, cols, values)
    attn = layer.self_attn
    args = (q_hidden, layer.input_layernorm.weight, float(layer.input_layernorm.variance_epsilon), attn.q_proj.weight,
            pos_emb[0].contiguous(), pos_emb[1].contiguous(), keys, values, cols, int(attn.config.num_attention_heads),
            int(attn.head_dim))
    if SCORE_IMPL not in ("lean", "compiled"):
        raise ValueError(f"TTFT_SCORE_IMPL must be eager, lean or compiled, not {SCORE_IMPL!r}")
    if values is not None and _fused_applies(1, values, int(attn.config.num_attention_heads)):
        return _score_fused(args)
    if SCORE_IMPL == "lean":
        return _score_lean(*args)
    if _COMPILED_SCORE is None:
        _COMPILED_SCORE = _compile(_score_lean)
    return _COMPILED_SCORE(*args)


@torch.no_grad()
def attunekv_receiver(rc: Receiver, *, probe_rows: int = 1, b: float = 0.10, rho: Optional[float] = 0.50,
                      retention: bool = True) -> Tuple[torch.Tensor, Dict]:
    n_layers = rc.model.config.num_hidden_layers
    last_end = rc.last_end
    m = min(int(probe_rows), rc.total - last_end)
    probe = rc.tail_pos[:m]
    band = rc.band()
    first = torch.cat([rc.head_blank, probe])
    band.set_rows(first, rc.embed(first))
    n = int(rc.msg_pos.numel())
    acc = torch.zeros(m, n, device=rc.ids.device, dtype=torch.float32)
    acc_removal = torch.zeros_like(acc)
    want_removal = retention and rho is not None
    for layer in range(n_layers):
        q_hidden = band.hidden[:, -m:]
        band.run(layer)
        _mark("pass1_forward")
        mass, _, removal = _score_layer(rc.model.model.layers[layer], q_hidden,
                                         (band.pos_emb[0][:, -m:], band.pos_emb[1][:, -m:]),
                                         rc.cache.keys[layer][:, :, :last_end + m], last_end, rc.msg_pos,
                                         rc.cache.values[layer][:, :, :last_end + m] if want_removal else None)
        acc += mass
        if want_removal:
            acc_removal += removal
        _mark("pass1_score")
    score = (acc / n_layers).mean(dim=0)
    ret_score = (acc_removal / n_layers).mean(dim=0) if want_removal else None
    r_idx, u_mask = attunekv_select(score, rc.sizes, b=b, rho=rho if retention else None, retention_score=ret_score,
                                    as_mask=True)
    discarded = torch.zeros(rc.width, dtype=torch.bool, device=rc.ids.device)
    discarded[rc.msg_pos] = ~u_mask
    band = rc.band()
    if retention:
        band.block_cols, band.block_from = discarded, last_end
    rows = torch.cat([rc.msg_pos[r_idx], rc.tail_pos])
    band.set_rows(rows, rc.embed(rows))
    _mark("select")
    for layer in range(n_layers):
        band.run(layer)
    logits = band.last_logits()
    _mark("pass2_forward")
    u_idx = torch.nonzero(u_mask).flatten()
    compacted = None
    keep_pos = torch.arange(rc.total, device=rc.ids.device)
    if retention:
        keep_pos = torch.nonzero(~discarded[:rc.total]).flatten()
        n_keep = int(keep_pos.numel())
        compacted = []
        for L, (k, v) in enumerate(zip(rc.cache.keys, rc.cache.values)):
            ck, cv = rc.compact_keys[L][:, :, :n_keep], rc.compact_values[L][:, :, :n_keep]
            torch.index_select(k, 2, keep_pos, out=ck)
            torch.index_select(v, 2, keep_pos, out=cv)
            compacted.append((ck, cv))
        _mark("compact")
    return logits, {"n_msg": n, "n_recomputed": int(r_idx.numel()), "n_retained": int(u_idx.numel()),
                    "retention": retention, "probe_rows": m, "passes": 2, "cache_rows_after": int(keep_pos.numel()),
                    "score": score, "retention_score": ret_score, "R": r_idx, "U": u_idx, "compacted": compacted}


@torch.no_grad()
def sender_forward(model, prompt_ids: torch.Tensor, msg_ids: torch.Tensor) -> PerLayerKV:
    p, n = int(prompt_ids.shape[1]), int(msg_ids.shape[1])
    ids = torch.cat([prompt_ids, msg_ids], dim=1).to(model.device)
    out = model(input_ids=ids, use_cache=True, return_dict=True, logits_to_keep=1)
    return shift_positions(slice_kv(extract_kv(out.past_key_values), p, p + n), -p, model)
