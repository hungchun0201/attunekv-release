from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from models import PerLayerKV, cat_kv, extract_kv, forward_tokens, gather_kv, replace_positions, rotary_fns, seq_len, shift_positions, slice_kv, to_cache

def _gather_mask_logical(logical: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype, device):
    k, P = int(positions.numel()), int(logical.numel())
    neg = torch.finfo(dtype).min
    is_selected = torch.isin(logical, positions)
    allow_past = (logical.unsqueeze(0) < positions.unsqueeze(1)) & (~is_selected).unsqueeze(0)
    allow_new = torch.tril(torch.ones(k, k, dtype=torch.bool, device=device))
    allow = torch.cat([allow_past, allow_new], dim=1)
    mask = torch.zeros(k, P + k, dtype=dtype, device=device)
    mask[~allow] = neg
    return mask.view(1, 1, k, P + k), int(allow.sum())


@torch.no_grad()
def gather_recompute(model, past: PerLayerKV, logical: torch.Tensor, rec_abs: torch.Tensor, rec_ids):
    device = model.device
    logical = logical.to(device); rec_abs = rec_abs.to(device)
    P = seq_len(past)
    if int(logical.numel()) != P:
        raise ValueError("logical positions must match the cache length")
    if rec_abs.numel() == 0:
        return [(k.clone(), v.clone()) for k, v in past], 0
    phys = torch.searchsorted(logical, rec_abs)
    if int(phys.max()) >= P or not torch.equal(logical[phys], rec_abs):
        raise ValueError("every recomputed position must be present in the cache: R must be a subset of U")
    mask, visible = _gather_mask_logical(logical, rec_abs, model.dtype, device)
    out = model(input_ids=rec_ids.to(device), past_key_values=to_cache(past), position_ids=rec_abs.unsqueeze(0),
                attention_mask=mask, use_cache=True, return_dict=True)
    new_kv = extract_kv(out.past_key_values)
    k = int(rec_abs.numel())
    src_pos = torch.arange(P, P + k, device=device)
    return slice_kv(replace_positions(new_kv, new_kv, phys, src_pos), 0, P), visible


REMOVAL_ROW_CHUNK = 8


@torch.no_grad()
def row_attention(model, past: PerLayerKV, query_ids: torch.Tensor, first_pos: int,
                  target: Tuple[int, int], layers: Optional[Sequence[int]] = None,
                  removal_scores: bool = False) -> Tuple[torch.Tensor, Dict]:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    device = model.device
    cfg = model.config
    n_layers, n_heads, n_kv = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    sel = list(range(n_layers)) if layers is None else [int(L) for L in layers]
    past_len = seq_len(past)
    q_len = int(query_ids.shape[1])
    a, b = target
    if not (0 <= a < b <= past_len + q_len):
        raise ValueError("target out of range")

    pos = torch.arange(first_pos, first_pos + q_len, device=device).unsqueeze(0)
    out = model(input_ids=query_ids.to(device), past_key_values=to_cache(past), position_ids=pos,
                use_cache=True, output_hidden_states=True, return_dict=True)
    hs, post = out.hidden_states, out.past_key_values
    rot, _ = rotary_fns(model)
    cos, sin = rot(hs[0], pos)
    layers_kv = post.layers if hasattr(post, "layers") else None
    acc = torch.zeros(q_len, b - a, device=device, dtype=torch.float32)
    acc_displacement = torch.zeros_like(acc) if removal_scores else None
    acc_removal = torch.zeros_like(acc) if removal_scores else None
    for L in sel:
        layer = model.model.layers[L]
        q = layer.self_attn.q_proj(layer.input_layernorm(hs[L]))
        q = q.view(1, q_len, n_heads, head_dim).transpose(1, 2)
        dummy = torch.zeros(1, 1, q_len, head_dim, dtype=q.dtype, device=device)
        q, _ = apply_rotary_pos_emb(q, dummy, cos, sin)
        k_full = layers_kv[L].keys if layers_kv is not None else post[L][0]
        k_full = repeat_kv(k_full, n_heads // n_kv)
        logits = torch.matmul(q, k_full.transpose(-1, -2)) / math.sqrt(head_dim)
        mask = torch.triu(torch.full((q_len, q_len), float("-inf"), device=device), diagonal=1)
        logits[:, :, :, past_len:] += mask
        p = torch.softmax(logits.float(), dim=-1)
        acc += p[0, :, :, a:b].mean(dim=0)
        if removal_scores:
            v_full = layers_kv[L].values if layers_kv is not None else post[L][1]
            v_full = repeat_kv(v_full, n_heads // n_kv)[0].float()
            o = torch.matmul(p[0], v_full)
            v_t = v_full[:, a:b].unsqueeze(1)
            for q0 in range(0, q_len, REMOVAL_ROW_CHUNK):
                q1 = min(q_len, q0 + REMOVAL_ROW_CHUNK)
                dist = (v_t - o[:, q0:q1].unsqueeze(2)).norm(dim=-1)
                ai = p[0, :, q0:q1, a:b]
                acc_displacement[q0:q1] += dist.mean(dim=0)
                acc_removal[q0:q1] += (ai / (1.0 - ai).clamp_min(1e-6) * dist).mean(dim=0)
    diag = {"query_rows_forwarded": q_len, "past_len": int(past_len),
            "key_columns_full_row": int(past_len + q_len), "target_columns": int(b - a), "layers_scored": len(sel)}
    if removal_scores:
        diag["displacement"] = (acc_displacement / len(sel)).cpu()
        diag["removal"] = (acc_removal / len(sel)).cpu()
    return (acc / len(sel)).cpu(), diag


@torch.no_grad()
def suffix_row_scores(model, medge, spliced: PerLayerKV, layers: Optional[Sequence[int]] = None,
                      removal_scores: bool = False):
    rng = (medge.first_start, medge.last_end)
    rows, diag = row_attention(model, spliced, medge.tail_ids, medge.last_end, rng, layers, removal_scores)
    rel = (medge.union_positions() - medge.first_start).to(rows.device)
    diag["suffix_tokens_forwarded"] = int(medge.tail_ids.shape[1])
    for key in ("displacement", "removal"):
        if key in diag:
            diag[key] = diag[key][:, rel]
    return rows[:, rel], diag


@torch.no_grad()
def probe1_scores(model, medge, spliced: PerLayerKV, layers: Optional[Sequence[int]] = None,
                  removal_scores: bool = False):
    probe_ids = medge.tail_ids[:, :1]
    if int(probe_ids.numel()) == 0:
        raise ValueError("empty receiver suffix: no probe token available")
    rng = (medge.first_start, medge.last_end)
    rows, diag = row_attention(model, spliced, probe_ids, medge.last_end, rng, layers, removal_scores)
    rel = (medge.union_positions() - medge.first_start).to(rows.device)
    diag["suffix_tokens_forwarded"] = 1
    diag["probe_token_id"] = int(probe_ids[0, 0])
    for key in ("displacement", "removal"):
        if key in diag:
            diag[key] = diag[key][:, rel].mean(dim=0)
    return rows[:, rel], diag


@dataclass(frozen=True)
class MultiEdge:
    receiver_ids: torch.Tensor
    spans: Tuple[Tuple[int, int], ...]
    state_kv: PerLayerKV
    msg_kv_local: Tuple[PerLayerKV, ...]

    @property
    def sizes(self) -> Tuple[int, ...]:
        return tuple(e - s for s, e in self.spans)

    @property
    def n_msg(self) -> int:
        return sum(self.sizes)

    @property
    def last_end(self) -> int:
        return self.spans[-1][1]

    @property
    def first_start(self) -> int:
        return self.spans[0][0]

    @property
    def tail_ids(self) -> torch.Tensor:
        return self.receiver_ids[:, self.last_end:]

    def union_positions(self, device=None) -> torch.Tensor:
        out = torch.cat([torch.arange(s, e) for s, e in self.spans])
        return out.to(device) if device is not None else out


def spliced_upto_last(medge: MultiEdge, model) -> PerLayerKV:
    parts, cursor = [], 0
    for (s, e), kv_local in zip(medge.spans, medge.msg_kv_local):
        if s > cursor:
            parts.append(slice_kv(medge.state_kv, cursor, s))
        parts.append(shift_positions(kv_local, s, model))
        cursor = e
    return cat_kv(parts)


def _normalised(score: torch.Tensor, n: int) -> torch.Tensor:
    s = score.float().cpu().clamp(min=0)
    if int(s.numel()) != n:
        raise ValueError("score length does not match the number of message positions")
    return s / s.sum() if float(s.sum()) > 0 else torch.full((n,), 1.0 / n)


def select(score: torch.Tensor, sizes: Sequence[int], *, b: float, rho: Optional[float] = None,
           retention_score: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    n = int(sum(sizes))
    p = _normalised(score, n)
    order = torch.argsort(p, descending=True)
    R = order[:min(n, int(math.ceil(b * n)))] if b > 0 else torch.empty(0, dtype=torch.long)
    if rho is None:
        U = torch.arange(n)
    else:
        pr = _normalised(retention_score if retention_score is not None else score, n)
        keep = torch.zeros(n, dtype=torch.bool)
        keep[torch.argsort(pr, descending=True)[:min(n, int(math.ceil(rho * n)))]] = True
        keep[R] = True
        U = torch.nonzero(keep).flatten()
    return {"R": R.sort().values, "U": U, "n": n}


def kv_bytes_per_token(model) -> int:
    c = model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return int(c.num_hidden_layers * 2 * c.num_key_value_heads * head_dim * 2)


@torch.no_grad()
def execute_gather(model, medge: MultiEdge, R: torch.Tensor, U: torch.Tensor) -> Dict[str, Any]:
    union = medge.union_positions()
    R, U = R.to(torch.long), U.to(torch.long)
    keep = torch.ones(medge.last_end, dtype=torch.bool)
    keep[union] = False
    keep[union[U]] = True
    keep_pos = torch.nonzero(keep).flatten()
    rec_abs = union[R].sort().values if R.numel() else torch.empty(0, dtype=torch.long)
    rec_ids = medge.receiver_ids[:, rec_abs.to(medge.receiver_ids.device)] if rec_abs.numel() else None
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    spliced = spliced_upto_last(medge, model)
    sync(); t0 = time.perf_counter()
    past, visible = gather_recompute(model, spliced, torch.arange(medge.last_end), rec_abs, rec_ids)
    sync(); t1 = time.perf_counter()
    past = gather_kv(past, keep_pos.to(model.device))
    sync(); t2 = time.perf_counter()
    logits, kv_final = forward_tokens(model, past, medge.tail_ids, medge.last_end)
    sync(); t3 = time.perf_counter()
    return {"kv_final": kv_final, "logits_last": logits[-1], "rec_visible_cols": int(visible),
            "msg_cache_bytes": int(U.numel()) * kv_bytes_per_token(model),
            "cache_rows": int(keep_pos.numel()) + int(medge.tail_ids.shape[1]),
            "recompute_ms": round((t1 - t0) * 1000, 1), "compact_ms": round((t2 - t1) * 1000, 1),
            "suffix_ms": round((t3 - t2) * 1000, 1)}
