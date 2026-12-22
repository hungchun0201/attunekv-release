from __future__ import annotations

import re
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
from transformers.cache_utils import DynamicCache

PerLayerKV = List[Tuple[torch.Tensor, torch.Tensor]]


def extract_kv(cache) -> PerLayerKV:
    if cache is None:
        return []
    if hasattr(cache, "layers"):
        out: PerLayerKV = []
        for layer in cache.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None or v is None:
                continue
            out.append((k, v))
        return out
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]


def to_cache(kv: PerLayerKV) -> DynamicCache:
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv):
        cache.update(k, v, layer_idx)
    return cache


def slice_kv(kv: PerLayerKV, start: int, end: int) -> PerLayerKV:
    if not 0 <= start <= end:
        raise ValueError(f"bad slice [{start}, {end})")
    return [(k[:, :, start:end, :].contiguous(), v[:, :, start:end, :].contiguous())
            for k, v in kv]


def gather_kv(kv: PerLayerKV, index: torch.Tensor) -> PerLayerKV:
    if index.dim() != 1:
        raise ValueError("index must be 1-D")
    return [(k.index_select(2, index.to(k.device)), v.index_select(2, index.to(v.device)))
            for k, v in kv]


def cat_kv(parts: Sequence[PerLayerKV]) -> PerLayerKV:
    parts = [p for p in parts if p and p[0][0].shape[2] > 0]
    if not parts:
        raise ValueError("nothing to concatenate")
    n_layers = len(parts[0])
    if any(len(p) != n_layers for p in parts):
        raise ValueError("inconsistent layer counts")
    return [(torch.cat([p[L][0] for p in parts], dim=2),
             torch.cat([p[L][1] for p in parts], dim=2)) for L in range(n_layers)]


def seq_len(kv: PerLayerKV) -> int:
    return int(kv[0][0].shape[2]) if kv else 0


def replace_positions(kv: PerLayerKV, src: PerLayerKV, positions: torch.Tensor,
                      src_positions: torch.Tensor) -> PerLayerKV:
    out: PerLayerKV = []
    for (k, v), (sk, sv) in zip(kv, src):
        k2, v2 = k.clone(), v.clone()
        k2[:, :, positions, :] = sk[:, :, src_positions, :].to(k2.dtype)
        v2[:, :, positions, :] = sv[:, :, src_positions, :].to(v2.dtype)
        out.append((k2, v2))
    return out


def rotary_fns(model) -> Tuple[Callable, Callable]:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    if hasattr(model.model, "rotary_emb"):
        return model.model.rotary_emb, apply_rotary_pos_emb
    return model.model.layers[0].self_attn.rotary_emb, apply_rotary_pos_emb


def shift_positions(kv: PerLayerKV, delta: int, model) -> PerLayerKV:
    rot, apply = rotary_fns(model)
    n = seq_len(kv)
    k0 = kv[0][0]
    delta_ids = torch.full((1, n), int(delta), dtype=torch.long, device=k0.device)
    cos, sin = rot(k0, delta_ids)
    dummy_q = torch.zeros(k0.shape[0], 1, n, k0.shape[3], dtype=k0.dtype, device=k0.device)
    return [(apply(dummy_q, k, cos.to(k.device), sin.to(k.device))[1], v) for k, v in kv]


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def render_chat(tok, system_prompt: str, user_prompt: str) -> str:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _find_ws_insensitive(text: str, message: str, near: int = 0) -> Optional[Tuple[int, int]]:
    parts = [re.escape(p) for p in re.split(r"\s+", message.strip()) if p]
    if not parts:
        return None
    pat = re.compile(r"\s*".join(parts))
    hits = [(m.start(), m.end()) for m in pat.finditer(text)]
    if not hits:
        return None
    return min(hits, key=lambda h: abs(h[0] - near))


def message_char_span(text: str, message: str, user_prompt: str,
                      char_span: Optional[Tuple[int, int]]) -> Tuple[int, int]:
    base = text.find(user_prompt)
    if base < 0:
        stripped = user_prompt.strip()
        lead = len(user_prompt) - len(user_prompt.lstrip())
        found = text.find(stripped) if stripped else -1
        if found < 0:
            raise ValueError("user_prompt not found verbatim in rendered chat text")
        base = found - lead
    if char_span is None:
        rel = user_prompt.find(message)
        if rel < 0:
            raise ValueError("message not found in user_prompt")
        char_span = (rel, rel + len(message))
    s, e = base + char_span[0], base + char_span[1]
    if _norm_ws(text[s:e]) != _norm_ws(message):
        loc = _find_ws_insensitive(text, message, near=s)
        if loc is None:
            raise ValueError("char_span does not cover the message text")
        s, e = loc
    return s, e


def splice_inputs(tok, bundle, senders) -> Tuple[torch.Tensor, List[Tuple[Tuple[int, int], Any]], str, List[str]]:
    text = render_chat(tok, bundle.system_prompt, bundle.user_prompt)
    items, unspliced = [], []
    for inp in bundle.inputs:
        if not inp.message.strip():
            continue
        src = senders.get(inp.sender_id)
        if src is None or int(src.gen_ids.numel()) == 0 or _norm_ws(src.text) != _norm_ws(inp.message):
            unspliced.append(inp.sender_id)
            continue
        s, e = message_char_span(text, inp.message, bundle.user_prompt, tuple(inp.char_span))
        items.append((s, e, inp, src.gen_ids))
    items.sort(key=lambda t: t[0])
    ids: List[int] = []
    located: List[Tuple[Tuple[int, int], Any]] = []
    cursor = 0
    for s, e, inp, gen in items:
        if s < cursor:
            raise ValueError("overlapping message spans in the receiver prompt")
        ids += tok(text[cursor:s], add_special_tokens=False).input_ids
        start = len(ids)
        ids += [int(x) for x in gen.tolist()]
        located.append(((start, len(ids)), inp))
        cursor = e
    ids += tok(text[cursor:], add_special_tokens=False).input_ids
    return torch.tensor([ids], dtype=torch.long), located, text, unspliced


@torch.no_grad()
def dense_prefill(model, ids: torch.Tensor) -> Tuple[PerLayerKV, torch.Tensor]:
    out = model(input_ids=ids.to(model.device), use_cache=True, return_dict=True, logits_to_keep=1)
    return extract_kv(out.past_key_values), out.logits[0, -1].float()


@torch.no_grad()
def forward_tokens(model, past: PerLayerKV, ids: torch.Tensor, first_pos: int, logits_rows: Optional[int] = None):
    ids = ids.to(model.device)
    pos = torch.arange(first_pos, first_pos + int(ids.shape[1]), device=model.device).unsqueeze(0)
    kw = {"logits_to_keep": int(logits_rows)} if logits_rows else {}
    out = model(input_ids=ids, past_key_values=to_cache(past), position_ids=pos, use_cache=True, return_dict=True, **kw)
    return out.logits[0].float(), extract_kv(out.past_key_values)


def load_model(model_name: str, device: str = "cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map=device,
                                                 attn_implementation="sdpa").eval()
    return model, tok
