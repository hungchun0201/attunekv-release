from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import data as ds
from agents import DECISION_ID, SenderMessage, assign_roles, build_agent_prompt, build_ci_round2_prompt, build_decision_prompt, describe
from methods.attunekv import MultiEdge, execute_gather, kv_bytes_per_token, probe1_scores, select, spliced_upto_last, suffix_row_scores
from models import PerLayerKV, cat_kv, dense_prefill, extract_kv, forward_tokens, gather_kv, seq_len, shift_positions, slice_kv, splice_inputs, to_cache
from prompts import get_prompt_set

_STEP_T0 = None
_LAST_TTFT = None


@dataclass(frozen=True)
class Arm:
    name: str
    reuse: bool = True
    b: float = 0.0
    rho: Optional[float] = None
    query: str = "probe1"
    recompute: bool = True
    dense_first: bool = False


ARMS = {
    "dense": dict(reuse=False),
    "direct_reuse": dict(),
    "attunekv": dict(b=0.10, rho=0.50),
    "recompute_only": dict(b=0.10),
    "retention_only": dict(b=0.10, rho=0.50, recompute=False),
    "dense_retention": dict(b=0.10, rho=0.50, dense_first=True),
}


def parse_arm(spec: str) -> Arm:
    spec = spec.strip()
    name, _, params = spec.partition("@")
    if name not in ARMS:
        raise ValueError(f"unknown arm {name!r}; one of {', '.join(ARMS)}")
    kw = dict(ARMS[name])
    if params and name in ("dense", "direct_reuse"):
        raise ValueError(f"{name} takes no parameters: {spec!r}")
    for item in filter(None, params.split(",")):
        key, _, value = item.partition("=")
        if key == "b":
            kw["b"] = float(value)
        elif key == "rho":
            kw["rho"] = float(value)
        elif key == "query":
            kw["query"] = value
        else:
            raise ValueError(f"unknown parameter {key!r} in {spec!r}")
    arm = Arm(spec, **kw)
    if not 0.0 <= arm.b <= 1.0 or (arm.rho is not None and not 0.0 < arm.rho <= 1.0):
        raise ValueError(f"b must be in [0, 1] and rho in (0, 1]: {spec!r}")
    if arm.query not in ("probe1", "tail_all"):
        raise ValueError(f"query must be probe1 or tail_all: {spec!r}")
    return arm


@dataclass
class AgentOut:
    text: str
    gen_ids: torch.Tensor
    kv_local: PerLayerKV
    prompt_ids: torch.Tensor
    n_prompt: int
    n_gen: int
    gen_s: float
    reuse: Dict[str, Any] = field(default_factory=dict)


def _eos_ids(tok) -> Tuple[int, ...]:
    raw = tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id]
    extra = [tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|im_end|>") if t in tok.get_vocab()]
    return tuple(int(x) for x in [*raw, *extra] if x is not None and int(x) >= 0)


@torch.no_grad()
def free_run_kv(model, tok, kv_after: PerLayerKV, first_logits: torch.Tensor, first_pos: int,
                max_new_tokens: int, eos_ids: Sequence[int]) -> Tuple[str, torch.Tensor, PerLayerKV]:
    global _LAST_TTFT
    if os.environ.get("ATTUNEKV_TTFT") == "1" and _STEP_T0 is not None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _LAST_TTFT = time.perf_counter() - _STEP_T0
    else:
        _LAST_TTFT = None
    cache = to_cache(kv_after)
    cur = first_logits.argmax().view(1, 1)
    out_ids: List[int] = [int(cur)]
    pos = first_pos
    for _ in range(max_new_tokens - 1):
        if out_ids[-1] in eos_ids:
            break
        o = model(input_ids=cur.to(model.device), past_key_values=cache,
                  position_ids=torch.tensor([[pos]], device=model.device), use_cache=True, return_dict=True)
        cache = o.past_key_values
        cur = o.logits[0, -1].argmax().view(1, 1)
        out_ids.append(int(cur))
        pos += 1
    model(input_ids=cur.to(model.device), past_key_values=cache,
          position_ids=torch.tensor([[pos]], device=model.device), use_cache=True, return_dict=True, logits_to_keep=1)
    keep = out_ids[:next((i for i, t in enumerate(out_ids) if t in eos_ids), len(out_ids))]
    full = extract_kv(cache)
    start = seq_len(full) - len(out_ids)
    gen_kv = slice_kv(full, start, start + len(keep))
    text = tok.decode(keep, skip_special_tokens=True).strip()
    return text, torch.tensor(keep, dtype=torch.long), shift_positions(gen_kv, -first_pos, model)


@torch.no_grad()
def _dense_step(model, tok, r_ids: torch.Tensor, max_new_tokens: int, eos_ids) -> AgentOut:
    global _STEP_T0
    t0 = time.perf_counter()
    _STEP_T0 = t0
    kv, logits = dense_prefill(model, r_ids)
    text, ids, kv_local = free_run_kv(model, tok, kv, logits, int(r_ids.shape[1]), max_new_tokens, eos_ids)
    return AgentOut(text, ids, kv_local, r_ids, int(r_ids.shape[1]), int(ids.numel()), time.perf_counter() - t0)


def _message_kv(r_ids: torch.Tensor, span: Tuple[int, int], sender: AgentOut) -> PerLayerKV:
    s, e = span
    if not torch.equal(r_ids[0, s:e].cpu(), sender.gen_ids.cpu()):
        raise AssertionError(f"receiver span {span} does not hold the sender's generated ids")
    return sender.kv_local


def with_token_assembly(out: AgentOut, unspliced: List[str]) -> AgentOut:
    return replace(out, reuse={**out.reuse, "input_assembly": "token", "unspliced_senders": list(unspliced)})


def dense_without_messages(model, tok, r_ids: torch.Tensor, max_new_tokens: int, eos_ids,
                           unspliced: List[str]) -> AgentOut:
    out = _dense_step(model, tok, r_ids, max_new_tokens, eos_ids)
    return with_token_assembly(replace(out, reuse={"n_msg": 0, "n_retained": 0, "n_recomputed": 0, "msg_cache_bytes": 0,
                                                   "execution": "dense_prefill"}), unspliced)


@torch.no_grad()
def observe(model, medge: MultiEdge, query: str = "probe1"):
    spliced = spliced_upto_last(medge, model)
    scorer = probe1_scores if query == "probe1" else suffix_row_scores
    rows, diag = scorer(model, medge, spliced, removal_scores=True)
    removal = diag["removal"]
    removal = removal.mean(dim=0) if removal.dim() == 2 else removal
    info = {k: diag[k] for k in ("query_rows_forwarded", "past_len", "suffix_tokens_forwarded") if k in diag}
    return rows.mean(dim=0), removal, {**info, "query": query}


@torch.no_grad()
def _dense_then_retain(model, medge: MultiEdge, U: torch.Tensor) -> Dict[str, Any]:
    union = medge.union_positions()
    last_end = medge.last_end
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync(); t0 = time.perf_counter()
    dense_kv, _ = dense_prefill(model, medge.receiver_ids[:, :last_end])
    sync(); t1 = time.perf_counter()
    keep = torch.ones(last_end, dtype=torch.bool)
    keep[union] = False
    keep[union[U.to(torch.long)]] = True
    keep_pos = torch.nonzero(keep).flatten().to(model.device)
    past = gather_kv(dense_kv, keep_pos)
    del dense_kv
    logits, kv_final = forward_tokens(model, past, medge.tail_ids, last_end, logits_rows=1)
    sync(); t2 = time.perf_counter()
    return {"kv_final": kv_final, "logits_last": logits[-1], "msg_cache_bytes": int(U.numel()) * kv_bytes_per_token(model),
            "cache_rows": int(keep_pos.numel()) + int(medge.tail_ids.shape[1]),
            "dense_prefill_ms": round((t1 - t0) * 1000, 1), "suffix_ms": round((t2 - t1) * 1000, 1)}


@torch.no_grad()
def _reuse_step(model, tok, arm: Arm, bundle, senders: Dict[str, AgentOut], max_new_tokens: int, eos_ids) -> AgentOut:
    global _STEP_T0
    t0 = time.perf_counter()
    _STEP_T0 = t0
    r_ids, located, _, unspliced = splice_inputs(tok, bundle, senders)
    if not located:
        return dense_without_messages(model, tok, r_ids, max_new_tokens, eos_ids, unspliced)
    spans = tuple(sp for sp, _ in located)
    S = int(r_ids.shape[1])
    state = dense_prefill(model, r_ids[:, :spans[0][0]])[0]
    kv_locals = []
    for (s, e), inp in located:
        if s > seq_len(state):
            _, state = forward_tokens(model, state, r_ids[:, seq_len(state):s], seq_len(state), logits_rows=1)
        kv_local = _message_kv(r_ids, (s, e), senders[inp.sender_id])
        state = cat_kv([state, shift_positions(kv_local, s, model)])
        kv_locals.append(kv_local)
    medge = MultiEdge(receiver_ids=r_ids.to(model.device), spans=spans, state_kv=state, msg_kv_local=tuple(kv_locals))
    n = medge.n_msg
    t1 = time.perf_counter()
    observation = None
    if arm.b > 0 or arm.rho is not None:
        score, removal, observation = observe(model, medge, arm.query)
        sel = select(score, medge.sizes, b=arm.b, rho=arm.rho, retention_score=removal)
    else:
        sel = {"R": torch.empty(0, dtype=torch.long), "U": torch.arange(n), "n": n}
    R = sel["R"] if arm.recompute else torch.empty(0, dtype=torch.long)
    U = sel["U"]
    t2 = time.perf_counter()
    if arm.dense_first:
        m = _dense_then_retain(model, medge, U)
        n_recomputed = int(U.numel())
    else:
        m = execute_gather(model, medge, R, U)
        n_recomputed = int(R.numel())
    t3 = time.perf_counter()
    text, ids, kv_local = free_run_kv(model, tok, m["kv_final"], m["logits_last"], S, max_new_tokens, eos_ids)
    timing = {k: v for k, v in m.items() if k.endswith("_ms")}
    reuse = {"n_msgs": len(spans), "n_msg": n, "sizes": list(medge.sizes), "message_spans": [list(sp) for sp in spans],
             "n_recomputed": n_recomputed, "n_retained": int(U.numel()),
             "recomputed_indices": R.tolist(), "retained_indices": U.tolist(),
             "msg_cache_bytes": m["msg_cache_bytes"], "cache_rows": m["cache_rows"],
             "execution": "dense_then_retain" if arm.dense_first else "gather", "observation": observation,
             "splice_ms": round((t1 - t0) * 1000, 1), "score_ms": round((t2 - t1) * 1000, 1),
             "execute_ms": round((t3 - t2) * 1000, 1), **timing}
    out = AgentOut(text, ids, kv_local, r_ids, S, int(ids.numel()), time.perf_counter() - t0, reuse)
    return with_token_assembly(out, unspliced)


@torch.no_grad()
def run_task(model, tok, task: Dict, *, domain: str, topology: str, n_agents: int, roles: Optional[List[str]],
             arm: Arm, max_new_tokens: int, seed: int = 42) -> Dict[str, Any]:
    t_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    n_opt = ds.n_options_of(task)
    prompt_set = get_prompt_set(domain, n_options=n_opt)
    agents = assign_roles(prompt_set, n_agents, roles, topology=topology)
    topo = describe(topology, n_agents, seed)
    eos = _eos_ids(tok)
    outs: Dict[str, AgentOut] = {}
    steps: List[Dict[str, Any]] = []

    def record(agent: Dict, is_decision: bool, out: AgentOut, rnd: int = 0) -> None:
        ans = ds.extract_answer(domain, out.text, n_opt)
        grading = None
        if domain in ds.CODE_DOMAINS:
            from sandbox import grade_program
            grading = grade_program(ans, str(task["gold"]), task.get("meta", {}).get("entry_point", ""))
        steps.append({"agent_id": agent["id"], "role": agent["role"], "is_decision": is_decision, "round": rnd,
                      "output": out.text, "answer": ans,
                      "correct": grading["passed"] if grading else bool(ds.is_correct(domain, ans, task)),
                      "n_prompt": out.n_prompt, "n_gen": out.n_gen, "generation_cap_hit": out.n_gen >= max_new_tokens,
                      "gen_s": round(out.gen_s, 2), "reuse": out.reuse,
                      "ttft_s": (round(_LAST_TTFT, 4) if _LAST_TTFT is not None else None),
                      **({"code_grading": grading} if grading else {})})

    def dense_of(bundle, senders: Dict[str, AgentOut]) -> AgentOut:
        r_ids, located, _, unspliced = splice_inputs(tok, bundle, senders)
        out = _dense_step(model, tok, r_ids, max_new_tokens, eos)
        if not bundle.inputs:
            return out
        n_message = sum(e - s for (s, e), _ in located)
        return with_token_assembly(replace(out, reuse={
            "n_msg": n_message, "n_retained": n_message, "n_recomputed": n_message,
            "msg_cache_bytes": n_message * kv_bytes_per_token(model), "execution": "dense_prefill",
            "message_spans": [list(sp) for sp, _ in located]}), unspliced)

    def step(bundle, senders, role):
        if arm.reuse and bundle.inputs:
            return _reuse_step(model, tok, arm, bundle, senders, max_new_tokens, eos)
        return dense_of(bundle, senders)

    if topology == "CollectiveImprovement":
        for a in agents:
            out = dense_of(build_agent_prompt(a["agent_class"], prompt_set, a["role"], task["question"], [], []), {})
            outs[a["id"]] = out
            record(a, False, out, 0)
        snapshot = dict(outs)
        outs2: Dict[str, AgentOut] = {}
        for a in agents:
            own = SenderMessage(a["id"], a["role"], snapshot[a["id"]].text)
            others = [SenderMessage(b["id"], b["role"], snapshot[b["id"]].text) for b in agents if b["id"] != a["id"]]
            bundle = build_ci_round2_prompt(a["agent_class"], prompt_set, a["role"], task["question"], own, others)
            out = step(bundle, snapshot, a["role"])
            outs2[a["id"]] = out
            record(a, False, out, 1)
        outs = outs2
        rounds_done = 1
    else:
        rounds_done = 0
        for ai in topo["order"]:
            agent = agents[ai]
            spatial = [SenderMessage(agents[p]["id"], agents[p]["role"], outs[agents[p]["id"]].text)
                       for p in topo["predecessors"][ai]]
            bundle = build_agent_prompt(agent["agent_class"], prompt_set, agent["role"], task["question"], spatial, [])
            out = step(bundle, outs, agent["role"])
            outs[agent["id"]] = out
            record(agent, False, out)
    dec = {"id": DECISION_ID, "role": prompt_set["decision_class"], "agent_class": prompt_set["decision_class"]}
    spatial = [SenderMessage(a["id"], a["role"], outs[a["id"]].text) for a in agents]
    out = step(build_decision_prompt(prompt_set, task["question"], spatial, domain), outs, dec["role"])
    record(dec, True, out, rounds_done)
    final = steps[-1]
    row = {"task_id": task["task_id"], "task": domain, "workflow": topology, "n_agents": n_agents, "method": arm.name,
           "final_answer": final["answer"], "correct": final["correct"], "steps": steps,
           "wall_s": round(time.perf_counter() - t_start, 1),
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None}
    if domain in ds.CODE_DOMAINS:
        row["code_isolation"] = final["code_grading"]["isolation"]
    return row
