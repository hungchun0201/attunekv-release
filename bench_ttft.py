from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from agents import InputSpan, PromptBundle
from methods.attunekv import kv_bytes_per_token
from methods.executor import Receiver, attunekv_receiver, reuse_floor_receiver, sender_forward
from methods.handoff import AgentOut
from models import dense_prefill, load_model, render_chat, splice_inputs

ROOT = Path(__file__).resolve().parent

TEMPLATE = ("You are given a math competition problem.\nProblem: {q}\nTask:\n- Solve the problem carefully.\n"
            "- Explain your reasoning step by step.\n- Finish by stating ONLY the final answer on the last line.")
SEP = "\n\n"
ARMS = {
    "dense": None,
    "direct_reuse": lambda rc: reuse_floor_receiver(rc),
    "recompute_only": lambda rc: attunekv_receiver(rc, b=0.10, retention=False),
    "attunekv": lambda rc: attunekv_receiver(rc, b=0.10, rho=0.50),
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def corpus_from(tok, workload: Path, need: int):
    recs = [json.loads(line) for line in workload.read_text().splitlines() if line.strip()]
    ids: list[int] = []
    for r in recs:
        for step in r["steps"]:
            if not step.get("is_decision") and step.get("output"):
                ids.extend(tok(step["output"].strip() + SEP, add_special_tokens=False).input_ids)
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise SystemExit(f"workload holds {len(ids)} output tokens, {need} needed")
    return [r["question"] for r in recs], ids


class Chain:
    def __init__(self, model, tok, question: str, windows: list[list[int]]):
        self.texts, self.senders = [], {}
        for j, window in enumerate(windows):
            text = tok.decode(window, skip_special_tokens=True).strip()
            gen = torch.tensor([tok(text, add_special_tokens=False).input_ids], dtype=torch.long)
            user = TEMPLATE.format(q=question) + "".join(SEP + t for t in self.texts)
            prompt_ids = tok(render_chat(tok, "", user), return_tensors="pt", add_special_tokens=False).input_ids
            kv_local = sender_forward(model, prompt_ids, gen)
            self.senders[f"a{j + 1}"] = AgentOut(text, gen[0], kv_local, prompt_ids, int(prompt_ids.shape[1]), int(gen.shape[1]), 0.0)
            self.texts.append(text)
        self.receivers = {}
        for i in (2, 3):
            user, inputs = TEMPLATE.format(q=question), []
            for j in range(i - 1):
                user += SEP
                start = len(user)
                user += self.texts[j]
                inputs.append(InputSpan(f"a{j + 1}", "solver", self.texts[j], [start, len(user)]))
            r_ids, located, _, unspliced = splice_inputs(tok, PromptBundle("", user, inputs), self.senders)
            if unspliced or len(located) != len(inputs):
                raise RuntimeError(f"receiver {i}: a message could not be spliced at the token level")
            spans = [sp for sp, _ in located]
            self.receivers[i] = {"r_ids": r_ids, "spans": spans, "kvs": [self.senders[inp.sender_id].kv_local for _, inp in located],
                                 "n_msg": sum(e - s for s, e in spans), "S": int(r_ids.shape[1])}


def measure(model, arm: str, rc: dict) -> tuple[float, dict]:
    sync()
    t0 = time.perf_counter()
    if arm == "dense":
        _, logits = dense_prefill(model, rc["r_ids"])
        info = {"cache_rows": rc["S"], "n_retained": rc["n_msg"], "n_recomputed": rc["n_msg"]}
    else:
        logits, diag = ARMS[arm](Receiver(model, rc["r_ids"], rc["spans"], rc["kvs"]))
        info = {"cache_rows": diag["cache_rows_after"], "n_retained": diag["n_retained"], "n_recomputed": diag["n_recomputed"]}
    sync()
    info["first_token"] = int(logits.argmax())
    return (time.perf_counter() - t0) * 1e3, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--workload", default=str(ROOT / "data/ttft_workload.jsonl"))
    ap.add_argument("--lengths", default="256,512,1024,2048,4096,6144", help="tokens per upstream message; agent 3 reads two")
    ap.add_argument("--tasks", type=int, default=5, help="distinct tasks per length")
    ap.add_argument("--sweeps", type=int, default=3, help="full repetitions, method order rotated each time")
    ap.add_argument("--gpu-warmups", type=int, default=2)
    ap.add_argument("--methods", default=",".join(ARMS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    import transformers
    model, tok = load_model(a.model_name, a.device)
    arms = [x for x in a.methods.split(",") if x]
    lengths = [int(x) for x in a.lengths.split(",")]
    bytes_per_token = kv_bytes_per_token(model)
    env = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
           "transformers": transformers.__version__, "model": a.model_name, "dtype": "bfloat16", "attn": "sdpa",
           "workload": Path(a.workload).name, "tasks": a.tasks, "sweeps": a.sweeps, "gpu_warmups": a.gpu_warmups,
           "arms": arms, "lengths": lengths, "started_utc": time.strftime("%FT%TZ", time.gmtime())}
    rows = []
    t_start = time.time()
    for L in lengths:
        questions, corpus = corpus_from(tok, Path(a.workload), a.tasks * 2 * L + 64)
        chains = [Chain(model, tok, questions[t % len(questions)], [corpus[t * 2 * L:t * 2 * L + L], corpus[t * 2 * L + L:(t + 1) * 2 * L]])
                  for t in range(a.tasks)]
        for arm in arms:
            for _ in range(a.gpu_warmups):
                measure(model, arm, chains[0].receivers[3])
        for sweep in range(a.sweeps):
            order = arms[sweep % len(arms):] + arms[:sweep % len(arms)]
            for t, chain in enumerate(chains):
                for arm in order:
                    for i in (2, 3):
                        rc = chain.receivers[i]
                        ms, info = measure(model, arm, rc)
                        rows.append({"L": L, "task": t, "sweep": sweep, "receiver": i, "arm": arm, "n_msg": rc["n_msg"],
                                     "S": rc["S"], "ttft_ms": round(ms, 2), **info,
                                     "msg_kv_bytes": info["n_retained"] * bytes_per_token})
        for arm in arms:
            per_task = [statistics.median(r["ttft_ms"] for r in rows if r["L"] == L and r["arm"] == arm and r["receiver"] == 3 and r["task"] == t)
                        for t in range(a.tasks)]
            kv = statistics.median(r["msg_kv_bytes"] for r in rows if r["L"] == L and r["arm"] == arm and r["receiver"] == 3)
            print(f"L={L:6d}  {arm:<16} agent-3 TTFT {statistics.mean(per_task):8.1f} ms   message KV {kv / 2**20:8.1f} MiB", flush=True)
        del chains
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        Path(a.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))
    env["wall_s"] = round(time.time() - t_start, 1)
    Path(a.out).write_text(json.dumps({"env": env, "rows": rows}, indent=1))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
