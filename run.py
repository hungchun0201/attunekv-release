from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

from data import load_tasks
from methods.handoff import ARMS, parse_arm, run_task
from models import load_model
from prompts import get_prompt_set
from agents import assign_roles

ROOT = Path(__file__).resolve().parent
TASKS = ("gsm8k", "mmlu", "humaneval")
WORKFLOWS = {"fc": "FullConnected", "independent": "Independent", "ci": "CollectiveImprovement"}
CODE_TASKS = {"gsm8k", "humaneval"}


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="attunekv",
                    help="one of " + ", ".join(ARMS) + "; attunekv@b=0.1,rho=0.5 sets the budgets; a comma-separated list runs several")
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--workflow", default="fc", choices=list(WORKFLOWS))
    ap.add_argument("--model_name", required=True, help="Hugging Face model id or a local directory")
    ap.add_argument("--max_samples", type=int, default=-1, help="number of problems; -1 runs the whole population")
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None, help="JSONL ledger (default runs/<task>_<workflow>.jsonl)")
    return ap.parse_args()


def main() -> int:
    args = parse()
    workflow = WORKFLOWS[args.workflow]
    out = args.out or ROOT / "runs" / f"{args.task}_{args.workflow}.jsonl"
    tasks = load_tasks(ROOT / "data/PROTOCOL.json", args.task, None if args.max_samples < 0 else args.max_samples)
    roles = [a["role"] for a in assign_roles(get_prompt_set(args.task), 3, topology=workflow)]
    methods = [parse_arm(s) for s in args.method.split(",") if s.strip()]
    from transformers import AutoConfig
    run_config = {"task": args.task, "workflow": workflow, "n_agents": 3, "model": Path(args.model_name).name,
                  "model_config_sha256": hashlib.sha256(AutoConfig.from_pretrained(args.model_name).to_json_string().encode()).hexdigest()[:16],
                  "max_new_tokens": args.max_new_tokens, "seed": args.seed,
                  "protocol_sha256": hashlib.sha256((ROOT / "data/PROTOCOL.json").read_bytes()).hexdigest()[:16]}
    from sandbox import SandboxUnavailable, sandbox_preflight
    code_execution = sandbox_preflight() if args.task in CODE_TASKS else None
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "task_id" not in r or "method" not in r:
                continue
            mismatch = {k: r.get(k) for k, v in run_config.items() if r.get(k) != v}
            if mismatch:
                raise SystemExit(f"{out} holds rows from a different configuration {mismatch}; use another --out")
            done.add((r["task_id"], r["method"]))
    model, tok = load_model(args.model_name, args.device)
    if code_execution is not None and sandbox_preflight() != code_execution:
        raise SystemExit("the code sandbox behaves differently with the model resident")
    n_done = n_errors = 0
    with out.open("a") as fout:
        for rec in tasks:
            task = {"task_id": rec["task_id"], "question": rec["question"], "gold": rec["gold"], "meta": rec.get("meta", {})}
            for method in methods:
                if (task["task_id"], method.name) in done:
                    continue
                t0 = time.perf_counter()
                try:
                    row = run_task(model, tok, task, domain=args.task, topology=workflow, n_agents=3, roles=roles,
                                   arm=method, max_new_tokens=args.max_new_tokens, seed=args.seed)
                except SandboxUnavailable as e:
                    n_errors += 1
                    print(f"[sandbox-unavailable] {task['task_id']} {method.name}: {e}", file=sys.stderr, flush=True)
                    continue
                except Exception as e:
                    n_errors += 1
                    print(f"[error] {task['task_id']} {method.name}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                    traceback.print_exc()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                row.update(run_config)
                if args.task in CODE_TASKS:
                    row.setdefault("code_isolation", os.environ.get("MAS_CODE_SANDBOX", "none"))
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                n_done += 1
                reuse = [s["reuse"] for s in row["steps"] if s.get("reuse")]
                print(f"[{n_done}] {task['task_id']} {method.name}: correct={row['correct']} "
                      f"retained={[r.get('n_retained') for r in reuse]} recomputed={[r.get('n_recomputed') for r in reuse]} "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
    print(f"done: {n_done} new rows -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if n_errors:
        print(f"FAILED: {n_errors} (problem, method) pairs errored", file=sys.stderr, flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
