from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import grader as math_grader
from sandbox import run_unit_tests

ROOT = Path(__file__).resolve().parent

BLOCKS = {"gsm8k": "GSM", "mmlu": "MMLU", "humaneval": "CODE"}


def load_tasks(protocol_file, task, limit=None):
    protocol = json.loads(Path(protocol_file).read_text())
    population = protocol["data"][BLOCKS[task]]
    dataset = ROOT / population["path"]
    tasks = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    wanted = population["task_ids"][:limit] if limit is not None else population["task_ids"]
    by_id = {t["task_id"]: t for t in tasks}
    missing = [t for t in wanted if t not in by_id]
    if missing:
        raise ValueError(f"dataset {dataset} is missing tasks named by the protocol: {missing[:5]}")
    return [by_id[t] for t in wanted]


CODE_DOMAINS = {"humaneval"}
LETTER_DOMAINS = {"mmlu"}


def _extract_code(text: str) -> str:
    if "```python" in text:
        return text.split("```python", 1)[1].split("```", 1)[0]
    if "```" in text:
        return text.split("```", 1)[1].split("```", 1)[0]
    return text


def extract_answer(domain: str, output: str, n_options: int = 4) -> str:
    if domain in CODE_DOMAINS:
        return _extract_code(output)
    if domain in LETTER_DOMAINS:
        return math_grader.extract_letter(output, n_options)
    return math_grader.extract_answer(output)


def is_correct(domain: str, extracted: str, task: Dict) -> bool:
    gold = str(task["gold"])
    if domain in CODE_DOMAINS:
        entry = task.get("meta", {}).get("entry_point", "")
        return run_unit_tests(extracted, gold, entry)
    if domain in LETTER_DOMAINS:
        return extracted.strip().upper() == gold.strip().upper()
    if not extracted:
        return False
    return math_grader.check_correctness(extracted, gold)


def n_options_of(task: Dict) -> int:
    return int(task.get("meta", {}).get("n_options", 4))
