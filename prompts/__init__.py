from __future__ import annotations

from typing import Dict

from . import gsm8k as _gsm8k
from . import humaneval as _humaneval
from . import mmlu as _mmlu


def get_prompt_set(task: str, n_options: int = 4) -> Dict:
    if task == "gsm8k":
        return _gsm8k.PROMPT_SET
    if task == "mmlu":
        return _mmlu.make_prompt_set("mmlu_up", n_options=4)
    if task == "humaneval":
        return _humaneval.make_prompt_set(task)
    raise KeyError(f"unknown task: {task}")
