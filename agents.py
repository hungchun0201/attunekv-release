from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from sandbox import execute_code_get_return, extract_doctest_asserts, run_internal_tests

TOPOLOGIES = ("FullConnected", "Independent", "CollectiveImprovement")


def describe(mode: str, n: int, seed: int = 42) -> Dict:
    if mode not in TOPOLOGIES:
        raise ValueError(f"unknown topology {mode}; choose from {TOPOLOGIES}")
    edges: List[Tuple[int, int]] = [(i, j) for i in range(n) for j in range(n) if i < j] if mode == "FullConnected" else []
    predecessors = {j: [i for i, k in edges if k == j] for j in range(n)}
    return {"mode": mode, "n_agents": n, "edges": edges, "order": list(range(n)), "predecessors": predecessors}


DECISION_ID = "D"


def assign_roles(prompt_set: Dict, n: int, roles: Optional[List[str]] = None,
                 topology: Optional[str] = None) -> List[Dict]:
    by_topo = prompt_set.get("roles_cycle_by_topology") or {}
    cycle = by_topo.get(topology, prompt_set["roles_cycle"]) if topology else prompt_set["roles_cycle"]
    chosen = roles or [cycle[i % len(cycle)] for i in range(n)]
    if len(chosen) != n:
        raise ValueError("roles length must equal n_agents")
    return [{"id": str(i), "role": chosen[i], "agent_class": prompt_set["agent_class"]} for i in range(n)]


@dataclass(frozen=True)
class SenderMessage:
    sender_id: str
    sender_role: str
    message: str


@dataclass(frozen=True)
class InputSpan:
    sender_id: str
    sender_role: str
    message: str
    char_span: List[int]
    kind: str = "spatial"


@dataclass(frozen=True)
class PromptBundle:
    system_prompt: str
    user_prompt: str
    inputs: List[InputSpan] = field(default_factory=list)


def _locate(user_prompt: str, messages: List[SenderMessage],
            temporal: Optional[List[SenderMessage]] = None) -> List[InputSpan]:
    spans: List[InputSpan] = []
    cursor = 0
    ordered = [(m, "spatial") for m in messages] + [(m, "temporal") for m in (temporal or [])]
    for m, kind in ordered:
        if not m.message:
            spans.append(InputSpan(m.sender_id, m.sender_role, m.message, [-1, -1], kind))
            continue
        start = user_prompt.find(m.message, cursor)
        if start < 0:
            raise ValueError(f"message from agent {m.sender_id} ({kind}) not found in assembled user prompt")
        end = start + len(m.message)
        cursor = end
        spans.append(InputSpan(m.sender_id, m.sender_role, m.message, [start, end], kind))
    return spans


def _shown_id(prompt_set: Dict):
    if prompt_set.get("upstream_kv"):
        return lambda sender_id: str(int(sender_id) + 1)
    return lambda sender_id: sender_id


def _strip_code_block(text: str) -> str:
    return text.split("```python\n")[-1].split("\n```")[0]


def build_math_solver(prompt_set: Dict, role: str, question: str, spatial: List[SenderMessage],
                      temporal: Optional[List[SenderMessage]] = None) -> PromptBundle:
    temporal = list(temporal or [])
    system_prompt = prompt_set["get_constraint"](role)
    user_prompt = prompt_set["get_answer_prompt"](question, role)
    spatial_str = ""
    for m in spatial:
        spatial_str += f"Agent {m.sender_id} as a {m.sender_role} his answer to this question is:\n\n{m.message}\n\n"
    temporal_str = ""
    for m in temporal:
        temporal_str += f"Agent {m.sender_id} as a {m.sender_role} his answer to this question was:\n\n{m.message}\n\n"
    if spatial_str:
        user_prompt += (
            "At the same time, there are the following responses to the same question for your reference:\n\n"
            f"{spatial_str} \n\n"
        )
    if temporal_str:
        user_prompt += (
            "In the last round of dialogue, there were the following responses to the same question for your reference: \n\n"
            f"{temporal_str}"
        )
    return PromptBundle(system_prompt, user_prompt, _locate(user_prompt, spatial, temporal))


def build_analyze_agent(prompt_set: Dict, role: str, question: str, spatial: List[SenderMessage],
                        temporal: Optional[List[SenderMessage]] = None) -> PromptBundle:
    temporal = list(temporal or [])
    system_prompt = prompt_set["get_constraint"](role)
    user_prompt = f"The task is: {prompt_set['get_answer_prompt'](question, role)}\n"
    spatial_str = ""
    shown = _shown_id(prompt_set)
    for m in spatial:
        if role == "Wiki Searcher" and m.sender_role == "Knowledgeable Expert" and prompt_set.get("wiki_block"):
            user_prompt += prompt_set["wiki_block"]
        spatial_str += f"Agent {shown(m.sender_id)}, role is {m.sender_role}, output is:\n\n {m.message}\n\n"
    temporal_str = ""
    for m in temporal:
        temporal_str += f"Agent {shown(m.sender_id)}, role is {m.sender_role}, output is:\n\n {m.message}\n\n"
    if spatial_str:
        user_prompt += f"At the same time, the outputs of other agents are as follows:\n\n{spatial_str} \n\n"
    if temporal_str:
        user_prompt += f"In the last round of dialogue, the outputs of other agents were: \n\n{temporal_str}"
    return PromptBundle(system_prompt, user_prompt, _locate(user_prompt, spatial, temporal))


def _code_feedback_block(m: SenderMessage, internal_tests: List[str]) -> str:
    code = _strip_code_block(m.message)
    is_solved, feedback, _ = run_internal_tests(code, internal_tests, timeout=10)
    return (
        f"Agent {m.sender_id} as a {m.sender_role}:\n\nThe code written by the agent is:\n\n{m.message}\n\n"
        f" Whether it passes internal testing?\n{is_solved}.\n\nThe feedback is:\n\n {feedback}.\n\n"
    )


def _code_feedback_block_temporal(m: SenderMessage, internal_tests: List[str]) -> str:
    code = _strip_code_block(m.message)
    is_solved, feedback, _ = run_internal_tests(code, internal_tests, timeout=10)
    return (
        f"Agent {m.sender_id} as a {m.sender_role}:\n\nThe code written by the agent is:\n\n{m.message}\n\n"
        f" Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n {feedback}.\n\n"
    )


def build_code_writing(prompt_set: Dict, role: str, question: str, spatial: List[SenderMessage],
                       temporal: Optional[List[SenderMessage]] = None) -> PromptBundle:
    temporal = list(temporal or [])
    system_prompt = prompt_set["get_constraint"](role)
    internal_tests = extract_doctest_asserts(question)
    spatial_str = ""
    for m in spatial:
        out = m.message
        is_code = out.startswith("```python") and out.endswith("```")
        if is_code and role not in ("Normal Programmer", "Stupid Programmer"):
            spatial_str += _code_feedback_block(m, internal_tests)
        else:
            spatial_str += f"Agent {m.sender_id} as a {m.sender_role} provides the following info: {out}\n\n"
    temporal_str = ""
    for m in temporal:
        out = m.message
        is_code = out.startswith("```python") and out.endswith("```")
        if is_code and role not in ("Normal Programmer", "Stupid Programmer"):
            temporal_str += _code_feedback_block_temporal(m, internal_tests)
        else:
            temporal_str += f"Agent {m.sender_id} as a {m.sender_role} provides the following info: {out}\n\n"
    user_prompt = f"The task is:\n\n{question}\n"
    if spatial_str:
        user_prompt += f"At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str} \n\n"
    if temporal_str:
        user_prompt += f"In the last round of dialogue, the outputs and feedbacks of some agents were: \n\n{temporal_str}"
    return PromptBundle(system_prompt, user_prompt, _locate(user_prompt, spatial, temporal))


def build_final_refer(prompt_set: Dict, question: str, spatial: List[SenderMessage],
                      domain: str, prefix_text: str = "") -> PromptBundle:
    system_prompt = f"{prompt_set['get_decision_role']()} \n {prompt_set['get_decision_constraint']()}"
    spatial_str = ""
    kind = prompt_set["answer_kind"]
    shown = _shown_id(prompt_set)
    prefix_text = prefix_text or prompt_set.get("decision_prefix", "")
    if kind in ("number", "boxed", "letter"):
        for m in spatial:
            agent_output = m.message
            if m.sender_role == "Programming Expert":
                answer = execute_code_get_return(_strip_code_block(m.message))
                agent_output += f"\n the result is {answer}"
            spatial_str += f"Agent {shown(m.sender_id)}, role is {m.sender_role}, output is:\n\n {agent_output}\n\n"
    else:
        internal_tests = extract_doctest_asserts(question)
        for m in spatial:
            if m.sender_role != "Algorithm Designer":
                spatial_str += _code_feedback_block(m, internal_tests)
            else:
                spatial_str += f"Agent {m.sender_id} as a {m.sender_role} provides the following info: {m.message}\n\n"
    few = prompt_set["get_decision_few_shot"]()
    user_prompt = (
        f"{few} {prefix_text} {question}\n At the same time, the output of other agents is as follows:\n\n"
        f"{spatial_str}\n\n"
    )
    return PromptBundle(system_prompt, user_prompt, _locate(user_prompt, spatial))


BUILDERS = {
    "MathSolver": build_math_solver,
    "AnalyzeAgent": build_analyze_agent,
    "CodeWriting": build_code_writing,
}


def build_agent_prompt(agent_class: str, prompt_set: Dict, role: str, question: str,
                       spatial: List[SenderMessage], temporal: Optional[List[SenderMessage]] = None) -> PromptBundle:
    if agent_class not in BUILDERS:
        raise KeyError(f"unknown agent class {agent_class}")
    return BUILDERS[agent_class](prompt_set, role, question, spatial, temporal)


def build_decision_prompt(prompt_set: Dict, question: str, spatial: List[SenderMessage], domain: str) -> PromptBundle:
    return build_final_refer(prompt_set, question, spatial, domain)


CI_ROUND2_BLOCK = (
    "\n\nYou previously proposed the following solution:\n\n{own}\n\n"
    "The other agents independently proposed:\n\n{others}"
    "Reconsider the problem using these independently generated solutions.\n"
    "Check their reasoning against your own reasoning. Correct any errors you\n"
    "identify and produce your best final solution.\n\n"
    "Do not simply follow the majority. Solve the problem yourself using all\n"
    "available information.\n\n"
    "Return a complete final answer in the required benchmark format.\n"
)


def build_ci_round2_prompt(agent_class: str, prompt_set: Dict, role: str, question: str,
                           own: SenderMessage, others: List[SenderMessage]) -> PromptBundle:
    base = build_agent_prompt(agent_class, prompt_set, role, question, [], [])
    ordered = sorted(others, key=lambda m: (not m.sender_id.isdigit(), int(m.sender_id) if m.sender_id.isdigit() else 0, m.sender_id))
    others_str = "".join(f"Agent {m.sender_id}:\n{m.message}\n\n" for m in ordered)
    user_prompt = base.user_prompt + CI_ROUND2_BLOCK.format(own=own.message, others=others_str)
    spans: List[InputSpan] = []
    cursor = 0
    for m, kind in [(own, "self"), *[(m, "temporal") for m in ordered]]:
        if not m.message:
            spans.append(InputSpan(m.sender_id, m.sender_role, m.message, [-1, -1], kind))
            continue
        start = user_prompt.find(m.message, cursor)
        if start < 0:
            raise ValueError(f"round-1 solution of agent {m.sender_id} not found in the round-2 prompt")
        end = start + len(m.message)
        cursor = end
        spans.append(InputSpan(m.sender_id, m.sender_role, m.message, [start, end], kind))
    return PromptBundle(base.system_prompt, user_prompt, spans)
