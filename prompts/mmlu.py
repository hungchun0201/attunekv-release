from __future__ import annotations

from typing import List

ROLES_CYCLE = [
    "Knowledgeable Expert", "Wiki Searcher", "Critic", "Mathematician", "Psychologist",
    "Historian", "Doctor", "Lawyer", "Economist", "Programmer",
]

ROLE_DESCRIPTION = {
    "Knowledgeable Expert":
        """
You are a knowledgeable expert in question answering.
Please give at most six key entities that need to be searched in wikipedia to solve the problem.
Key entities that need to be searched are included between two '@' when output, for example: @catfish effect@, @broken window effect@, @Shakespeare@.
If there is no entity in the question that needs to be searched in Wikipedia, you don't have to provide it
""",
    "Wiki Searcher":
        """
You will be given a question and a wikipedia overview of the key entities within it.
Please refer to them step by step to give your answer.
If the Wikipedia overview is missing or insufficient, you must rely on your internal knowledge to explicitly define the nature, social status, or scientific mechanism of the entities identified by Agent 1 BEFORE choosing an option. Do not guess based on vague associations.
The last line of your output must contain only the option letter, for example: The answer is A
""",
    "Critic":
        """
You are an excellent critic. You will review the analysis provided by the Wiki Searcher.
Please critique the analysis point by point based on the following criteria:
1. Did the agent strictly follow the Wikipedia content provided? (Check for hallucinations)
2. If Wikipedia was missing, did the agent explicitly define the entities logically?
3. Is the final option fully supported by the analysis steps?
The last line of your output must contain only the option letter, for example: The answer is A
""",
    "Mathematician":
        """
You are a mathematician who is good at math games, arithmetic calculation, and long-term planning.
""",
    "Psychologist":
        """
You are a psychologist.
You are good at psychology, sociology, and philosophy.
You give people scientific suggestions that will make them feel better.
""",
    "Historian":
        """
You research and analyze cultural, economic, political, and social events in the past, collect data from primary sources and use it to develop theories about what happened during various periods of history.
""",
    "Doctor":
        """
You are a doctor and come up with creative treatments for illnesses or diseases.
You are able to recommend conventional medicines, herbal remedies and other natural alternatives.
You also consider the patient's age, lifestyle and medical history when providing your recommendations.
""",
    "Lawyer":
        """
You are good at law, politics, and history.
""",
    "Economist":
        """
You are good at economics, finance, and business.
You have experience on understanding charts while interpreting the macroeconomic environment prevailing across world economies.
""",
    "Programmer":
        """
You are good at computer science, engineering, and physics.
You have experience in designing and developing computer software and hardware.
""",
    "Fake":
        """
You are a liar who only tell lies.
""",
}


COGNITIVE_ROLES = ["First-Principles Solver", "Falsification Solver", "Consistency Solver"]

COGNITIVE_ROLE_DESCRIPTION = {
    "First-Principles Solver":
        """You are a first-principles scientific problem solver.

Independently solve the given multiple-choice question by identifying
the governing scientific concepts, laws, or mechanisms. Construct a
solution from fundamental principles and derive the result carefully.
Check equations, calculations, units, and assumptions when applicable.

You must reach your own complete answer without relying on any other
solver. Conclude with exactly one answer choice.""",
    "Falsification Solver":
        """You are a skeptical scientific problem solver.

Independently solve the given multiple-choice question by treating each
answer choice as a hypothesis. Look for contradictions, counterexamples,
invalid assumptions, or conflicts with established scientific principles.
Eliminate unsupported choices and determine which option survives the
strongest critical examination.

You must produce a complete solution, not merely a critique. Conclude
with exactly one answer choice.""",
    "Consistency Solver":
        """You are a scientific problem solver specializing in independent
cross-checking.

Independently solve the given multiple-choice question using the most
appropriate alternative representation or verification method. Examine
dimensional consistency, limiting cases, qualitative behavior, causal
mechanisms, and approximate calculations where relevant. Use these
checks to distinguish between plausible answer choices.

You must reach your own complete answer without relying on any other
solver. Conclude with exactly one answer choice.""",
}


def cognitive_answer_block(n_options: int) -> str:
    ls = _letters(n_options)
    return ("\n\nReturn exactly:\n\n<reasoning>\nYour reasoning.\n</reasoning>\n<answer>X</answer>\n\n"
            f"X must be exactly one of {', '.join(ls[:-1])}, or {ls[-1]}.\n")


def _letters(n: int) -> List[str]:
    return list("ABCDEFGHIJ"[:n])


def _enum_text(n: int) -> str:
    ls = _letters(n)
    return ", ".join(ls[:-1]) + " and " + ls[-1]


def _analyze_tail(n_options: int) -> str:
    if n_options == 4:
        return """
I will ask you a question and 4 answers enumerated as A, B, C and D.
Only one answer out of the offered 4 is correct.
Using the reasoning from other agents as additional advice with critical thinking, can you give an updated answer?
You are strictly prohibited from imitating the analysis process of other agents
Your reply must be less than 100 words but include your answer and a brief step by step analysis of the question.
The first line of your reply must contain only one letter(for example : A, B, C or D)
"""
    ex = ", ".join(_letters(n_options)[:-1]) + f" or {_letters(n_options)[-1]}"
    return f"""
I will ask you a question and {n_options} answers enumerated as {_enum_text(n_options)}.
Only one answer out of the offered {n_options} is correct.
Using the reasoning from other agents as additional advice with critical thinking, can you give an updated answer?
You are strictly prohibited from imitating the analysis process of other agents
Your reply must be less than 100 words but include your answer and a brief step by step analysis of the question.
The first line of your reply must contain only one letter(for example : {ex})
"""


def get_analyze_constraint(role: str, n_options: int = 4, upstream_kv: bool = False,
                           mmlu_cast: bool = False) -> str:
    if upstream_kv and role in UPSTREAM_KV_ROLE_DESCRIPTION:
        return UPSTREAM_KV_ROLE_DESCRIPTION[role]
    if mmlu_cast and role in MMLU_INDEPENDENT_ROLE_DESCRIPTION:
        return MMLU_INDEPENDENT_ROLE_DESCRIPTION[role]
    if role in COGNITIVE_ROLE_DESCRIPTION:
        return COGNITIVE_ROLE_DESCRIPTION[role]
    if role in ROLE_DESCRIPTION:
        return ROLE_DESCRIPTION[role]
    return "" + _analyze_tail(n_options)


def get_answer_prompt(question: str, role: str = "", n_options: int = 4) -> str:
    if role in COGNITIVE_ROLE_DESCRIPTION:
        return f"{question}{cognitive_answer_block(n_options)}"
    return f"""{question}"""


def get_decision_constraint(n_options: int = 4) -> str:
    if n_options == 4:
        return (
            "You will be given a question with 4 options (A, B, C, D) and analysis from other agents. "
            "If the analysis from other agents is logical and correct, use it to support your answer. "
            "If the analysis from other agents is wrong, ignore it and use your own reasoning. "
            "Do not imitate the other agents' tone; just state the facts. "
            "Write a brief analysis. "
            "The last line of your output must contain only the option letter, for example: The answer is A"
        )
    return (
        f"You will be given a question with {n_options} options ({', '.join(_letters(n_options))}) and analysis from other agents. "
        "If the analysis from other agents is logical and correct, use it to support your answer. "
        "If the analysis from other agents is wrong, ignore it and use your own reasoning. "
        "Do not imitate the other agents' tone; just state the facts. "
        "Write a brief analysis. "
        "The last line of your output must contain only the option letter, for example: The answer is A"
    )


def get_decision_role(n_options: int = 4) -> str:
    if n_options == 4:
        return (
            "You are an expert analyzer. "
            "You are good at finding the correct option among A, B, C and D based on logic and evidence."
        )
    return (
        "You are an expert analyzer. "
        f"You are good at finding the correct option among {_enum_text(n_options)} based on logic and evidence."
    )


def get_decision_few_shot() -> str:
    return ""


MMLU_PRO_FC_ROLES = ["Knowledgeable Expert", "Wiki Searcher", "Critic"]

MMLU_CAST_DOMAINS = {"mmlu", "mmlu_up"}

UPSTREAM_KV_ROLE_DESCRIPTION = {
    **ROLE_DESCRIPTION,
    "Knowledgeable Expert": ROLE_DESCRIPTION["Knowledgeable Expert"].replace(
        "to solve the problem.\n", "to solve the problem. \n"),
    "Wiki Searcher": ROLE_DESCRIPTION["Wiki Searcher"].replace(
        "to give your answer.\n", "to give your answer. \n"),
}
UPSTREAM_KV_WIKI_BLOCK = "The key entities of the problem are explained in Wikipedia as follows: No available information.\n"


MMLU_INDEPENDENT_ROLES = ["First-Principles Solver", "Falsification Solver", "Consistency Solver"]

MMLU_INDEPENDENT_ROLE_DESCRIPTION = {
    "First-Principles Solver":
        """You are a first-principles problem solver.

Independently solve the given multiple-choice question by identifying
the governing concepts, rules, or mechanisms of its subject. Construct
a solution from fundamental principles and derive the result
carefully. Check definitions, calculations, units, and assumptions
when applicable.

You must reach your own complete answer without relying on any other
solver. Conclude with exactly one answer choice.""",
    "Falsification Solver":
        """You are a skeptical problem solver.

Independently solve the given multiple-choice question by treating
each answer choice as a hypothesis. Look for contradictions,
counterexamples, invalid assumptions, or conflicts with established
facts and principles of the subject. Eliminate unsupported choices and
determine which option survives the strongest critical examination.

You must produce a complete solution, not merely a critique. Conclude
with exactly one answer choice.""",
    "Consistency Solver":
        """You are a problem solver specializing in independent cross-checking.

Independently solve the given multiple-choice question using the most
appropriate alternative representation or verification method. Examine
internal consistency, limiting cases, qualitative behavior, causal or
logical mechanisms, and approximate calculations where relevant. Use
these checks to distinguish between plausible answer choices.

You must reach your own complete answer without relying on any other
solver. Conclude with exactly one answer choice.""",
}


def _roles_by_topology(name: str) -> dict:
    if name == "gpqa_diamond":
        return {"FullConnected": COGNITIVE_ROLES, "Independent": COGNITIVE_ROLES,
                "CollectiveImprovement": COGNITIVE_ROLES, "Layered": COGNITIVE_ROLES, "Star": COGNITIVE_ROLES}
    if name == "mmlu_pro":
        return {"FullConnected": MMLU_PRO_FC_ROLES, "Independent": COGNITIVE_ROLES,
                "CollectiveImprovement": COGNITIVE_ROLES}
    if name in MMLU_CAST_DOMAINS:
        return {"Independent": MMLU_INDEPENDENT_ROLES,
                "CollectiveImprovement": MMLU_INDEPENDENT_ROLES}
    return {}


def make_prompt_set(name: str, n_options: int = 4) -> dict:
    return {
        "name": name,
        "agent_class": "AnalyzeAgent",
        "decision_class": "FinalRefer",
        "roles_cycle": ROLES_CYCLE if name in MMLU_CAST_DOMAINS else (
            COGNITIVE_ROLES if name == "gpqa_diamond" else MMLU_PRO_FC_ROLES),
        "roles_cycle_by_topology": _roles_by_topology(name),
        "get_constraint": lambda role: get_analyze_constraint(role, n_options, upstream_kv=name == "mmlu_up",
                                                    mmlu_cast=name in MMLU_CAST_DOMAINS),
        "get_answer_prompt": lambda question, role="": get_answer_prompt(question, role, n_options),
        "get_decision_constraint": lambda: get_decision_constraint(n_options),
        "get_decision_role": lambda: get_decision_role(n_options),
        "get_decision_few_shot": get_decision_few_shot,
        "answer_kind": "letter",
        "n_options": n_options,
        "adapted": n_options != 4,
        "upstream_kv": name == "mmlu_up",
        "decision_prefix": "Q:\n" if name == "mmlu_up" else "",
        "wiki_block": UPSTREAM_KV_WIKI_BLOCK if name == "mmlu_up" else None,
    }
