from __future__ import annotations

import ast
import re
from typing import List, Optional

try:
    import sympy
    from sympy.parsing import sympy_parser
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

try:
    from pylatexenc import latex2text
    HAS_L2T = True
except ImportError:
    HAS_L2T = False

BAD_SUBSTRINGS = ["^{", "^("]
BAD_REGEXES = [r"\^[0-9]+\^", r"\^[0-9][0-9]+"]
TUPLE_CHARS = "()[]"


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    idx += len("\\boxed{")
    depth, out = 1, []
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if depth > 0:
            out.append(ch)
        idx += 1
    return "".join(out)


def extract_answer(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    boxed = extract_boxed(text)
    if boxed:
        return boxed.replace(r"\dfrac", r"\frac").strip()
    if "The answer is" in text:
        text = text.split("The answer is")[-1]
    pattern = r"-?[\d,]+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/\d+)?|\\frac\{\d+\}\{\d+\}|\\dfrac\{\d+\}\{\d+\}"
    matches = re.findall(pattern, text)
    if matches:
        return matches[-1].replace(",", "").replace(r"\dfrac", r"\frac")
    return ""


def extract_letter(text: str, n_options: int = 4) -> str:
    letters = "ABCDEFGHIJ"[:n_options]
    if not isinstance(text, str):
        return ""
    t = text.strip()
    m = re.search(rf"<answer>\s*\(?([{letters}])\)?\s*</answer>", t, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(rf"(?i)answer\s*is\s*[:\s]*(?:option)?\s*\(?([{letters}])\)?", t)
    if m:
        return m.group(1).upper()
    m = re.search(rf"####\s*([{letters}])", t)
    if m:
        return m.group(1).upper()
    first = t.split("\n", 1)[0].strip()
    m = re.match(rf"^\(?([{letters}])\)?[\.\:\)]?(\s|$)", first)
    if m:
        return m.group(1).upper()
    m = re.search(rf"(?i)\b(?:option|answer)\s*[:\-]?\s*\(?([{letters}])\)?", t)
    if m:
        return m.group(1).upper()
    return ""


def _strip_properly_formatted_commas(expr: str) -> str:
    p1 = re.compile(r"(\d)(,)(\d\d\d)($|\D)")
    while True:
        nxt = p1.sub(r"\1\3\4", expr)
        if nxt == expr:
            return expr
        expr = nxt


def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _str_is_int(x: str) -> bool:
    try:
        return abs(float(_strip_properly_formatted_commas(x)) - int(round(float(_strip_properly_formatted_commas(x))))) <= 1e-7
    except Exception:
        return False


def _str_to_int(x: str) -> int:
    return int(float(x.replace(",", "")))


def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


def _parse_latex(expr: str) -> str:
    expr = expr.replace("\\tfrac", "\\frac").replace("\\dfrac", "\\frac").replace("\\frac", " \\frac")
    if HAS_L2T:
        try:
            expr = latex2text.LatexNodes2Text().latex_to_text(expr)
        except Exception:
            pass
    for a, b in (("√", "sqrt"), ("π", "pi"), ("∞", "inf"), ("∪", "U"), ("·", "*"), ("×", "*")):
        expr = expr.replace(a, b)
    return expr.strip()


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if substr and substr[0] == "{":
            new_str += substr
        else:
            if len(substr) < 2:
                return string
            a, b = substr[0], substr[1]
            rest = substr[2:]
            new_str += "{" + a + "}{" + b + "}" + rest if b != "{" else "{" + a + "}" + b + rest
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    try:
        return "\\frac{" + str(int(parts[0])) + "}{" + str(int(parts[1])) + "}"
    except Exception:
        return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    out = splits[0]
    for s in splits[1:]:
        out += ("\\sqrt{" + s[0] + "}" + s[1:]) if s and s[0] != "{" else "\\sqrt" + s
    return out


_WRAPPER_PREFIX = re.compile(r"^\s*(?:\\displaystyle|\\textstyle|\\mathrm|\\text|\\left|\\right|\\!|\\,|\\;|\\:)\s*")
_LEAD_ASSIGN = re.compile(r"^\s*[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*")


def strip_answer_wrappers(expr: str) -> str:
    prev = None
    while prev != expr:
        prev = expr
        expr = expr.strip().rstrip(".").strip()
        for a, b in (("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
            if expr.startswith(a) and expr.endswith(b) and len(expr) >= len(a) + len(b):
                expr = expr[len(a):len(expr) - len(b)].strip()
        m = re.fullmatch(r"\\(?:text|mathrm|textbf|mathbf)\{(.*)\}", expr, flags=re.S)
        if m is not None and m.group(1).count("{") == m.group(1).count("}"):
            expr = m.group(1).strip()
        expr = _WRAPPER_PREFIX.sub("", expr) if _WRAPPER_PREFIX.match(expr) and not expr.startswith(("\\text{", "\\mathrm{")) else expr
        m = _LEAD_ASSIGN.match(expr)
        if m is not None and "=" not in expr[m.end():]:
            expr = expr[m.end():].strip()
    return expr


def normalize(expr: Optional[str]) -> Optional[str]:
    if expr is None:
        return None
    expr = strip_answer_wrappers(expr)
    m = re.search(r"^\\text\{(?P<text>.+?)\}$", expr)
    if m is not None:
        expr = m.group("text")
    expr = expr.replace("\\%", "%").replace("\\$", "$").replace("$", "").replace("%", "")
    expr = expr.replace(" or ", " , ").replace(" and ", " , ")
    expr = expr.replace("million", "*10^6").replace("billion", "*10^9").replace("trillion", "*10^12")
    for unit in ["degree", "cm", "centimeter", "meter", "mile", "second", "minute", "hour", "day", "week",
                 "month", "year", "foot", "feet", "inch", "yard"]:
        expr = re.sub(f"{unit}(es)?(s)? *(\\^[0-9]+)?", "", expr)
    expr = re.sub(r"\^ *\\circ", "", expr)
    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]
    expr = re.sub(r",\\! *", "", expr)
    if _is_float(expr) and _is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        expr = _parse_latex(expr)
    expr = re.sub("- *", "-", expr)
    expr = re.sub("([0-9]) +([0-9])", r"\1+\2", expr)
    expr = expr.replace(" ", "").replace("{", "").replace("}", "").lower()
    if _str_is_int(expr):
        expr = str(_str_to_int(expr))
    expr = _fix_sqrt(expr)
    expr = _fix_fracs(expr)
    if expr == "0.5":
        expr = "\\frac{1}{2}"
    return _fix_a_slash_b(expr)


def _count_unknown_letters(expr: str) -> int:
    return len({c for c in expr.replace("sqrt", "").replace("frac", "") if c.isalpha()})


def _should_allow_eval(expr: str) -> bool:
    if "__" in expr or "[" in expr or re.search(r"\.\s*[A-Za-z_]", expr) or _count_unknown_letters(expr) > 2:
        return False
    if any(b in expr for b in BAD_SUBSTRINGS):
        return False
    return not any(re.search(r, expr) for r in BAD_REGEXES)


def _equal_under_sympy(gt: str, given: str) -> bool:
    if not HAS_SYMPY:
        return False
    try:
        expr = f"({gt})-({given})"
        if _should_allow_eval(expr):
            parsed = sympy_parser.parse_expr(
                expr.replace("^", "**"),
                transformations=(sympy_parser.standard_transformations
                                 + (sympy_parser.implicit_multiplication_application,)),
            )
            return sympy.simplify(parsed) == 0
    except Exception:
        pass
    return False


def _split_tuple(expr: str) -> List[str]:
    expr = _strip_properly_formatted_commas(expr)
    if not expr:
        return []
    if len(expr) > 2 and expr[0] in TUPLE_CHARS and expr[-1] in TUPLE_CHARS \
            and all(ch not in expr[1:-1] for ch in TUPLE_CHARS):
        return [e.strip() for e in expr[1:-1].split(",")]
    return [expr]


def grade_sympy(given: str, gt: str) -> bool:
    gtn, gvn = normalize(gt), normalize(given)
    if gtn is None:
        return False
    if gtn == gvn:
        return True
    if not gvn:
        return False
    ge, gv = _split_tuple(gtn), _split_tuple(gvn)
    if len(ge) != len(gv):
        return False
    for a, b in zip(ge, gv):
        if _is_frac(a) and _is_frac(b):
            ok = a == b
        elif _str_is_int(a) != _str_is_int(b):
            ok = False
        else:
            ok = _equal_under_sympy(a, b)
        if not ok:
            return False
    return True


_ARITH_OPS = {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd}


def safe_number(expr: str) -> float:
    tree = ast.parse(expr.replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp)):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            continue
        if type(node) in _ARITH_OPS:
            continue
        raise ValueError(f"not a plain arithmetic expression: {expr!r}")
    return float(eval(compile(tree, "<answer>", "eval"), {"__builtins__": {}}, {}))


def check_correctness(model_output: str, ground_truth: str) -> bool:
    if normalize(ground_truth) == normalize(model_output):
        return True
    if HAS_SYMPY and grade_sympy(model_output, ground_truth):
        return True
    try:
        return abs(safe_number(normalize(model_output)) - safe_number(normalize(ground_truth))) < 1e-6
    except Exception:
        return False
