"""Grade a completion against a final answer: last \\boxed{...} of the completion, compared by exact integer match when
the gold is an integer, else by math-verify (symbolic equivalence of LaTeX expressions)."""
import re

INT = re.compile(r"^-?\d+$")


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def _norm(a):
    a = a.strip().strip("$").replace(",", "").replace("\\!", "").replace(" ", "")
    a = re.sub(r"^\\text\{(.*)\}$", r"\1", a)
    a = re.sub(r"\^\{?\\circ\}?$", "", a)
    a = re.sub(r"\\%$|%$", "", a)
    a = re.sub(r"\\(text|mathrm)\{[a-zA-Z ]*\}(\^\{?\d\}?)?$", "", a)
    a = re.sub(r"^[a-zA-Z]\s*=", "", a)
    return a


def grade(completion, gold):
    """Returns (pred, correct)."""
    pred = last_boxed(completion or "")
    if pred is None:
        return None, 0
    g = _norm(str(gold))
    p = _norm(pred)
    if INT.match(g) and INT.match(p):
        return pred, int(int(p) == int(g))
    if p == g:
        return pred, 1
    try:
        from math_verify import parse, verify
        return pred, int(bool(verify(parse("$" + str(gold) + "$"), parse("$" + pred + "$"))))
    except Exception:
        return pred, 0
