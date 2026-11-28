"""Shared pieces: MATH500 data, the authors' exact prompt, the authors' grader."""
import json, os, signal, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RWS = os.path.join(ROOT, "third_party/reasoning-with-sampling/llm_experiments")
sys.path.insert(0, RWS)
from grader_utils.parse_utils import parse_answer  # noqa: E402
from grader_utils.math_grader import grade_answer  # noqa: E402
from constants import PROMPT, COT  # noqa: E402

MODELS = {
    "qwen_math": "Qwen/Qwen2.5-Math-7B",
    "qwen_math_1.5b": "Qwen/Qwen2.5-Math-1.5B",
    "qwen_math_grpo": "stellalisy/rethink_rlvr_reproduce-ground_truth-qwen2.5_math_7b-lr5e-7-kl0.00-step150",
}


def load_math500():
    return json.load(open(os.path.join(RWS, "data/MATH500.json")))


def format_prompt(question, model, tokenizer):
    """Identical to power_samp_utils.format_prompt with cot=True."""
    s = PROMPT + question + COT
    if model.endswith("grpo"):
        s = tokenizer.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)
    return s


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def grade(completion, answer, timeout=5):
    """Authors' parse + grade, with a timeout (sympy can hang). Returns (pred, correct)."""
    pred = parse_answer(completion)
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        ok = int(bool(grade_answer(pred, answer)))
    except Exception:
        ok = 0
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return pred, ok
