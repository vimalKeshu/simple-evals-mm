"""Fixed-answer variants. The parent datasets keep their original judge protocols."""

import re

from simple_evals_mm import verifiers
from simple_evals_mm.models import Task
from simple_evals_mm.tasks.docvqa import DocVQA
from simple_evals_mm.tasks.document_metrics import score_anls
from simple_evals_mm.tasks.infovqa import InfoVQA
from simple_evals_mm.tasks.realworldqa import RealWorldQA


class DocVQAAnls(DocVQA):
    """DocVQA validation, ANLS over all accepted answers."""

    name = "docvqa_anls"
    needs_judge = False
    verifier = verifiers.rule("anls", score_anls)


class InfoVQAAnls(InfoVQA):
    """InfographicVQA validation, ANLS over all accepted answers."""

    name = "infovqa_anls"
    needs_judge = False
    verifier = verifiers.rule("anls", score_anls)


def _answer(value: str) -> str:
    text = re.sub(r"^(?:final\s+)?answer\s*:\s*", "", value.strip(), flags=re.I)
    text = text.strip().removesuffix(".").strip().casefold()
    match = re.fullmatch(r"\(([a-z])\)|\\boxed\{([^{}]+)\}", text)
    return (match[1] or match[2]).strip() if match else text


def score_realworld(task: Task, response: str) -> tuple:
    answer = _answer(response)
    return float(answer == _answer(str(task.answer))), answer, {"empty": not answer}


class RealWorldQARule(RealWorldQA):
    """RealWorldQA, whole short answer match after limited formatting cleanup."""

    name = "realworldqa_rule"
    needs_judge = False
    verifier = verifiers.rule("short_answer", score_realworld)
