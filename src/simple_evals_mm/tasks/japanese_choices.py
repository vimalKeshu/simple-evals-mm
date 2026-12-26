"""Code-only Japanese option grading. Reject ambiguous output instead of asking a judge."""

import re
import unicodedata

from simple_evals_mm import sources, verifiers
from simple_evals_mm.dataset import Dataset, check_unique
from simple_evals_mm.models import Image, Task, user
from simple_evals_mm.tasks.cvqaja import CVQAJa
from simple_evals_mm.tasks.mechaja_v2_mini import MECHAjaV2Mini

DIRECT = "\n正しい選択肢のアルファベット1文字だけで答えてください。"
MULTIPLE = "\n正しい選択肢をすべて選び、アルファベットのみをカンマ区切りで答えてください。"


def score_options(task: Task, response: str) -> tuple:
    text = unicodedata.normalize("NFKC", response).strip()
    text = re.sub(r"^(?:final answer|answer|答え|解答|回答)\s*:\s*", "", text, flags=re.I)
    text = text.strip().rstrip(".。").strip()
    wrapped = re.fullmatch(r"\\boxed\{([^{}]*)\}|\(([^()]+)\)|\*\*([^*]+)\*\*", text)
    if wrapped:
        text = next(v for v in wrapped.groups() if v is not None).strip()
    parts = re.split(r"\s*[,、]\s*|\s+", text.upper())
    multi = task.data.get("multiple", False)
    valid = (all(p in task.data["letters"] for p in parts) and len(set(parts)) == len(parts)
             and (multi or len(parts) == 1))
    gold = task.answer if isinstance(task.answer, list) else [task.answer]
    reward = float(valid and set(parts) == set(gold))
    return reward, ",".join(sorted(parts)) if valid else None, {"parse_ok": valid, "multi_answer": multi}


class CVQAJaDirect(CVQAJa):
    """Refined CVQA with direct answer prompting and no judge fallback."""

    name = "cvqaja_direct"
    prompt_suffix = DIRECT
    needs_judge = False
    verifier = verifiers.rule("option", score_options)


class MECHAjaV2Full(Dataset):
    """Full v2 test, including multiple-answer rows. No background hints."""

    name = "mechaja_v2_full"
    revision = MECHAjaV2Mini.revision
    file_fields = ("image",)
    verifier = verifiers.rule("option_set", score_options)

    def load(self) -> list[Task]:
        ds = sources.hf_dataset(MECHAjaV2Mini.repo, self.revision, split="test", config="v2")
        tasks = []
        for ex in ds:
            options = list(ex["options"])
            letters = sources.letters(len(options))
            indices = ex["answer"]
            if not indices or len(indices) != len(set(indices)) or any(i not in range(len(letters)) for i in indices):
                raise ValueError(f"invalid MECHA options on {ex['id']}")
            kind = ex["knowledge_type"]
            if not isinstance(kind, str):
                kind = ds.features["knowledge_type"].int2str(kind)
            tasks.append(Task(id=str(ex["id"]), category=kind, answer=sorted(letters[i] for i in indices),
                              data={"question": ex["question"], "options": options, "letters": letters,
                                    "multiple": len(indices) > 1, "split": "test",
                                    "image": sources.image_file(ex["image"], self.name)}))
        return check_unique(tasks)

    def prompt(self, task: Task):
        d = task.data
        suffix = MULTIPLE if d["multiple"] else DIRECT
        return [user(Image(d["image"]), sources.options_prompt(d["question"], d["options"], suffix))]
