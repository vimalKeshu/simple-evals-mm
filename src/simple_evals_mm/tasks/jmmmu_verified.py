"""JMMMU-verified-2025-12 and JMMMU-Pro, sharing subject labels and source ids."""

import ast

from simple_evals_mm import sources, verifiers
from simple_evals_mm.dataset import Dataset, check_unique
from simple_evals_mm.models import Image, Task, user
from simple_evals_mm.tasks.japanese_choices import DIRECT, score_options


def score_jmmmu(task: Task, response: str) -> tuple:
    reward, extracted, details = score_options(task, response)
    # This is verification metadata only. Never include the answer in the vision prompt.
    details["reference_option"] = task.answer
    return reward, extracted, details


class JMMMUVerified(Dataset):
    """Verified Japanese questions, including the 50 converted open questions."""

    name = "jmmmu_verified"
    revision = "dab2e4c15108b68227dbf7fc3133801b0c56d5ac"
    hf_config = "standard"
    file_fields = ("images",)
    verifier = verifiers.rule("option", score_jmmmu)

    def load(self) -> list[Task]:
        rows = sources.hf_dataset("JMMMU/JMMMU-Pro", self.revision, split="test", config=self.hf_config)
        tasks = []
        for ex in rows:
            options = ex["options"]
            if isinstance(options, str):
                options = ast.literal_eval(options)
            if not isinstance(options, (list, tuple)) or len(options) < 2:
                raise ValueError(f"invalid options on {ex['id']}")
            letters = sources.letters(len(options))
            answer = ex["answer"].strip().upper()
            if answer not in letters:
                raise ValueError(f"invalid answer on {ex['id']}")
            if self.hf_config == "standard":
                imgs = [ex[f"image_{i}"] for i in range(1, 8) if ex.get(f"image_{i}") is not None]
                text = {"question": ex["question"], "options": list(options)}
            else:
                imgs = [ex["image"]]
                text = {}  # the entire question and all options are in the screenshot
            if not imgs or any(img is None for img in imgs):
                raise ValueError(f"missing image on {ex['id']}")
            tasks.append(Task(id=str(ex["id"]), answer=answer, category=ex["subject"],
                              data={**text, "letters": letters, "split": "test", "config": self.hf_config,
                                    "images": [sources.image_file(x, self.name) for x in imgs]}))
        return check_unique(tasks)

    def prompt(self, task: Task):
        d = task.data
        return [user(*map(Image, d["images"]), sources.options_prompt(d["question"], d["options"], DIRECT))]


class JMMMUProJA(JMMMUVerified):
    """Japanese vision-only version. The model must read the question from the image."""

    name = "jmmmu_pro_ja"
    hf_config = "vision"

    def prompt(self, task: Task):
        return [user(Image(task.data["images"][0]), "画像の問題を解いてください。" + DIRECT)]
