"""Full ChartQA test. Keep the upstream human-only annotation cache intact."""

import json
import os
import zipfile

from simple_evals_mm import sources, verifiers
from simple_evals_mm.dataset import check_unique, content_id, dedupe_ids
from simple_evals_mm.models import Task
from simple_evals_mm.tasks import vqa_data
from simple_evals_mm.tasks.chartqa import ChartQA
from simple_evals_mm.tasks.document_metrics import score_chart


def _build(path: str) -> None:
    # The parent builder already installed both partitions' PNGs. Read augmented rows
    # from the pinned archive even if only the converted human annotations were cached.
    with zipfile.ZipFile(vqa_data._hf("ahmed-masry/ChartQA", "ChartQA Dataset.zip")) as archive:
        prefix = "ChartQA Dataset/test/"
        items = json.loads(archive.read(prefix + "test_augmented.json"))
        rows = []
        for ex in items:
            name = ex["imgname"]
            if name != os.path.basename(name) or not name:
                raise ValueError(f"unexpected ChartQA image name {name!r}")
            image = prefix + "png/" + name
            rel = "data/chartqa/" + image
            dest = sources.data_path(rel)
            if not os.path.isfile(dest):
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest + ".part", "wb") as f:
                    f.write(archive.read(image))
                os.replace(dest + ".part", dest)
            rows.append({"image": rel, "question": ex["query"], "answer": ex["label"]})
    sources.write_jsonl_atomic(path, rows)


class ChartQARelaxed(ChartQA):
    """Human and augmented test questions. Equal split sizes give equal weight."""

    name = "chartqa_relaxed"
    needs_judge = False
    verifier = verifiers.rule("relaxed_5pct", score_chart)

    def load(self) -> list[Task]:
        tasks = super().load()
        for t in tasks:
            t.id = "human/" + t.id
            t.category = "human"
        path = sources.ensure_local_data(sources.data_path("data/chartqa/test_augmented.jsonl"), _build, what=self.name)
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                image = sources.data_path(row["image"])
                answer = row["answer"]
                if isinstance(answer, list):
                    answer = answer[0]
                q = row["question"]
                tasks.append(Task(id="augmented/" + content_id(q, [image], answer), category="augmented",
                                  data={"question": q, "image": image, "split": "test", "row": i}, answer=answer))
        return check_unique(dedupe_ids(tasks))
