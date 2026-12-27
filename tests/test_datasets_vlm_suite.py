"""End-to-end, offline fixtures for every dataset in the Japanese VLM suite."""

import itertools
import json
import threading
import zipfile
from pathlib import Path

import pytest

from scripts import vlm_suite as suite
from simple_evals_mm import cli, compare, datalock, runner, sources
from simple_evals_mm.dataset import get_dataset
from simple_evals_mm.models import Response, Task
from simple_evals_mm.samplers import registry
from simple_evals_mm.tasks import businessslidevqa_stockmark, vqa_data
from simple_evals_mm.tasks.document_metrics import edit_distance, score_anls, score_chart
from simple_evals_mm.tasks.japanese_choices import score_options
from simple_evals_mm.tasks.jawildtext_release import _final_box, score_ocr
from simple_evals_mm.tasks.receipt_metrics import HEADERS, score_receipt
from tests import golden
from tests.fakes import FakeSampler, png, png_bytes, trial

RECEIPT = {**dict.fromkeys(HEADERS), "store_name": "東京屋", "total_amount": "1,080円", "tax_amount": "80円",
           "line_items": [{"item_name": "茶", "item_price": "540"}] * 2}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("SEM_DATA_DIR", str(root))
    root.mkdir()
    image = png(root / "doc.png")
    red, blue = ({"bytes": png_bytes(c), "path": None} for c in ("red", "blue"))
    common = {"image": red, "original_id": "one", "question": "何色？", "answer": "赤"}
    choices = ["red", "blue", "green", "yellow"]
    cv = {**common, "options": choices, "answer": 0}

    def jam(subset, **kw):
        if subset.startswith("CVQA"):
            return [cv]
        return [{**common, "images": [red, blue]}]

    def hf(repo, revision, split, config=None):
        assert len(revision) == 40
        if repo == "JMMMU/JMMMU-Pro":
            assert split == "test" and config in ("vision", "standard")
            row = {"id": "pair", "options": repr(choices), "subject": "Art", "answer": "A"}
            if config == "standard":
                return [{**row, "question": "二枚を比較", "image_1": red, "image_2": blue}]
            return [{**row, "image": blue}]
        if repo == "llm-jp/MECHA-ja":
            assert (split, config) == ("test", "v2")
            return [{**cv, "id": "m", "answer": [0, 2], "knowledge_type": "common"}]
        if repo == "llm-jp/jawildtext":
            assert split == "train"
            if config == "board_vqa":
                return [common]
            if config == "handwriting_ocr":
                return [{"image": red, "image_id": "hand", "polygons": [{"text": "猫"}, {"text": "犬"}]}]
            assert config == "receipt_kie"
            fields = {k: {"value": RECEIPT[k], "polygon_ids": ["x"]} for k in HEADERS}
            fields["line_items"] = [{k: {"value": v} for k, v in row.items()} for row in RECEIPT["line_items"]]
            return [{"image": red, "image_id": "bill", "fields": fields}]
        if repo == "xai-org/RealworldQA":
            return [{**common, "answer": "Yes"}]
        return [{**common, "question_id": 7}]

    monkeypatch.setattr(businessslidevqa_stockmark, "_prepare", lambda root: [
        Task(id="0", answer="赤", data={"question": "何色？", "images": [image]})])
    monkeypatch.setattr(sources, "jammeval", jam)
    monkeypatch.setattr(sources, "hf_dataset", hf)
    doc = tmp_path / "doc.jsonl"
    doc.write_text(json.dumps({"image": image, "question_id": 1, "question": "Color?", "answer": ["Red", "RED!"]}))
    human = tmp_path / "human.jsonl"
    human.write_text(json.dumps({"image": image, "question_id": -1, "question": "Value?", "answer": "100"}))
    archive = tmp_path / "ChartQA Dataset.zip"
    with zipfile.ZipFile(archive, "w") as z:
        prefix = "ChartQA Dataset/test/"
        z.writestr(prefix + "test_augmented.json", json.dumps([{"imgname": "z.png", "query": "How many?", "label": "0"}]))
        z.writestr(prefix + "png/z.png", png_bytes("blue"))
    monkeypatch.setattr(vqa_data, "_hf", lambda *args: str(archive))
    monkeypatch.setattr(vqa_data, "ensure", lambda name: str(human if name == "chartqa" else doc))


@pytest.mark.parametrize("name", suite.SUITES["all"])
def test_loader_to_grade(name, tiny, tmp_path):
    ds = get_dataset(name)
    tasks = ds.load()
    assert ds.needs_judge == (name not in suite.RULES)
    assert len(tasks) == (2 if name == "chartqa_relaxed" else 1)
    if name == "chartqa_relaxed":
        assert [t.category for t in tasks] == ["human", "augmented"]
    replies = {"cvqaja_direct": "Ａ", "jmmmu_verified": "A", "jmmmu_pro_ja": "A", "mechaja_v2_full": "C,A",
               "docvqa_anls": "red", "infovqa_anls": "red", "realworldqa_rule": "Yes.",
               "jawildtext_receipt": json.dumps(RECEIPT), "jawildtext_handwriting": "猫\r\n犬",
               "jawildtext_dense": r"read \boxed{赤}"}
    snap = {"tasks": [], "cases": []}
    for task in tasks:
        msg, = ds.prompt(task)
        assert len(msg.images) == (2 if name in ("jmmmu_verified", "jamultiimage") else 1)
        if name == "jmmmu_pro_ja":
            assert "red" not in msg.text
        snap["tasks"].append({"id": task.id, "prompt": msg.text, "images": len(msg.images)})
        for text, expected in [(replies.get(name, str(task.answer)), 1.0), ("?", 0.0)]:
            judge = FakeSampler("correct: yes" if expected else "correct: no")
            result = ds.verify_trial(task, trial(ds, task, FakeSampler(text), tmp_path), judge)
            assert result.reward == expected
            assert bool(judge.calls) == (ds.needs_judge and (name != "jawildtext_dense" or bool(expected)))
            if name == "jawildtext_dense" and expected:
                snap["judge_prompt"] = judge.calls[0][0].text
            snap["cases"].append([result.method, result.reward, result.details])
    if name in suite.RULES or name == "jawildtext_dense":
        golden.check("datasets_rules", name, snap)


@pytest.mark.parametrize(("name", "image_id"), [("jawildtext_receipt", 3057), ("jawildtext_handwriting", 86)])
def test_jawildtext_repeated_image_ids(tiny, monkeypatch, tmp_path, name, image_id):
    ds = get_dataset(name)
    row, = sources.hf_dataset("llm-jp/jawildtext", ds.revision, split="train", config=ds.hf_config)
    first = {**row, "image_id": image_id}
    other = {**row, "image_id": 1234}
    second = {**first, "image": {"bytes": png_bytes("blue"), "path": None}}
    if name == "jawildtext_receipt":
        second["fields"] = {**row["fields"], "store_name": {"value": "別の店", "polygon_ids": ["x"]}}
    else:
        second["polygons"] = [{"text": "別の手書き"}]
    rows = [first, other, second, first]
    monkeypatch.setattr(sources, "hf_dataset", lambda *args, **kwargs: rows)

    tasks = ds.load()
    assert [t.id for t in tasks] == [str(image_id), "1234", f"{image_id}-2", f"{image_id}-3"]
    assert [t.answer for t in tasks] == [ds.target(row) for row in rows]
    assert tasks[0].data["image"] != tasks[2].data["image"]
    assert tasks[0].data["image"] == tasks[3].data["image"]
    report = tmp_path / "readiness.json"
    counts = {name: len(rows)}
    datalock.write({"datasets": {name: {"missing": "initial preparation"}}})
    assert suite.prepare(counts, output=report)["new_locks"] == [name]
    assert datalock.entry(name)["n_tasks"] == len(rows)
    assert suite.prepare(counts, verify=True, output=report)["ready"]


def test_aliases_preserve_task_hashes(tiny):
    for name, origin in (("cvqaja_direct", "cvqaja"), ("docvqa_anls", "docvqa"), ("infovqa_anls", "infovqa"),
                         ("realworldqa_rule", "realworldqa"), ("jawildtext_dense", "jawildtext")):
        new, old = get_dataset(name), get_dataset(origin)
        assert new.revision == old.revision
        assert datalock.digest(new.load(), new.file_fields) == datalock.digest(old.load(), old.file_fields)


def test_distance_matches_dynamic_program():
    strings = ["".join(parts) for n in range(5) for parts in itertools.product("あb", repeat=n)]
    for a, b in itertools.product(strings, repeat=2):
        prev = list(range(len(b)+1))
        for i, x in enumerate(a):
            row = [i+1]
            for j, y in enumerate(b):
                row.append(min(row[-1]+1, prev[j+1]+1, prev[j]+int(x != y)))
            prev = row
        assert edit_distance(a, b) == prev[-1]
    assert edit_distance("あ"*300, "あ"*299+"い") == 1
    assert score_anls(Task("d", answer=["abc", "12"]), "13")[0] == 0.5
    assert score_anls(Task("d", answer=["abc"]), "a")[0] == 0
    assert score_ocr(Task("h", answer="Ａ　Ｂ"), "A B")[0] == 1
    assert score_ocr(Task("h", answer="猫"), "abce")[0] == 0


@pytest.mark.parametrize(("ref", "pred", "valid"), [
    ("-100", "-105", True), ("0", "0.0", True), ("0", "0.001", False), ("20%", "0.21", True),
    ("100", "105.01", False), ("yes", "YES", True), ("2", "NaN", False), ("2", "2 or 3", False)])
def test_chart(ref, pred, valid):
    assert score_chart(Task("test", answer=ref), pred)[0] == float(valid)


def test_parse_failures(tiny, tmp_path):
    task = Task("m", data={"letters": ["A", "B", "C"], "multiple": True}, answer=["A", "C"])
    for bad in ("", "D", "A", "A,C,C", "A or C", "A,C,B"):
        assert score_options(task, bad)[0] == 0
    assert _final_box(r"\boxed{A} then \boxed{x_{y}}") == "x_{y}"
    assert _final_box(r"\boxed{A} then \boxed{B") is None
    ds = get_dataset("jawildtext_dense")
    item, = ds.load()
    result = ds.verify_trial(item, trial(ds, item, FakeSampler(r"\boxed{犬}"), tmp_path), FakeSampler("??"))
    assert result.reward is None and result.cause == "judge_failed"


def test_receipt_scoring():
    task = Task("bill", answer=RECEIPT)
    for bad in ("{", "[]", '{"a":1,"a":1}', '{"a":NaN}'):
        assert score_receipt(task, bad)[0] == 0
    pred = RECEIPT | {"total_amount": "￥１，０８０円"}
    assert score_receipt(task, json.dumps(pred))[0] == 1
    pred = RECEIPT | {"line_items": RECEIPT["line_items"][:1]}
    score, _, details = score_receipt(task, json.dumps(pred))
    assert score == pytest.approx(10/12) and details["missing"] == 2
    pred = RECEIPT | {"total_amount": "80円", "tax_amount": "1,080円"}
    details = score_receipt(task, json.dumps(pred))[2]
    assert details["possible_total_tax_swap"] and not details["field_correct"]["tax_amount"]
    assert "time" not in details["field_correct"]


@pytest.mark.parametrize("tag", ["json", "JSON", ""])
def test_receipt_fences(tag):
    task = Task("bill", answer=RECEIPT)
    body = json.dumps(RECEIPT, ensure_ascii=False, indent=2)
    raw_score, _, raw = score_receipt(task, body)
    assert raw["json_valid"] and not raw["fenced_json"]
    score, extracted, details = score_receipt(task, f"  ```{tag}\r\n{body}\r\n```\n")
    assert score == raw_score == 1 and extracted == body
    assert details == {**raw, "json_valid": False, "fenced_json": True}
    # JSON numbers can match string references even though the prompt asks for strings.
    numeric = RECEIPT | {"line_items": [{"item_name": "茶", "item_price": 540}] * 2}
    score, _, details = score_receipt(task, f"```{tag}\n{json.dumps(numeric)}\n```")
    assert score == 1 and details["fenced_json"] and not details["schema_valid"]


def test_receipt_rejects_ambiguous_or_invalid_fences():
    task = Task("bill", answer=RECEIPT)
    body = json.dumps(RECEIPT)
    block = f"```json\n{body}\n```"
    invalid = ["[]", "null", body[:-1], body + body, '{"store_name":"x","store_name":"東京屋"}',
               '{"store_name":"東京屋","other":NaN}', '{"store_name":"東京屋","other":Infinity}']
    for response in [block[:-3], "Here\n" + block, block + "\nDone", block + "\n" + block,
                     block.replace("json", "python"), *(f"```json\n{x}\n```" for x in invalid)]:
        score, extracted, details = score_receipt(task, response)
        assert score == 0 and extracted is None
        assert not details["fenced_json"] and not details["json_valid"] and not details["schema_valid"]


def test_receipt_regrade(tiny, job_env, capsys):
    name = "jawildtext_receipt"
    ds = get_dataset(name)
    datalock.write({"datasets": {name: {"revision": ds.revision, **datalock.digest(ds.load(), ds.file_fields)}}})
    body = json.dumps(RECEIPT)
    block = f"```json\n{body}\n```"
    replies = iter([body, block, Response(text=block, finish_reason="length")])
    sampler = job_env["sampler"] = FakeSampler(lambda _: next(replies))
    assert job_env["run"]("-d", name, "-k", "3", "--generate-only") == 0
    st = job_env["store"]()
    trials = [Path(st.trials_path(name, k)) for k in (1, 2, 3)]
    before = [p.read_bytes() for p in trials]
    args = ["grade", st.dir, "--suite", "rules", "-d", name]
    assert suite.main(args) == 0
    old, grades = st.read_verification(name)
    assert grades[2][0].extracted == body
    assert grades[3][0].cause == "budget_exhausted" and grades[3][0].reward == 0
    assert suite.main(args) == 0
    assert "strict_f1=0.3333  f1=0.6667" in capsys.readouterr().out
    report = suite.read_dataset(st, name)
    assert report["receipt_summary"] == {"scored": 3, "raw_json": 1, "fenced_objects": 1, "schema_valid": 2,
                                         "strict_f1": 1 / 3, "f1": 2 / 3}
    assert report["verification"] != old and st.read_verification(name, old)[1] == grades
    assert [p.read_bytes() for p in trials] == before and len(sampler.calls) == 3
    assert not st.check()


def test_model_configurations():
    judge = registry.make_sampler(registry.resolve("vllm/openai/gpt-oss-20b", max_output_tokens=1024))
    assert judge.request_body()["reasoning_effort"] == "low"
    assert sum(suite.SUITES["all"].values()) == 25151
    assert len(suite.RULES) == 10


@pytest.mark.parametrize("provider", ["vllm", "hf"])
def test_generate_command(monkeypatch, provider):
    model = f"{provider}/example/vision-model"
    options = []
    if provider == "vllm":
        monkeypatch.setitem(registry.FAMILIES, "example", {
            "efforts": ("none", "high"), "effort_field": "template_toggle", "effort_key": "enable_thinking",
            "sampling": {"presence_penalty": 0.5},
        })
        options = ["--preset", "example", "--effort", "none", "-n", "12", "--image-workers", "3",
                   "--model-arg", "presence_penalty=0",
                   "--model-arg", "repetition_penalty=1.1"]
    else:
        monkeypatch.setitem(registry.PRESETS, model, {})

    def inspect(argv):
        assert sources.is_cache_only()
        cfg = cli.build_config(cli.make_parser().parse_args(argv))
        assert cfg["generate_only"] and cfg["n_attempts"] == 1 and cfg["n_tasks"] == 2
        assert (cfg["n_concurrent"], cfg["image_workers"]) == ((12, 3) if provider == "vllm" else (4, 0))
        assert cfg["datasets"] == list(suite.SUITES["all"])
        spec = runner.sampler_spec(cfg)
        assert spec.provider == provider and spec.sampling["temperature"] == 0
        assert spec.max_output_tokens == 4096
        if provider == "vllm":
            body = registry.make_sampler(spec).request_body()
            assert body["chat_template_kwargs"]["enable_thinking"] is False
            assert body["presence_penalty"] == 0 and body["repetition_penalty"] == 1.1
        return 0

    monkeypatch.setattr(cli, "main", inspect)
    assert suite.main(["generate", "--model", model, "--limit", "2", "--server", "s.json",
                       "--job-name", "smoke", *options]) == 0


@pytest.mark.parametrize("args", [["--n-concurrent", "0"], ["--image-workers", "-1"]])
def test_invalid_parallelism(args):
    with pytest.raises(SystemExit):
        suite.main(["generate", "--model", "vllm/example", "--server", "m.json", "--job-name", "test", *args])


def test_prefetch_and_resume(tiny, job_env):
    names = ["jmmmu_verified", "chartqa_relaxed"]
    entries, paths = {}, []
    for name in names:
        ds = get_dataset(name)
        tasks = ds.load()
        entries[name] = {"revision": ds.revision, **datalock.digest(tasks, ds.file_fields)}
        paths.extend(p.path for task in tasks for msg in ds.prompt(task) for p in msg.images)
    datalock.write({"datasets": entries})
    sampler = job_env["sampler"] = FakeSampler()
    seen = []

    def prepare(path):
        assert threading.current_thread().name.startswith("image")
        seen.append(path)

    sampler.prefetch_image = prepare
    args = ["-d", ",".join(names), "-k", "1", "--generate-only"]
    assert job_env["run"](*args, "-n", "2", "--image-workers", "2") == 0
    st = job_env["store"]()
    assert sorted(seen) == sorted(paths)
    assert st.read_lock()["sessions"][0]["runtime"]["image_workers"] == 2
    for name in names:
        for result in st.read_trials(name, 1):
            assert result.trajectory.extra["image_wait_seconds"] >= 0
            assert result.trajectory.extra["image_prefetch_seconds"] >= 0
    assert not st.check()
    # Runtime-only settings may change. A completed attempt should not be prefetched again.
    assert job_env["run"](*args, "--image-workers", "1") == 0
    assert len(sampler.calls) == 3 and sorted(seen) == sorted(paths)


def test_cross_format_alignment():
    a = {"items": {"x": 1, "y": 1, "z": 1, "w": 0}, "reference_options": {"x": "A", "y": "C", "w": "B"}}
    b = {"items": {"x": 0, "y": 0, "w": 1}, "reference_options": {"x": "A", "y": "B", "w": "B"}}
    result = suite.jmmmu_formats(a, b)
    assert result["aligned"] == 2 and result["standard_only_rate"] == 0.5
    assert result["standard_only"] == ["x"] and result["vision_only"] == ["w"]
    assert result["unpaired"] == ["z"] and result["unverified_or_different_answers"] == ["y"]


def test_preparation_is_atomic(tiny, data_lock):
    datalock.write({"datasets": {"chartqa_relaxed": {"missing": "pending"}}})
    before = data_lock.read_bytes()
    with pytest.raises(ValueError, match="unexpected count"):
        suite.prepare({"chartqa_relaxed": 3})
    assert data_lock.read_bytes() == before
    suite.prepare({"chartqa_relaxed": 2})
    assert datalock.entry("chartqa_relaxed")["n_tasks"] == 2


def test_full_job_cycle(tiny, tmp_path, job_env, monkeypatch):
    monkeypatch.setattr(compare, "_commit_time", lambda *a: 1)
    names = suite.SUITES["all"]
    entries = {}
    for name in names:
        ds = get_dataset(name)
        entries[name] = {"revision": ds.revision, **datalock.digest(ds.load(), ds.file_fields)}
    datalock.write({"datasets": entries})
    for label, reply in (("base", "?"), ("new", "A")):
        job_env["sampler"] = FakeSampler(reply)
        options = []
        if label == "new":
            from simple_evals_mm.samplers.openai_chat import OpenAIChatSampler
            job_env["sampler"].prefetch_image = OpenAIChatSampler(job_env["sampler"].spec).prefetch_image
            options = ["--image-workers", "4", "-n", "16"]
        assert job_env["run"]("-d", ",".join(names), "-k", "1", "--generate-only", *options, name=label) == 0
        job = job_env["store"](label).dir
        n = len(job_env["sampler"].calls)
        assert n == 20
        for group in ("rules", "qa", "dense"):
            assert suite.grade(job, group, None if group == "rules" else "sglang/judge") == 0
        assert len(job_env["sampler"].calls) == n
    paths = [job_env["store"](label).dir for label in ("base", "new")]
    doc = suite.report(paths, names)
    assert len(doc["paired"]) == 19 and doc["paired"]["cvqaja_direct"]["delta"] == 1
    assert doc["jobs"][0]["jawildtext"] == 0
    assert doc["jobs"][1]["jmmmu_formats"]["aligned"] == 1
    report = doc["jobs"][0]["datasets"]["jawildtext_receipt"]
    assert not report["full_dataset"] and "finish_reason" in report["receipts"][0]
    assert json.loads(json.dumps(doc))["paired"]["jmmmu_verified"]["counts"]["candidate_only"] == 1
    with pytest.raises(ValueError, match="missing"):
        suite.report(paths, {"other": 1})


def test_prepare_all_then_verify(tiny, data_lock, tmp_path):
    # Use real loaders with tiny source fixtures. Leave only DocVQA pre-locked, as its source
    # archive is discarded by the builder and re-locking it without a pin would fetch it again.
    names = suite.SUITES["all"]
    counts = {name: 2 if name == "chartqa_relaxed" else 1 for name in names}
    ds = get_dataset("docvqa_anls")
    pin = {"revision": ds.revision, **datalock.digest(ds.load(), ds.file_fields)}
    datalock.write({"datasets": {ds.name: pin, "other": {"missing": "untouched"}}})
    report = tmp_path / "result.json"
    result = suite.prepare(counts, output=report)
    assert result["ready"] and len(result["new_locks"]) == 18
    assert result["datasets"]["jamultiimage"]["images"] == 2
    assert datalock.entry(ds.name) == pin and datalock.entry("other") == {"missing": "untouched"}
    before = data_lock.read_bytes()
    verified = suite.prepare(counts, verify=True, output=report)
    assert verified["ready"] and verified["questions"] == 20 and not verified["new_locks"]
    assert json.loads(report.read_text()) == verified and data_lock.read_bytes() == before
    # Existing locks are checked against the data too. Multiple failures are reported in one pass.
    (tmp_path / "data" / "doc.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cannot decode"):
        suite.prepare(counts, output=report)
    failed = json.loads(report.read_text())
    assert not failed["ready"] and len(failed["errors"]) >= 3
    assert failed["datasets"]["ccocrjavqa"]["status"] == "ready"
    assert data_lock.read_bytes() == before


def test_mirror_selection_and_plan(capsys):
    assert suite.main(["plan", "--slides", "mirror"]) == 0
    assert "25147 questions" in capsys.readouterr().out
    assert suite.main(["plan"]) == 0
    assert "25151 questions" in capsys.readouterr().out
    mirror = suite.selection("qa", "mirror")
    assert mirror["businessslidevqa"] == 216 and suite.STOCKMARK not in mirror
    assert suite.selection("all", "stockmark", [suite.STOCKMARK]) == {suite.STOCKMARK: 220}
    with pytest.raises(ValueError, match="not in selected suite"):
        suite.main(["prepare", "--suite", "rules", "-d", "jdocqa"])


def test_defer_slides(capsys, monkeypatch, tmp_path):
    skip = ["--slides", "skip"]
    assert suite.main(["plan", *skip]) == 0
    assert "18 datasets, 24931 questions" in capsys.readouterr().out
    assert suite.selection("rules", "skip") == suite.RULES
    assert suite.selection("dense", "skip") == suite.DENSE
    assert suite.STOCKMARK in suite.selection("all")
    with pytest.raises(ValueError, match="not in selected suite"):
        suite.main(["prepare", *skip, "-d", suite.STOCKMARK])
    jobs = []
    monkeypatch.setattr(cli, "main", lambda argv: jobs.append(argv) or 0)
    output = tmp_path / "report.json"
    monkeypatch.setattr(suite, "report", lambda paths, datasets: datasets)
    for options, names in [(skip, [d for d in suite.SUITES["all"] if d != suite.STOCKMARK]),
                           (["-d", suite.STOCKMARK], [suite.STOCKMARK])]:
        assert suite.main(["generate", "--model", "vllm/example", "--server", "s.json",
                           "--job-name", "example", *options]) == 0
        argv = jobs.pop()
        assert argv[argv.index("-d") + 1].split(",") == names
        monkeypatch.setattr(suite.JobStore, "datasets", lambda self: names)
        assert suite.main(["grade", "jobs/example", "--suite", "qa", "--judge", "sglang/judge", *options]) == 0
        argv = jobs.pop()
        assert argv[argv.index("-d") + 1].split(",") == [d for d in names if d in suite.QA]
        assert suite.main(["report", "jobs/example", "--output", str(output), *options]) == 0
        assert list(json.loads(output.read_text())) == names


def test_offline_guards(tmp_path, monkeypatch):
    from simple_evals_mm.errors import SetupError

    monkeypatch.setattr(sources, "_load_cached_commit", lambda *a: "cached")
    with sources.cache_only():
        assert sources.load_hf("x/y", split="test", revision="a"*40) == "cached"
        for run in (lambda: sources.download_jammeval("x", str(tmp_path / "jam"), "a"*40),
                    lambda: sources.ensure_local_data(str(tmp_path / "missing"), lambda p: pytest.fail("built")),
                    lambda: sources._get_stream("https://example.invalid/data")):
            with pytest.raises(SetupError, match="prepared cache"):
                run()
    assert not sources.is_cache_only()


def test_verify_never_creates_lock(data_lock, tmp_path):
    datalock.write({"datasets": {suite.STOCKMARK: {"missing": "pending"}}})
    before = data_lock.read_bytes()
    with pytest.raises(ValueError, match="no lock entry"):
        suite.main(["verify", "-d", suite.STOCKMARK, "--output", str(tmp_path / "report.json")])
    assert data_lock.read_bytes() == before


def test_bad_existing_lock_blocks_new_entries(tiny, data_lock, tmp_path):
    datalock.write({"datasets": {"chartqa_relaxed": {"missing": "pending"},
                                 "cvqaja_direct": {"revision": get_dataset("cvqaja_direct").revision,
                                                   "n_tasks": 1, "tasks_sha256": "0" * 64}}})
    before = data_lock.read_bytes()
    output = tmp_path / "failed.json"
    with pytest.raises(ValueError, match="tasks_sha256"):
        suite.prepare({"chartqa_relaxed": 2, "cvqaja_direct": 1}, output=output)
    report = json.loads(output.read_text())
    assert report["datasets"]["chartqa_relaxed"]["status"] == "validated" and not report["ready"]
    assert data_lock.read_bytes() == before


@pytest.mark.parametrize("group", ["qa", "dense"])
def test_custom_judge_job(tiny, job_env, monkeypatch, tmp_path, capsys, group):
    import os

    import httpx

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("OTHER_API_KEY", raising=False)
    monkeypatch.setenv("JUDGE_API_KEY", "dummy-unused")
    key = "dummy-grading-key"
    (tmp_path / ".env").write_text(f"OTHER_API_KEY={key}\n")
    root = "https://judge.example.test/v1"
    opts = ["--judge-model", "org/custom", "--judge-base-url", root, "--judge-api-key-name", "OTHER_API_KEY"]
    seen = []

    def handle(self, request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "correct: yes"}}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    names = suite.SUITES[group]
    entries = {}
    for name in names:
        ds = get_dataset(name)
        entries[name] = {"revision": ds.revision, **datalock.digest(ds.load(), ds.file_fields)}
    datalock.write({"datasets": entries})
    job_env["sampler"] = FakeSampler(r"\boxed{赤}")
    args = ["-d", ",".join(names), "-k", "1"]
    assert job_env["run"](*args, *opts, "--dry-run", "--json") == 0
    output = capsys.readouterr()
    assert key not in output.out + output.err
    plan = json.loads(output.out)["judge"]
    assert plan["base_url_from"] == "--judge-base-url"
    assert plan["config"]["base_url"] == root and plan["api_key_set"]
    assert not seen
    st = job_env["store"]()
    if group == "dense":
        assert job_env["run"](*args, *opts) == 0
        assert job_env["sem"]("job", "regrade", st.dir) == 2
        assert job_env["sem"]("job", "resume", "-p", st.dir) == 2
        assert job_env["sem"]("job", "resume", "-p", st.dir, *opts) == 0
    else:
        assert job_env["run"](*args, "--generate-only") == 0
        assert not seen
        assert suite.main(["grade", st.dir, "--suite", group, "--judge", *opts[1:]]) == 0
    assert len(job_env["sampler"].calls) == len(names)
    assert len(seen) >= len(names)
    for request in seen:
        assert str(request.url) == root + "/chat/completions"
        assert request.headers["authorization"] == "Bearer " + key
        assert json.loads(request.content)["model"] == "org/custom"
    for name in names:
        assert st.read_verification_meta(name)["judge"]["base_url"] == root
        assert st.read_verification(name)[1][1][0].reward == 1
    output = capsys.readouterr()
    assert key not in output.out + output.err
    assert all(key.encode() not in p.read_bytes() for p in (tmp_path / "jobs").rglob("*") if p.is_file())


def test_rules_refuse_custom_judge():
    with pytest.raises(ValueError, match="only for qa and dense"):
        suite.main(["grade", "jobs/example", "--suite", "rules", "--judge-base-url", "https://example.test/v1"])
