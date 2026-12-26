"""Exercise the original Stockmark path without publisher traffic or model calls."""

import hashlib
import io
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
import requests
from PIL import Image

from scripts import stockmark_recovery as recovery
from scripts import vlm_suite as suite
from simple_evals_mm import datalock, dataset_admin, sources
from simple_evals_mm.dataset import get_dataset
from simple_evals_mm.errors import SetupError
from simple_evals_mm.tasks import businessslidevqa_stockmark as slides
from simple_evals_mm.tasks import pdf_utils as pdf
from tests import golden
from tests.fakes import FakeSampler, png_bytes, trial

URL = "https://example.org/ir/2025.pdf"
OTHER = "https://example.org/ir/2026.pdf"
COMMIT = "a" * 40
NAME = slides.NAME
QA = f"{slides.RAW}{COMMIT}/vqa.json"
URLS = f"{slides.RAW}{COMMIT}/pdf_urls.txt"


def document(color):
    buf = io.BytesIO()
    Image.new("RGB", (72, 72), color).save(buf, format="PDF", save_all=True,
                                          append_images=[Image.new("RGB", (72, 72), "blue")])
    return buf.getvalue()


def filename(data, page):
    return f"{hashlib.sha256(data).hexdigest()}_page_{page:03d}.png"


@pytest.fixture
def stockmark(tmp_path, monkeypatch, data_lock):
    monkeypatch.setenv("SEM_DATA_DIR", str(tmp_path))
    datalock.write({"datasets": {NAME: {"missing": "pending"}}})
    files = {URL: document("red"), OTHER: document("green"), URLS: f"{URL}\n{OTHER}\n{URL}\n".encode()}
    images = [filename(URL.encode(), 1), filename(URL.encode(), 2), filename(OTHER.encode(), 1)]
    rows = [{"question_id": i, "image type": "表", "question": f"何色ですか？ {i}", "answer": "赤",
             "image": images[i % 3]} for i in range(220)]
    files[QA] = json.dumps(rows).encode()
    calls, renders = Counter(), []

    def get(url, **kwargs):
        calls[url] += 1
        if isinstance(files[url], Exception):
            raise files[url]
        response = requests.Response()
        response.status_code = 200
        response._content = files[url]
        response._content_consumed = True
        return response

    def poppler(args):
        if args == ["-v"]:
            return "pdftoppm version test"
        page = int(args[1])
        assert args[:-2] == ["-f", str(page), "-l", str(page), "-singlefile", "-r", "200", "-png"]
        assert Path(args[-2]).read_bytes().startswith(b"%PDF")
        renders.append(page)
        Path(args[-1]).with_suffix(".png").write_bytes(png_bytes("red" if page == 1 else "blue"))

    monkeypatch.setattr(dataset_admin, "latest_git", lambda repo: COMMIT)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(pdf, "_poppler", poppler)
    monkeypatch.setattr(pdf.time, "sleep", lambda seconds: None)
    return files, calls, renders, tmp_path / NAME


def test_stockmark_full_cycle(stockmark, data_lock, tmp_path, monkeypatch):
    files, calls, renders, root = stockmark
    assert suite.main(["prepare", "-d", NAME]) == 0
    assert calls == Counter({k: 1 for k in files}) and renders == [1, 2, 1]
    assert datalock.entry(NAME)["n_tasks"] == 220
    assert {s["url"] for s in datalock.entry(NAME)["sources"]} == set(files)
    state = json.loads((root / "manifest.json").read_text())
    assert state["commit"] == COMMIT and state["complete"] and len(state["pages"]) == 3
    assert json.loads((root / "failed.json").read_text()) == {"failures": [], "unresolved": {}}
    before = data_lock.read_bytes()
    monkeypatch.setattr(pdf, "_poppler", lambda args: pytest.fail("cache hit must not invoke Poppler"))
    monkeypatch.setattr(dataset_admin, "latest_git", lambda repo: pytest.fail("already pinned"))
    assert suite.main(["verify", "-d", NAME]) == 0
    assert suite.main(["prepare", "-d", NAME]) == 0
    assert data_lock.read_bytes() == before
    assert calls == Counter({k: 1 for k in files})
    ds = get_dataset(NAME)
    tasks = ds.load()
    assert len(tasks) == 220 and tasks[0].category == "表" and tasks[1].data["page"] == 2
    assert tasks[0].data["images"] == tasks[3].data["images"]
    assert dataset_admin.download([NAME])[NAME].startswith("ok (220")
    assert dataset_admin.lock([NAME], check=True, shared=False)[1] == 0
    item = tasks[0]
    prompt, = ds.prompt(item)
    judge = FakeSampler("correct: yes")
    result = ds.verify_trial(item, trial(ds, item, FakeSampler("赤"), tmp_path), judge)
    assert result.reward == 1 and len(judge.calls) == 1
    golden.check("datasets_judge", NAME, {"prompt": prompt.text, "images": len(prompt.images),
                                          "id": item.id, "reward": result.reward, "method": result.method})


def test_resume_after_missing_pdf(stockmark, data_lock):
    files, calls, renders, root = stockmark
    original = data_lock.read_bytes()
    doc = files[URL]
    files[URL] = requests.HTTPError("404", response=type("Response", (), {"status_code": 404})())
    with pytest.raises(ValueError, match="404"):
        suite.prepare({NAME: 220})
    assert calls[URL] == 1 and renders == [1] and data_lock.read_bytes() == original
    errors = json.loads((root / "failed.json").read_text())
    assert "0" in errors["failures"][0]["question_ids"] and len(errors["unresolved"]) == 2
    assert not list(root.rglob("*.part"))
    files[URL] = doc
    assert suite.prepare({NAME: 220})["ready"]
    assert calls[URL] == 2 and calls[OTHER] == 1 and renders == [1, 1, 2]


def test_recover_reviewed_copy_offline(stockmark, data_lock, capsys):
    files, calls, renders, root = stockmark
    doc = files[URL]
    files[URL] = b"<html>moved</html>"
    before = data_lock.read_bytes()
    with pytest.raises(ValueError, match="expected a PDF"):
        suite.prepare({NAME: 220})
    assert recovery.main([]) == 0
    out = capsys.readouterr().out
    assert "2025.pdf" in out and "p. 1  Q0" in out and "p. 2  Q1" in out and OTHER not in out
    folder = root / "recovery"
    folder.mkdir()
    source = folder / "2025.pdf"
    source.write_bytes(doc)
    dest = root / "pdfs" / (hashlib.sha256(URL.encode()).hexdigest() + ".pdf")
    assert recovery.main([]) == 0
    assert not dest.exists() and renders == [1, 1, 2]
    assert recovery.main(["--apply"]) == 0
    source.write_bytes(files[OTHER])
    assert recovery.main(["--apply"]) == 0
    assert dest.read_bytes() == doc and data_lock.read_bytes() == before
    assert suite.prepare({NAME: 220})["ready"]
    assert suite.prepare({NAME: 220}, verify=True)["ready"]
    assert calls == Counter({k: 1 for k in files})
    assert datalock.expected_source(URL)["sha256"] == hashlib.sha256(doc).hexdigest()


def test_recovery_rejects_wrong_copy(stockmark, data_lock, tmp_path, monkeypatch, capsys):
    files, calls, _, root = stockmark
    suite.prepare({NAME: 220})
    before = data_lock.read_bytes()
    dest = root / "pdfs" / (hashlib.sha256(URL.encode()).hexdigest() + ".pdf")
    dest.unlink()
    doc = files[URL]
    files[URL] = b"<html>removed</html>"
    with pytest.raises(ValueError, match="expected a PDF"):
        suite.prepare({NAME: 220})
    args = ["--pdf-dir", str(tmp_path), "--apply"]
    source = tmp_path / "2025.pdf"
    for content, message in ((files[URL], "expected a PDF"), (files[OTHER], "SHA-256 differs")):
        source.write_bytes(content)
        assert recovery.main(args) == 1
        assert message in capsys.readouterr().err and not dest.exists()
    source.write_bytes(doc)
    monkeypatch.setattr(pdf, "_poppler", lambda args: None)
    assert recovery.main(args) == 1
    assert "no page" in capsys.readouterr().err and not dest.exists()
    assert data_lock.read_bytes() == before and calls[URL] == 2


def test_recovery_ambiguous_filenames(stockmark, tmp_path):
    files, _, _, root = stockmark
    other = "https://example.org/other/2025.pdf"
    files[URLS] += other.encode() + b"\n"
    doc = files[URL]
    files[URL] = b"not a PDF"
    with pytest.raises(ValueError, match="expected a PDF"):
        suite.prepare({NAME: 220})
    args = ["--pdf-dir", str(tmp_path), "--apply"]
    source = tmp_path / "2025.pdf"
    source.write_bytes(doc)
    key = hashlib.sha256(URL.encode()).hexdigest()
    dest = root / "pdfs" / f"{key}.pdf"
    assert recovery.main(args) == 0 and not dest.exists()
    source.rename(tmp_path / dest.name)
    assert recovery.main(args) == 0 and dest.read_bytes() == doc


def test_transient_failure_retry(stockmark):
    files, calls, _, _ = stockmark
    files[URL] = requests.Timeout("offline")
    with pytest.raises(ValueError, match="offline"):
        suite.prepare({NAME: 220})
    assert calls[URL] == 3


@pytest.mark.parametrize("bad", [b"<html>redirect</html>", b"%PDF-1.7\ntruncated"])
def test_invalid_download_not_cached(stockmark, bad, data_lock):
    files, _, _, root = stockmark
    files[URL] = bad
    with pytest.raises(ValueError, match="PDF"):
        suite.prepare({NAME: 220})
    assert len(list((root / "pdfs").glob("*.pdf"))) == 1
    assert "missing" in datalock.entry(NAME)


@pytest.mark.parametrize("field,value", [("image", "../escape.png"), ("question_id", 1), ("answer", "")])
def test_malformed_metadata(stockmark, field, value):
    files, calls, _, root = stockmark
    rows = json.loads(files[QA])
    rows[0][field] = value
    files[QA] = json.dumps(rows).encode()
    with pytest.raises(ValueError, match="preparation errors"):
        suite.prepare({NAME: 220})
    assert not calls[URL] and (root / "failed.json").is_file()


def test_cache_corruption_stockmark(stockmark, data_lock):
    files, calls, renders, root = stockmark
    suite.prepare({NAME: 220})
    original = data_lock.read_bytes()
    (root / "images" / filename(URL.encode(), 1)).write_bytes(b"bad")
    with pytest.raises(ValueError, match="rendered Stockmark page"):
        suite.prepare({NAME: 220}, verify=True)
    assert renders == [1, 2, 1]
    suite.prepare({NAME: 220})
    assert renders == [1, 2, 1, 1]
    next((root / "pdfs").glob("*.pdf")).write_bytes(document("yellow"))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        suite.prepare({NAME: 220})
    assert data_lock.read_bytes() == original and calls == Counter({k: 1 for k in files})


def test_unmatched_pages_refuse_full_lock(stockmark):
    files, calls, _, root = stockmark
    rows = json.loads(files[QA])
    rows[0]["image"] = filename(b"unknown", 4)
    files[QA] = json.dumps(rows).encode()
    with pytest.raises(ValueError, match="no matching PDF URL"):
        suite.prepare({NAME: 220})
    assert not calls[URL] and not calls[OTHER]
    assert json.loads((root / "failed.json").read_text())["unresolved"] == {rows[0]["image"]: ["0"]}


def test_no_rendered_file_is_a_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(pdf, "_poppler", lambda args: "")
    with pytest.raises(SetupError, match="no page"):
        pdf.render_page(tmp_path / "d.pdf", 3, tmp_path / "result.png")
    assert not (tmp_path / "result.png").exists()


@pytest.mark.skipif(not shutil.which("pdftoppm"), reason="optional Poppler integration")
def test_real_poppler(tmp_path):
    path = tmp_path / "slide.pdf"
    path.write_bytes(document("red"))
    dest = tmp_path / "page.png"
    info = pdf.render_page(path, 2, dest)
    assert info["size"] == [200, 200] and sources.sha256_file(str(dest)) == info["sha256"]
    with Image.open(dest) as image:
        assert image.getpixel((100, 100))[2] > 240
