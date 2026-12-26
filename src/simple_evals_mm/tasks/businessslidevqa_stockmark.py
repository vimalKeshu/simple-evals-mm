"""Stockmark's 220 public QA pairs and locally rendered publisher PDFs.

The two metadata source URLs in datasets.lock include a resolved GitHub commit.
PDF URLs are mutable. Their byte digests and the rendered task digest are locked too.
"""

import fcntl
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from simple_evals_mm import datalock, sources
from simple_evals_mm.dataset import check_unique
from simple_evals_mm.errors import SetupError
from simple_evals_mm.models import Task
from simple_evals_mm.tasks import pdf_utils as pdf
from simple_evals_mm.tasks.businessslidevqa import BusinessSlideVQA

NAME = "businessslidevqa_stockmark"
REPO = "stockmarkteam/business-slide-questions"
RAW = f"https://raw.githubusercontent.com/{REPO}/"
PAGE = re.compile(r"([a-f0-9]{64})_page_(\d{3,})\.png")
EXPECTED = 220


class IncompleteSlides(SetupError):
    """The structured record of per-document failures has already been written."""


def _commit(root: Path) -> str:
    """Resolve once on first preparation. A committed lock always takes precedence over the local cache."""
    from simple_evals_mm.dataset_admin import latest_git

    entry = datalock.entry(NAME) or {}
    pins = {s["url"][len(RAW):].split("/")[0] for s in entry.get("sources", []) if s["url"].startswith(RAW)}
    cache = root / "revision.json"
    if pins:
        if len(pins) != 1:
            raise SetupError("conflicting Stockmark revisions in datasets.lock")
        commit, = pins
    elif entry.get("tasks_sha256"):
        raise SetupError("Stockmark lock has no metadata revision")
    elif cache.exists():
        commit = json.loads(cache.read_text(encoding="utf-8"))
    else:
        sources.require_online(REPO)
        commit = latest_git(REPO)
    if not isinstance(commit, str) or not re.fullmatch("[a-f0-9]{40}", commit):
        raise SetupError("invalid Stockmark git commit")
    if not cache.exists() and not sources.is_cache_only():
        pdf.atomic_json(cache, commit)
    return commit


def _metadata(root: Path, state: dict) -> tuple[list, list[str]]:
    folder = root / "metadata" / state["commit"]
    for filename in ("vqa.json", "pdf_urls.txt"):
        url = RAW + state["commit"] + "/" + filename
        sha = pdf.fetch_file(url, folder / filename)
        if state["metadata"].setdefault(filename, sha) != sha:
            raise SetupError(f"cached {filename} changed within a pinned commit")
    rows = json.loads((folder / "vqa.json").read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or len(rows) != EXPECTED:
        raise SetupError(f"expected {EXPECTED} Stockmark questions in vqa.json")
    ids = set()
    for row in rows:
        key = row.get("question_id")
        if key is None or not str(key).strip() or str(key) in ids:
            raise SetupError(f"missing or duplicate Stockmark question_id {key!r}")
        ids.add(str(key))
        match = PAGE.fullmatch(row["image"])
        if not match or not int(match[2]):
            raise SetupError(f"bad page filename for question {key}")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("question", "answer")):
            raise SetupError(f"missing question or reference for {key}")
    urls = []
    for line in (folder / "pdf_urls.txt").read_text(encoding="utf-8-sig").splitlines():
        url = line.strip()
        if not url or url.startswith("#"):
            continue
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
            raise SetupError(f"invalid PDF URL in pdf_urls.txt: {url!r}")
        urls.append(url)
    if not urls:
        raise SetupError("empty pdf_urls.txt")
    return rows, list(dict.fromkeys(urls))


def _prepare(root: Path) -> list[Task]:
    manifest = root / "manifest.json"
    commit = _commit(root)
    state = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if state.get("commit") != commit:
        state = {"commit": commit, "metadata": {}, "documents": {}, "pages": {}}
    rows, urls = _metadata(root, state)
    readonly = sources.is_cache_only()
    if readonly and not state.get("complete"):
        raise SetupError("Stockmark manifest missing or incomplete. Run prepare first.")
    wanted = defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = row["image"]
        wanted[PAGE.fullmatch(name)[1]][name].append(str(row["question_id"]))
    # Stockmark PNG basenames use the SHA-256 of the exact URL, not its position in pdf_urls.txt.
    by_url = {hashlib.sha256(u.encode()).hexdigest(): u for u in urls}
    unmatched = {image: ids for key in wanted.keys() - by_url.keys() for image, ids in wanted[key].items()}
    if unmatched:
        if not readonly:
            pdf.atomic_json(root / "failed.json", {"failures": [], "unresolved": unmatched})
        n = sum(map(len, unmatched.values()))
        raise IncompleteSlides(f"Stockmark: {n}/{len(rows)} questions have no matching PDF URL. "
                               f"Check {root / 'failed.json'}")
    failures, done = [], set()
    version = None
    if not readonly and not state["pages"]:
        version = pdf.renderer()
    for url_key, pages in wanted.items():
        url = by_url[url_key]
        path = root / "pdfs" / f"{url_key}.pdf"
        try:
            sha = pdf.fetch_file(url, path, pdf=True)
            previous = state["documents"].get(url_key)
            if previous and previous["sha256"] != sha:
                raise SetupError("PDF bytes changed since the previous preparation")
            state["documents"][url_key] = {"url": url, "sha256": sha}
            for image, ids in pages.items():
                page = int(PAGE.fullmatch(image)[2])
                dest = root / "images" / image
                cached = state["pages"].get(image)
                try:
                    if (cached and dest.is_file() and cached["pdf_sha256"] == sha and cached["dpi"] == pdf.DPI
                            and sources.sha256_file(str(dest)) == cached["sha256"]):
                        done.add(image)
                        continue
                    sources.require_online(f"rendered Stockmark page {image}")
                    version = version or pdf.renderer()
                    info = pdf.render_page(path, page, dest)
                    state["pages"][image] = {**info, "page": page, "pdf_sha256": sha, "renderer": version,
                                             "dpi": pdf.DPI, "question_ids": ids, "source": url_key}
                    done.add(image)
                except (OSError, SetupError, ValueError) as exc:
                    failures.append({"url": url, "image": image, "question_ids": ids, "error": str(exc)})
            # Checkpoint after each document. A later interrupted download cannot discard these pages.
            if not readonly and not state.get("complete"):
                pdf.atomic_json(manifest, state)
        except (OSError, SetupError, datalock.DataMismatch, ValueError) as exc:
            ids = [i for group in pages.values() for i in group]
            failures.append({"url": url, "question_ids": ids, "error": str(exc)})
    missing = {img: ids for pages in wanted.values() for img, ids in pages.items() if img not in done}
    state["resolved_questions"] = len(rows) - sum(map(len, missing.values()))
    state["complete"] = not missing and not failures
    if not readonly:
        pdf.atomic_json(manifest, state)
        pdf.atomic_json(root / "failed.json", {"failures": failures, "unresolved": missing})
    if not state["complete"]:
        first = failures[0]["error"] if failures else "unmatched document IDs"
        detail = "Run prepare again." if readonly else f"See {root / 'failed.json'}"
        raise IncompleteSlides(f"Stockmark {state['resolved_questions']}/{len(rows)} questions resolved. "
                               f"{first}. {detail}")
    tasks = []
    for row in rows:
        image = row["image"]
        info = state["pages"][image]
        tasks.append(Task(id=str(row["question_id"]), answer=row["answer"], category=row.get("image type"),
                          data={"images": [str(root / "images" / image)], "question": row["question"],
                                "page": info["page"], "document": info["pdf_sha256"], "commit": commit}))
    return check_unique(tasks)


class StockmarkSlides(BusinessSlideVQA):
    """Original Stockmark questions using the SEM Japanese short-answer prompt and binary judge."""

    name = NAME
    revision = None
    revision_note = "Git commit in the locked metadata URLs; publisher PDFs pinned by digest."
    split = "all"

    def load(self) -> list[Task]:
        root = Path(sources.data_dir()) / NAME
        if sources.is_cache_only():
            return _prepare(root)
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return _prepare(root)
            except IncompleteSlides:
                raise
            except Exception as exc:
                pdf.atomic_json(root / "failed.json", {"failures": [{"error": str(exc)}]})
                raise
