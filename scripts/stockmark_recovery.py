"""Inspect missing Stockmark documents and restore reviewed PDF copies offline."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from simple_evals_mm import datalock, sources
from simple_evals_mm.errors import SetupError
from simple_evals_mm.tasks import businessslidevqa_stockmark as slides
from simple_evals_mm.tasks import pdf_utils as pdf


def pending(root, state):
    """Resolve filenames from the same cached metadata used by prepare."""
    if state["commit"] != slides._commit(root):
        raise SetupError("Stockmark metadata revision changed. Run prepare first.")
    rows, urls = slides._metadata(root, state)
    names = {url: Path(urlsplit(url).path).name for url in urls}
    counts = Counter(name.casefold() for name in names.values())
    missing = json.loads((root / "failed.json").read_text(encoding="utf-8"))["unresolved"]
    pages = defaultdict(list)
    for row in rows:
        if row["image"] in missing:
            key, page = slides.PAGE.fullmatch(row["image"]).groups()
            pages[key].append((int(page), row["question_id"], row["question"]))
    by_key = {hashlib.sha256(url.encode()).hexdigest(): url for url in urls}
    if pages.keys() - by_key.keys() or (not pages and not state["complete"]):
        raise SetupError("Missing pages cannot be mapped to publisher URLs. Check failed.json.")
    for key, questions in pages.items():
        url = by_key[key]
        name = names[url]
        if counts[name.casefold()] > 1 or not name.lower().endswith(".pdf"):
            name = f"{key}.pdf"
        yield key, url, name, questions


def check_copy(root, source, dest, url, previous, pages, apply):
    """Validate the exact bytes to be installed and render each required page in isolation."""
    if not source.is_file() or source.stat().st_size > pdf.MAX_PDF_BYTES:
        raise SetupError(f"{source.name}: expected a regular PDF up to {pdf.MAX_PDF_BYTES} bytes")
    with TemporaryDirectory(dir=root) as folder:
        candidate = Path(folder) / "copy.pdf"
        shutil.copyfile(source, candidate)
        digest = pdf.fetch_file(url, candidate, pdf=True)
        if previous and digest != previous["sha256"]:
            raise SetupError("PDF bytes differ from the previous preparation")
        for page in sorted(pages):
            pdf.render_page(candidate, page, Path(folder) / "page.png")
        print(f"  SHA-256 {digest}")
        if apply:
            # Never replace a cached document, even if another process just created it.
            dest.parent.mkdir(exist_ok=True)
            os.link(candidate, dest)
            print("  Imported.")
        else:
            print("  PDF checks passed. Confirm the edition and page contents before using --apply.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="directory of reviewed PDFs (default Stockmark cache/recovery)")
    parser.add_argument("--apply", action="store_true", help="import matching copies after manual review")
    args = parser.parse_args(argv)
    root = Path(sources.data_dir()) / slides.NAME
    folder = args.pdf_dir or root / "recovery"
    if not (root / "manifest.json").is_file() or not (root / "failed.json").is_file():
        raise SetupError(f"Run prepare -d {slides.NAME} first.")
    if (args.apply or args.pdf_dir) and not folder.is_dir():
        raise SetupError(f"Missing PDF directory: {folder}")
    print(f"Looking for reviewed copies in {folder}")
    errors = checked = covered = 0
    # Match prepare's source checks. The in-memory recorder is discarded after inspection.
    entry = datalock.entry(slides.NAME)
    mode = "write" if entry is None or "missing" in entry else "check"
    with (root / ".prepare.lock").open("a") as lock, sources.cache_only(), datalock.track(slides.NAME, mode):
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for key, url, name, questions in pending(root, state):
            print(f"\n{name} ({len(questions)} questions)\n  {url}")
            for page, qid, question in questions:
                print(f"  p. {page}  Q{qid}  {question}")
            dest = root / "pdfs" / f"{key}.pdf"
            source = folder / name
            if dest.exists():
                print("  Already cached. Check failed.json for rendering errors or retry prepare.")
            elif not source.exists():
                print("  Missing local copy.")
            else:
                try:
                    check_copy(root, source, dest, url, state["documents"].get(key),
                               {q[0] for q in questions}, args.apply)
                    checked += 1
                    covered += len(questions)
                except (OSError, SetupError, datalock.DataMismatch, ValueError) as exc:
                    errors += 1
                    print(f"  Rejected {name}: {exc}", file=sys.stderr)
    action = "Imported" if args.apply else "Checked"
    print(f"\n{action} {checked} new PDFs covering {covered} questions. Rejected {errors} PDFs.")
    if args.apply and checked:
        print(f"Run prepare -d {slides.NAME} to recompute coverage and update the manifest.")
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, SetupError, datalock.DataMismatch, ValueError, KeyError) as exc:
        sys.exit(f"Stockmark recovery failed: {exc}")
