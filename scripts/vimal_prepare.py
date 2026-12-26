"""Prepare and validate every selected VLM dataset without calling a model or a judge."""

import fcntl
import json
from contextlib import nullcontext
from pathlib import Path

from PIL import Image

from simple_evals_mm import datalock, dataset_admin, sources
from simple_evals_mm.dataset import get_dataset
from simple_evals_mm.models import resolve_data_path, undeclared_files
from simple_evals_mm.tasks.pdf_utils import atomic_json


def _validate(ds, tasks) -> int:
    """Exercise every prompt and decode each distinct image once, without holding the corpus in memory."""
    seen, ids = set(), set()
    for task in tasks:
        if not task.id.strip() or task.id in ids:
            raise ValueError(f"empty or duplicate id {task.id!r}")
        ids.add(task.id)
        if task.answer is None or task.answer == [] or (isinstance(task.answer, str) and not task.answer.strip()):
            raise ValueError(f"{task.id}: missing reference")
        if fields := undeclared_files(task.data, ds.file_fields):
            raise ValueError(f"{task.id}: files not in file_fields: {sorted(fields)}")
        messages = ds.prompt(task)
        images = [im for m in messages for im in m.images]
        if not images or not any(m.text.strip() for m in messages):
            raise ValueError(f"{task.id}: incomplete prompt")
        for image in images:
            if not image.path:
                raise ValueError(f"{task.id}: expected a stored image")
            path = resolve_data_path(image.path)
            if path in seen:
                continue
            try:
                with Image.open(path) as decoded:
                    decoded.load()
            except (OSError, ValueError) as exc:
                raise ValueError(f"{task.id}: cannot decode {path}: {exc}") from exc
            seen.add(path)
    return len(seen)


def _inspect(name: str, expected: int, row: dict, verify: bool) -> dict | None:
    ds = get_dataset(name)
    old = datalock.entry(name)
    missing = old is None or "missing" in old
    if verify and missing:
        raise ValueError("no lock entry, run prepare first")
    with datalock.track(name, mode="write" if missing else "check") as rec:
        tasks = ds.load()
        if not verify:
            ds.download()
    row.update(n_tasks=len(tasks), revision=ds.revision)
    if len(tasks) != expected:
        raise ValueError(f"unexpected count {len(tasks)}, expected {expected}")
    row["images"] = _validate(ds, tasks)
    digest = datalock.digest(tasks, ds.file_fields)
    row.update(digest)
    if missing:
        return dataset_admin.build_entry(ds, digest, rec, old)
    problems = datalock.compare(ds, digest, rec)
    if problems:
        raise ValueError(datalock.format_problems(name, problems))
    return None


def prepare(suite: dict, *, verify: bool = False, output: Path | None = None) -> dict:
    """Keep valid caches on failure. Only install missing locks if the entire selection passed."""
    root = Path(sources.data_dir())
    output = output or root / "vimal-readiness.json"
    path = datalock.LOCK_PATH
    if output.resolve() == path.resolve():
        raise ValueError("the report cannot overwrite datasets.lock")
    original = path.read_bytes()
    datalock.reset()
    pending, rows = {}, {}
    with sources.cache_only() if verify else nullcontext():
        for name, expected in suite.items():
            print(f"[{len(rows) + 1}/{len(suite)}] Checking {name} ({expected} questions)", flush=True)
            row = rows[name] = {"expected": expected}
            try:
                entry = _inspect(name, expected, row, verify)
                if entry:
                    pending[name] = entry
                row["status"] = "validated" if entry else "ready"
            except Exception as exc:  # Finish checking independent datasets and report every blocker.
                row.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:600]}")
            print(f"{name:30s} {row['status']:10s} {row.get('error', '')}", flush=True)
    errors = [f"{name}: {r['error']}" for name, r in rows.items() if "error" in r]
    if pending and not errors:
        # Serialize publishers across suite processes and recheck the original bytes before replacing the lock.
        with path.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.read_bytes() != original:
                errors.append("lock changed during preparation, refusing to overwrite")
            else:
                updated = json.loads(original)
                updated["datasets"].update(pending)
                datalock.write(updated)
                for name in pending:
                    rows[name]["status"] = "ready"
                print(f"Review and commit {path} before running the benchmark.")
    report = {"mode": "verify" if verify else "prepare", "ready": not errors, "datasets": rows,
              "questions": sum(suite.values()), "new_locks": sorted(pending) if not errors else [], "errors": errors}
    atomic_json(output, report)
    print(f"Readiness report: {output}")
    if errors:
        raise ValueError(f"{len(errors)} preparation errors, original lock unchanged: {errors[0]}")
    return report
