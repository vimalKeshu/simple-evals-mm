"""Local, resumable PDF preparation. The caller holds the dataset's preparation lock."""

import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from PIL import Image

from simple_evals_mm import datalock, sources
from simple_evals_mm.errors import SetupError

DPI = 200
MAX_PDF_BYTES = 512 * 1024 * 1024


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with f:
            json.dump(value, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def retry(fetch):
    """Retry transient HTTP errors only. An interrupted file restarts, completed files are reused."""
    import requests

    for attempt in range(3):
        try:
            return fetch()
        except requests.RequestException as exc:
            code = exc.response.status_code if exc.response is not None else None
            if attempt == 2 or (code is not None and code not in (408, 429) and code < 500):
                raise
            time.sleep(2 ** attempt)


def _validate(path: Path, url: str, pdf: bool) -> str:
    if pdf:
        with path.open("rb") as f:
            if b"%PDF-" not in f.read(1024):
                raise SetupError(f"{url}: expected a PDF, got a different file")
            f.seek(max(0, path.stat().st_size - 4096))
            if b"%%EOF" not in f.read():
                raise SetupError(f"{url}: incomplete PDF")
    sha = sources.sha256_file(str(path))
    expected = datalock.expected_source(url)
    if expected and sha != expected["sha256"]:
        raise datalock.DataMismatch(f"{url}: SHA-256 differs from the locked source")
    datalock.check_source(url, sha, path.stat().st_size)
    return sha


def fetch_file(url: str, path: Path, *, pdf: bool = False) -> str:
    """Check even cached sources, so re-locking offline retains all the original hashes."""
    if path.exists():
        return _validate(path, url, pdf)
    sources.require_online(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")

    def fetch():
        limit = MAX_PDF_BYTES if pdf else 16 * 1024 * 1024
        with sources._get_stream(url, timeout=60) as response, tmp.open("wb") as out:
            for chunk in response.iter_content(1 << 20):
                if out.tell() + len(chunk) > limit:
                    raise SetupError(f"{url}: file exceeds {limit} bytes")
                out.write(chunk)

    try:
        retry(fetch)
        digest = _validate(tmp, url, pdf)
        os.replace(tmp, path)
        return digest
    finally:
        tmp.unlink(missing_ok=True)


def _poppler(args: list[str]) -> str:
    try:
        proc = subprocess.run(["pdftoppm", *args], check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=120, text=True, errors="replace")
    except FileNotFoundError as e:
        raise SetupError("pdftoppm missing. Install Poppler (brew install poppler or apt install poppler-utils).") from e
    except subprocess.CalledProcessError as e:
        raise SetupError(f"pdftoppm failed: {e.stdout[:300]}") from e
    except subprocess.TimeoutExpired as e:
        raise SetupError("pdftoppm timed out after 120 seconds") from e
    return proc.stdout


def renderer() -> str:
    return _poppler(["-v"]).splitlines()[0]


def render_page(pdf: Path, page: int, dest: Path) -> dict:
    """Convert just one 1-based page. Never publish a missing, partial or invalid PNG."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as folder:
        prefix = Path(folder) / "page"
        _poppler(["-f", str(page), "-l", str(page), "-singlefile", "-r", str(DPI),
                  "-png", str(pdf.resolve()), str(prefix)])
        out = prefix.with_suffix(".png")
        if not out.is_file():
            raise SetupError(f"{pdf.name}: no page {page}")
        with Image.open(out, formats=["PNG"]) as image:
            image.load()
            size = list(image.size)
        result = {"sha256": sources.sha256_file(str(out)), "size": size}
        os.replace(out, dest)
    return result
