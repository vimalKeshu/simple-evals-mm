"""Offline checks for the suite profiler against real SEM job files."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from simple_evals_mm import trial


@pytest.fixture
def profile():
    spec = importlib.util.spec_from_file_location("vlm_profile", Path(__file__).parents[1] / ".local" / "vlm_profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def jobs(job_env, monkeypatch):
    # A deterministic clock, with the same three questions across both jobs.
    for name, tick in (("before", 2), ("after", 1)):
        times = iter([f"2026-01-01T00:00:{i*tick:02d}+00:00" for i in range(6)])
        monkeypatch.setattr(trial, "now", lambda times=times: next(times))
        assert job_env["run"]("--generate-only", name=name) == 0
    return tuple(Path(job_env["store"](name).dir) for name in ("before", "after"))


def test_profile_compare(profile, jobs, monkeypatch, tmp_path):
    before, after = jobs
    monkeypatch.setenv("HOME", str(tmp_path))
    cmd = ["profile", "report", str(after), "--baseline", str(before), "--target-speedup"]
    for goal, code in (("2", 0), ("2.01", 3)):
        monkeypatch.setattr(sys, "argv", [*cmd, goal])
        assert profile.main() == code
    for path in (tmp_path / "vlm-profiles").glob("*/summary.json"):
        data = json.loads(path.read_text())
        assert data["comparison"]["speedup"] == 2
        assert data["comparison"]["answers_changed"] == 0
        assert "request" not in data["overall"]
    rows = list(profile.trial_rows(after))
    rows[0]["length"] = True
    assert not profile.comparison(before, after, rows, 1)["target_met"]
    rows[0]["request"] = b"changed"
    with pytest.raises(ValueError, match="requests differ"):
        profile.comparison(before, after, rows, 1)
    with pytest.raises(ValueError, match="all trials"):
        profile.comparison(before, after, rows[:-1], 1)
    with (after / "arith/trials_a1.jsonl").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="modified trial"):
        profile.comparison(before, after, rows, 1)


def test_forward_suite_flags(profile, jobs, tmp_path, monkeypatch):
    before, _ = jobs
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Path("scripts").mkdir()
    Path("scripts/vlm_suite.py").touch()
    flags = ["--model", "vllm/example", "--limit", "50", "--n-concurrent", "12", "--image-workers", "3"]
    monkeypatch.setattr(sys, "argv", ["profile", "generate", *flags, "--job-name", "candidate", "--server", "server.json",
                                     "--baseline", str(before), "--target-speedup", "2"])
    monkeypatch.setattr(profile, "endpoint", lambda _: "http://localhost/metrics")
    monkeypatch.setattr(profile, "monitor", lambda *args: [])
    calls = []

    class Process:
        pid = 99

        def __init__(self, command):
            calls.append(command)

        def wait(self):
            return 7

    monkeypatch.setattr(profile.subprocess, "Popen", Process)
    assert profile.main() == 7
    assert calls == [[sys.executable, "scripts/vlm_suite.py", "generate", "--job-name", "candidate",
                      "--server", "server.json", *flags]]
