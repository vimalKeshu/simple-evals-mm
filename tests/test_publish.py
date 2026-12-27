import json
import os
import shutil
from types import SimpleNamespace

import pytest

from simple_evals_mm import cli, publish
from simple_evals_mm import store as store_mod
from simple_evals_mm.store import sha256_file


def _job(root):
    d = root / "jobs" / "j"
    for ds in ("charxiv", "gpqa"):
        (d / ds / "verifier" / "v1").mkdir(parents=True)
        trials = d / ds / "trials_a1.jsonl"
        trials.write_text(json.dumps({"task_name": "t1", "agent_result": {"trajectory": {"steps": [
            {"message": "Which bar is the tallest? Answer: B"}]}}}) + "\n")
        (d / ds / "trials_a1.meta.json").write_text(json.dumps({"complete": True, "sha256": sha256_file(str(trials))}))
        v = d / ds / "verifier" / "v1" / "a1.jsonl"
        v.write_text(json.dumps({"task_id": "t1", "reward": 1.0, "extracted": "B"}) + "\n")
        (d / ds / "verifier" / "v1" / "meta.json").write_text(json.dumps({"files": {"a1": {
            "sha256": sha256_file(str(v)), "trials_sha256": sha256_file(str(trials))}}}))
        (d / ds / "verifier" / "current").write_text("v1\n")
    (d / "images").mkdir()
    (d / "images" / "x.png").write_bytes(b"benchmark image")
    (d / "config.json").write_text(json.dumps({"model": "openrouter/x/m", "datasets": ["charxiv", "gpqa"]}))
    (d / "lock.json").write_text(json.dumps({"job_id": "abc"}))
    return store_mod.JobStore.from_path(str(d))


def test_pack_obfuscates_texts_leaves_out_images_and_gated(tmp_path):
    st = _job(tmp_path)
    out = tmp_path / "pub"
    m = publish.pack(st, str(out))
    assert m["left_out"] == {"gpqa": publish.GATED["gpqa"]} and m["datasets"] == ["charxiv"]
    stored = [os.path.relpath(os.path.join(r, f), out) for r, _, fs in os.walk(out) for f in fs]
    assert "charxiv/trials_a1.jsonl.obf" in stored and "charxiv/trials_a1.jsonl" not in stored
    assert not any(p.startswith(("images", "gpqa")) for p in stored)
    assert b"tallest" not in (out / "charxiv" / "trials_a1.jsonl.obf").read_bytes()
    assert publish.CANARY in (out / "README.md").read_text()


def test_restore_gives_back_the_exact_files_and_job_check_passes(tmp_path):
    st = _job(tmp_path)
    publish.pack(st, str(tmp_path / "pub"))
    job = publish.restore(str(tmp_path / "pub"), str(tmp_path / "copy"))
    for rel in ("config.json", "charxiv/trials_a1.jsonl", "charxiv/verifier/v1/a1.jsonl", "charxiv/verifier/current"):
        assert (tmp_path / "copy" / "j" / rel).read_bytes() == (tmp_path / "jobs" / "j" / rel).read_bytes()
    assert store_mod.JobStore.from_path(job).check() == []


def test_restore_refuses_a_tampered_file_and_an_existing_job(tmp_path):
    st = _job(tmp_path)
    pub = tmp_path / "pub"
    publish.pack(st, str(pub))
    try:
        publish.restore(str(pub), str(tmp_path / "jobs"))
        raise AssertionError("expected FileExistsError")
    except FileExistsError:
        pass
    p = pub / "charxiv" / "trials_a1.jsonl.obf"
    p.write_bytes(publish.obfuscate_bytes(b'{"task_name": "t1"}\n'))
    try:
        publish.restore(str(pub), str(tmp_path / "copy"))
        raise AssertionError("expected a sha256 mismatch")
    except ValueError as e:
        assert "sha256" in str(e)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    import huggingface_hub

    remote = tmp_path / "remote"
    calls = {"private": True}

    class Api:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo, repo_type, private, exist_ok):
            calls["create"] = (repo, repo_type, private)

        def dataset_info(self, repo_id):
            return SimpleNamespace(private=calls["private"])

        def upload_folder(self, folder_path, repo_id, repo_type, commit_message, path_in_repo=None):
            calls["upload"] = path_in_repo
            shutil.copytree(folder_path, remote / (path_in_repo or ""), dirs_exist_ok=True)
            return SimpleNamespace(oid="deadbeef")

    def snapshot_download(**kw):
        calls["download"] = kw
        return str(remote)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return remote, calls


def test_publish_and_download_through_the_hub_api(tmp_path, hub):
    st = _job(tmp_path)
    remote, calls = hub
    rep = publish.publish(st, "org/job-j")
    assert calls["create"] == ("org/job-j", "dataset", True) and rep["revision"] == "deadbeef"
    assert calls["upload"] is None and (remote / "MANIFEST.json").is_file()
    job = publish.download("org/job-j", str(tmp_path / "dl"))
    assert calls["download"]["allow_patterns"] is None
    assert store_mod.JobStore.from_path(job).check() == []


def test_cli_prefix_round_trip(tmp_path, hub, capsys):
    remote, calls = hub
    st = _job(tmp_path)
    repo, prefix = "org/results", "evaluations/model-v1.5/run-3"
    remote.mkdir()
    (remote / "README.md").write_text("original card")
    (remote / "MANIFEST.json").write_text("unrelated manifest")
    profile = remote / "profiles" / "run-3" / "samples.csv"
    profile.parent.mkdir(parents=True)
    profile.write_text("utc,power")
    for name in ("evaluations/model-v1.5/run-30", prefix):
        assert cli.main(["job", "publish", st.dir, "--repo", repo, "--prefix", name + "/"]) == 0
        if name != prefix:
            (remote / name / "README.md").write_text("another job")
    assert calls["upload"] == prefix and f"/tree/deadbeef/{prefix}" in capsys.readouterr().out
    assert (remote / "README.md").read_text() == "original card"
    assert (remote / "MANIFEST.json").read_text() == "unrelated manifest"
    assert (remote / (prefix + "0") / "README.md").read_text() == "another job"
    assert profile.read_text() == "utc,power"
    assert f"--prefix {prefix}" in (remote / prefix / "README.md").read_text()
    assert (remote / prefix / "charxiv/trials_a1.jsonl.obf").is_file()
    assert not (remote / prefix / "images").exists()
    dest = tmp_path / "verified"
    assert cli.main(["job", "download", repo, "--prefix", prefix, "--revision", "deadbeef", "-o", str(dest)]) == 0
    assert calls["download"]["allow_patterns"] == [f"{prefix}/*"]
    assert calls["download"]["revision"] == "deadbeef"
    assert cli.main(["job", "check", str(dest / "j")]) == 0
    assert (dest / "j" / "charxiv/trials_a1.jsonl").read_bytes() == (tmp_path / "jobs/j/charxiv/trials_a1.jsonl").read_bytes()
    assert cli.main(["job", "download", repo, "--prefix", "missing", "-o", str(tmp_path / "unused")]) == 2
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("prefix", ["", "/", ".", "..", "../run", "a/../b", "a//b", "/absolute", "a\\b", "a/*", "a/[b]", "a?"])
def test_invalid_prefix_never_uses_root(tmp_path, hub, prefix):
    _, calls = hub
    st = _job(tmp_path)
    assert cli.main(["job", "publish", st.dir, "--repo", "org/results", "--prefix", prefix]) == 2
    assert cli.main(["job", "download", "org/results", "--prefix", prefix]) == 2
    assert "create" not in calls and "download" not in calls


def test_private_upload_checks_existing_visibility(tmp_path, hub):
    _, calls = hub
    calls["private"] = False
    args = ["job", "publish", _job(tmp_path).dir, "--repo", "org/results", "--prefix", "jobs/j"]
    assert cli.main(args) == 2 and "upload" not in calls
    assert cli.main([*args, "--public"]) == 0 and calls["upload"] == "jobs/j"
