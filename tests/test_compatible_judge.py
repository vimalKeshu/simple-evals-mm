"""Offline Chat Completions judge tests. No network, provider account or model catalog."""

import json
import shlex

import httpx
import pytest

from simple_evals_mm import cli, errors, leaderboard, runner, verifiers
from simple_evals_mm.models import Image, system, user
from simple_evals_mm.samplers import compatible_judge, registry
from tests import golden
from tests.fakes import png_bytes

ROOT = "https://judge.example.test/api/v1"
MODEL = "org/model-v2"
KEY = "dummy-judge-credential"


def make(monkeypatch, handler):
    monkeypatch.setenv("JUDGE_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-candidate-credential")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://candidate.example.test/v1")
    spec = compatible_judge.resolve(MODEL, ROOT + "/", None)
    judge = runner.make_judge(spec, ROOT + "/")
    judge._client = httpx.Client(transport=httpx.MockTransport(handler))
    judge.sleep = lambda _: None
    return judge


def test_compatible_body_and_response(monkeypatch):
    seen = []

    def handle(req):
        seen.append(req)
        return httpx.Response(200, json={"model": "served-id", "provider": "backend",
                                         "choices": [{"message": {"content": "correct: yes"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 17, "completion_tokens": 4, "cost": 0.01}})

    judge = make(monkeypatch, handle)
    assert judge.preflight() == [] and not seen
    answer = judge([system("Score."), user("Answer?")], seed=9)
    assert (answer.text, answer.finish_reason, answer.model, answer.provider) == ("correct: yes", "stop", "served-id", "backend")
    assert (answer.input_tokens, answer.output_tokens, answer.cost_usd) == (17, 4, 0.01)
    req, = seen
    assert str(req.url) == ROOT + "/chat/completions" and req.method == "POST"
    assert req.headers["authorization"] == "Bearer " + KEY
    golden.check("samplers", "compatible judge", json.loads(req.content))
    judge([user(Image(data=png_bytes()), "Read this")])
    parts = json.loads(seen[-1].content)["messages"][0]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[1] == {"type": "text", "text": "Read this"}
    assert KEY not in json.dumps(judge.config())
    assert judge.config()["request_body"] == {}
    identity = leaderboard.judge_identity(judge.config())
    assert identity["base_url"] == ROOT
    assert identity != leaderboard.judge_identity({**judge.config(), "base_url": ROOT + "/other"})


@pytest.mark.parametrize("code", [302, 401, 500, 429, 200])
def test_compatible_errors_keep_secrets_out_of_records(monkeypatch, capsys, code):
    seen = []

    def handle(req):
        seen.append(req)
        return httpx.Response(code, json={"error": KEY, "choices": [{"message": {"content": KEY}}]},
                              headers={"location": "https://other.example.test"})

    judge = make(monkeypatch, handle)
    judge.spec.max_tries = judge.spec.max_rate_limit_tries = 1
    raw, record = verifiers.judge_call(judge, "Q")
    assert not raw and "error" in record
    assert len(seen) == (2 if code in (429, 500) else 1)
    log = capsys.readouterr()
    assert KEY not in log.err + log.out + json.dumps(record)


@pytest.mark.parametrize("data", [
    {"choices": [{"message": {"content": KEY}}]},
    {"choices": []},
    {"choices": [{"message": {"content": "correct: yes"}, "finish_reason": "error"}]},
    {"choices": [{"message": {"content": "correct: yes"}}], "model": KEY},
])
def test_invalid_or_echoed_verdict(monkeypatch, data):
    raw, record = verifiers.judge_call(make(monkeypatch, lambda _: httpx.Response(200, json=data)), "Q")
    assert not raw and "error" in record and KEY not in json.dumps(record)


def test_compatible_truncation_and_retry(monkeypatch, capsys):
    responses = iter([httpx.ConnectError(KEY), httpx.Response(200, json={"choices": [
        {"message": {"content": "correct: yes"}, "finish_reason": "length"}]})])

    def handle(req):
        resp = next(responses)
        if isinstance(resp, Exception):
            raise resp
        return resp

    raw, record = verifiers.judge_call(make(monkeypatch, handle), "Q")
    assert not raw and "truncated" in record["error"]
    assert KEY not in capsys.readouterr().out


def test_compatible_missing_key_does_not_use_candidate(monkeypatch):
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-candidate-credential")
    judge = runner.make_judge(compatible_judge.resolve(MODEL, ROOT, None), ROOT)
    assert "JUDGE_API_KEY" in judge.preflight()[0]
    with pytest.raises(errors.SetupError, match="JUDGE_API_KEY"):
        judge.prepare()
    assert judge._client is None
    assert compatible_judge.resolve(registry.DEFAULT_JUDGE, None, None) == registry.resolve(registry.DEFAULT_JUDGE)


@pytest.mark.parametrize("args", [
    ["--judge-base-url", ROOT],
    ["--judge-model", MODEL, "--judge-api-key-name", "ALT_KEY"],
    ["--judge-model", MODEL, "--judge-base-url", ROOT, "--judge-api-key-name", KEY],
    *[["--judge-model", MODEL, "--judge-base-url", u] for u in
      ("", "file:///tmp/v1", "http://", "https://bad:port", f"https://a:{KEY}@judge.example.test/v1",
       ROOT + "?key=" + KEY, ROOT + "#" + KEY)],
])
def test_invalid_options_before_print_config(args, capsys):
    assert cli.main(["run", "--print-config", *args]) == 2
    output = capsys.readouterr()
    assert KEY not in output.out + output.err and not output.out


def test_compatible_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(f"judge_model: {MODEL}\njudge_base_url: {ROOT}\njudge_api_key_name: ALT_TOKEN\n")
    cfg = cli.build_config(cli.make_parser().parse_args(["run", "-c", str(p), "-d", "jdocqa", "-m", "sglang/fake"]))
    spec = runner.sampler_spec(cfg, judge=True)
    assert (spec.model, spec.api_key_name, spec.provider) == (MODEL, "ALT_TOKEN", "compatible")
    assert spec.api_format == registry.CHAT
    command = leaderboard.reproduce_command(cfg)
    parsed = cli.make_parser().parse_args(shlex.split(command)[1:])
    assert (parsed.judge_model, parsed.judge_base_url, parsed.judge_api_key_name) == (MODEL, ROOT, "ALT_TOKEN")
