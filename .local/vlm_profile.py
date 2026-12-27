#!/usr/bin/env python3
"""Profile a single-GPU SEM VLM run. Standard library only, Python 3.10+.

  python .local/vlm_profile.py report jobs/candidate --baseline jobs/reference
  python .local/vlm_profile.py watch jobs/pilot --server jobs/_servers/model.json
  python .local/vlm_profile.py generate --model ... --job-name pilot2 --server ... [other suite options]

For generate, run from the checkout in the SEM environment. It starts the normal
suite script unchanged. For watch, Ctrl-C stops only the monitor. Use a dedicated
server. vLLM counters include every client. Each timing is an interval mean
from the server histograms. Utilization is sampled activity, not kernel occupancy.
Client CPU is 100% per core. Reports omit prompts, images, responses and credentials.
Use a fresh job for each comparison. Pauses between retries and resumes count
towards the trial span. Per-trial agent timings cover the final attempt at a request.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import mean
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.request import ProxyHandler, build_opener
from urllib.parse import urlsplit, urlunsplit

HTTP = build_opener(ProxyHandler({}))
GAUGES = {"num_requests_running": "running", "num_requests_waiting": "waiting",
          "kv_cache_usage_perc": "kv_pct", "gpu_cache_usage_perc": "kv_pct"}
COUNTERS = {"generation_tokens": "output_tok_s", "prompt_tokens": "prompt_tok_s",
            "num_preemptions": "preemptions"}
TIMES = {"request_queue_time_seconds": "queue_ms", "request_prefill_time_seconds": "prefill_ms",
         "request_decode_time_seconds": "decode_ms", "time_to_first_token_seconds": "ttft_ms"}
GPU = ["gpu_busy_pct", "memory_busy_pct", "vram_mib", "power_w"]
FIELDS = ["utc", "gpu_busy_pct", "memory_busy_pct", "vram_mib", "power_w", "client_cpu_pct",
          "running", "waiting", "kv_pct", *COUNTERS.values(), *TIMES.values(),
          *(k[:-3] + "_observations" for k in TIMES.values())]
SAMPLE = re.compile(r'^vllm:(\w+)(?:\{.*\})?\s+(\S+)')
SEEN = set()


def warn(s):
    if s not in SEEN:
        print(s, file=sys.stderr, flush=True)
        SEEN.add(s)


def num(x):
    try:
        n = float(x)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def metrics(text):
    """Aggregate series across labels before computing single-server deltas."""
    values = {}
    for line in text.splitlines():
        m = SAMPLE.match(line)
        if not m or (v := num(m[2])) is None:
            continue
        key = m[1].removesuffix("_total")
        if key in GAUGES or key in COUNTERS or key.rpartition("_")[0] in TIMES:
            values[key] = values.get(key, 0.0) + v
    return values


def diff(a, b, seconds):
    row = {out: b[k] * (100 if out == "kv_pct" else 1) for k, out in GAUGES.items() if k in b}
    delta = {k: b[k]-a[k] for k in a.keys() & b.keys() if b[k] >= a[k]}
    for k, out in COUNTERS.items():
        if k in delta and seconds > 0:
            row[out] = delta[k] if out == "preemptions" else delta[k]/seconds
    for k, out in TIMES.items():
        n = delta.get(k + "_count")
        if n and k + "_sum" in delta:
            row[out] = 1000 * delta[k + "_sum"]/n
            row[out[:-3] + "_observations"] = n
    return row


def endpoint(server):
    if not server:
        return f"http://{socket.gethostname()}:8000/metrics"
    url = urlsplit(json.loads(Path(server).read_text())["runtime"]["base_url"])
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
        raise ValueError("Expected an HTTP(S) server manifest without credentials")
    return urlunsplit((url.scheme, url.netloc, url.path.rstrip("/").removesuffix("/v1") + "/metrics", "", ""))


def gpu(index):
    try:
        out = subprocess.check_output([
            "nvidia-smi", "-i", str(index),
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv,noheader,nounits"], text=True, timeout=3, stderr=subprocess.DEVNULL)
        return dict(zip(GPU, map(num, out.strip().split(","))))
    except (OSError, subprocess.SubprocessError):
        warn("GPU samples unavailable. Check nvidia-smi and the GPU index.")
        return {}


def cpu(pid):
    if not pid:
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(stat[11])+int(stat[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return None


def planned(job):
    if not (job / "lock.json").exists() or not (job / "config.json").exists():
        return {}
    lock = json.loads((job / "lock.json").read_text())
    attempts = json.loads((job / "config.json").read_text())["n_attempts"]
    return {(name, k): meta["n_tasks"] for name, meta in lock["datasets"].items()
            for k in range(1, 1+(attempts[name] if isinstance(attempts, dict) else attempts))}


def finished(job, plan):
    return bool(plan) and all((job / name / f"trials_a{k}.meta.json").exists() for name, k in plan)


def pct(values, p):
    values = sorted(x for x in values if x is not None)
    return round(values[math.ceil(p*len(values))-1], 3) if values else None


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def monitor(job, url, folder, index, pid, child=None):
    last, previous, prev_cpu, samples = {}, None, None, []
    plan = planned(job)
    with (folder / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        try:
            while True:
                tick = time.monotonic()
                row = {"utc": datetime.now(timezone.utc).isoformat(), **gpu(index)}
                try:
                    with HTTP.open(url, timeout=2) as response:
                        current = metrics(response.read().decode())
                    if not current:
                        warn("No recognized vLLM metrics at /metrics.")
                except (OSError, ValueError):
                    warn("Cannot read /metrics. Check the server manifest. GPU and job monitoring continue.")
                    current = {}
                now = time.monotonic()
                seconds = now - previous if previous is not None else 0
                row.update(diff(last, current, seconds))
                used = cpu(pid)
                if used is not None and prev_cpu is not None and seconds > 0:
                    row["client_cpu_pct"] = 100 * (used-prev_cpu)/seconds
                last, previous, prev_cpu = current, now, used
                row = {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
                samples.append(row)
                writer.writerow(row)
                f.flush()
                plan = plan or planned(job)
                if len(samples) % 5 == 1:
                    print(row["utc"][11:19], "GPU %", fmt(row.get("gpu_busy_pct")),
                          "running", fmt(row.get("running")), "waiting", fmt(row.get("waiting")),
                          "KV %", fmt(row.get("kv_pct")), "out tok/s", fmt(row.get("output_tok_s")),
                          "client CPU %", fmt(row.get("client_cpu_pct")), flush=True)
                wait = max(0, 1-(time.monotonic()-tick))
                if child is not None:
                    try:
                        child.wait(timeout=wait)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if finished(job, plan):
                    break
                time.sleep(wait)
        except KeyboardInterrupt:
            if child is not None:
                raise
    return samples


def trial_rows(job):
    """Read completed lines only. Ignore copied trials when timing a derived job."""
    for path in sorted(job.glob("*/trials_a*.jsonl")):
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    continue
                rec = json.loads(line)
                if rec.get("reused_from"):
                    continue
                a = rec.get("agent_result") or {}
                traj = a.get("trajectory") or {}
                extra = traj.get("extra") or {}
                turns = [step for step in traj.get("steps", [])
                         if step.get("source") == "agent" and not step.get("is_copied_context")]
                calls = [step.get("extra") or {} for step in turns]
                reasons = [call.get("finish_reason") for call in calls]
                inputs = [(step.get("source"), step.get("message")) for step in traj.get("steps", [])
                          if step.get("source") != "agent" or step.get("is_copied_context")]
                sent = [(c.get("sent_images"), c.get("seed"), c.get("max_tokens_sent")) for c in calls]
                payload = [rec.get("task_checksum"), inputs, sent]
                prepare = [c["request_prepare_seconds"] for c in calls if "request_prepare_seconds" in c]
                yield {"dataset": path.parent.name, "start": datetime.fromisoformat(rec["started_at"]).timestamp(),
                       "key": (path.parent.name, rec.get("attempt"), rec.get("task_name")),
                       "request": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).digest(),
                       "answer": hashlib.sha256(json.dumps([step.get("message") for step in turns]).encode()).digest(),
                       "image_prefetch_s": extra.get("image_prefetch_seconds"), "image_wait_s": extra.get("image_wait_seconds"),
                       "request_prepare_s": sum(prepare) if prepare else None,
                       "prompt_tokens": (a.get("usage") or {}).get("prompt_tokens"),
                       "end": datetime.fromisoformat(rec["finished_at"]).timestamp(),
                       "failed": bool(rec.get("exception_info")), "length": "length" in reasons,
                       "retries": extra.get("retries", 0), "duration_s": num(extra.get("duration_seconds")),
                       "tokens": (a.get("usage") or {}).get("completion_tokens") or 0}


def trial_stats(rows):
    ok = [r for r in rows if not r["failed"]]
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    durations = [r["duration_s"] for r in ok]
    details = {}
    for key in ("image_prefetch_s", "image_wait_s", "request_prepare_s", "prompt_tokens"):
        values = [row[key] for row in ok if row.get(key) is not None]
        if values:
            details[key] = {"mean": round(mean(values), 5), "p95": pct(values, .95)}
    return {**details, "trials": len(rows), "failures": len(rows)-len(ok), "length_stops": sum(r["length"] for r in ok),
            "retries": sum(r["retries"] for r in rows), "span_s": span,
            "success_per_s": round(len(ok)/span, 4) if span > 0 else None,
            "p50_agent_s": pct(durations, .50), "p95_agent_s": pct(durations, .95),
            "mean_output_tokens": round(mean(r["tokens"] for r in ok), 1) if ok else None}


def comparison(baseline, candidate, rows, target):
    """Compare only completed, freshly generated runs with identical workloads."""
    def read(job, trials):
        plan = planned(job)
        lock = json.loads((job / "lock.json").read_text())
        cfg = json.loads((job / "config.json").read_text())
        if not finished(job, plan) or len(lock["sessions"]) != 1:
            raise ValueError("Comparison requires complete, single-session jobs")
        for (name, attempt), count in plan.items():
            path = job / name / f"trials_a{attempt}.jsonl"
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            if not meta["complete"] or meta["n_tasks"] != count or meta["sha256"] != digest.hexdigest():
                raise ValueError("Incomplete or modified trial file")
        by_key = {r["key"]: r for r in trials}
        if len(by_key) != len(trials) or len(trials) != sum(plan.values()) or not trials:
            raise ValueError("Comparison requires all trials, without duplicates or reused results")
        config = {k: cfg.get(k) for k in ("model", "datasets", "preset", "effort", "model_args", "agent", "agent_args",
                                         "temperature", "top_p", "top_k", "max_output_tokens", "n_attempts")}
        config["request_body"] = lock["sampler"]["config"].get("request_body")
        config["settings"] = {k: v.get("value") for k, v in lock["sampler"]["config"].get("settings", {}).items()}
        manifest = lock.get("server", {}).get("manifest", {})
        config["model_files"] = manifest.get("model")
        config["chat_template"] = manifest.get("chat_template")
        config["tasks"] = {k: d["tasks_sha256"] for k, d in lock["datasets"].items()}
        stats = trial_stats(trials)
        if stats["span_s"] <= 0 or not stats["success_per_s"]:
            raise ValueError("No measurable generation throughput")
        return config, by_key, stats

    if baseline.resolve() == candidate.resolve():
        raise ValueError("Choose a different baseline job")
    before, old, a = read(baseline, list(trial_rows(baseline)))
    after, new, b = read(candidate, rows)
    if before != after or old.keys() != new.keys() or any(old[k]["request"] != new[k]["request"] for k in old):
        raise ValueError("Model, settings, tasks or sent requests differ")
    speedup = ((b["trials"] - b["failures"]) * a["span_s"]) / ((a["trials"] - a["failures"]) * b["span_s"])
    result = {"speedup": round(speedup, 5), "baseline": a, "answers_changed": sum(old[k]["answer"] != new[k]["answer"] for k in old),
              "counts_ok": b["failures"] <= a["failures"] and b["length_stops"] <= a["length_stops"]}
    if target is not None:
        result.update(target=target, target_met=speedup >= target and result["counts_ok"],
                      target_success_per_s=round((a["trials"] - a["failures"]) * target / a["span_s"], 5))
    return result


def report(job, folder, samples, launch=None, exit_time=None, baseline=None, target=None):
    plan = planned(job)
    rows = list(trial_rows(job))
    summary = {"complete": finished(job, plan), "planned_trials": sum(plan.values()) or None,
               "samples": len(samples), "datasets": {}}
    if plan:
        sessions = json.loads((job / "lock.json").read_text()).get("sessions", [])
        if sessions:
            runtime = sessions[-1]["runtime"]
            summary["n_concurrent"] = runtime.get("n_concurrent")
            summary["image_workers"] = runtime.get("image_workers", 0)
    if launch is not None and exit_time is not None:
        summary["command_wall_s"] = round(exit_time-launch, 2)
    if rows:
        start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
        if launch is not None:
            summary["approx_startup_s"] = round(max(0, start-launch), 1)
        summary["overall"] = trial_stats(rows)
        for name in sorted({r["dataset"] for r in rows}):
            summary["datasets"][name] = trial_stats([r for r in rows if r["dataset"] == name])
        # Trial timestamps have one-second precision. Dataset spans can overlap.
        during = [row for row in samples if start <= datetime.fromisoformat(row["utc"]).timestamp() < end+1]
        summary["generation_samples"] = len(during)
        for key in (*GPU, "client_cpu_pct", "running", "waiting", "kv_pct", "output_tok_s", "prompt_tok_s"):
            vals = [s[key] for s in during if s.get(key) is not None]
            if vals:
                summary[key] = {"mean": round(mean(vals), 2), "max": max(vals)}
        for key in TIMES.values():
            pairs = [(s[key], s[key[:-3] + "_observations"]) for s in during if key in s]
            if pairs:
                total = sum(n for _, n in pairs)
                summary[key] = {"mean": round(sum(x*n for x, n in pairs)/total, 2), "observations": total}
        counts = [s["preemptions"] for s in during if "preemptions" in s]
        if counts:
            summary["observed_preemptions"] = sum(counts)
        print("Dataset                     Trials  Fail  Length   OK/s   p50 s   p95 s  Avg out")
        for name, info in list(summary["datasets"].items()) + [("ALL", summary["overall"])]:
            print(f'{name:28} {info["trials"]:5} {info["failures"]:5} {info["length_stops"]:7}'
                  f' {fmt(info["success_per_s"]):>6} {fmt(info["p50_agent_s"]):>7}'
                  f' {fmt(info["p95_agent_s"]):>7} {fmt(info["mean_output_tokens"]):>8}')
        print("OK/s uses the first-to-last trial span, including pauses. Dataset spans can overlap.")
        for field in ("image_prefetch_s", "image_wait_s", "request_prepare_s"):
            if field in summary["overall"]:
                entry = summary["overall"][field]
                print(f"{field} mean {entry['mean']:.4f}, p95 {entry['p95']:.4f}")
        if during:
            print("During observed generation:", len(during), "samples")
            print("  ".join(f"{k}={v['mean']}" for k, v in summary.items()
                            if isinstance(v, dict) and "mean" in v))
            if "observed_preemptions" in summary:
                print("Observed preemptions", summary["observed_preemptions"])
    else:
        warn("No completed, newly generated trials found. Check the job path and startup log.")
    if not summary["complete"]:
        warn("Partial job. Do not use this as a completed benchmark.")
    if baseline is not None:
        try:
            result = summary["comparison"] = comparison(baseline, job, rows, target)
            print(f"Generation {result['baseline']['success_per_s']:.4f} -> {summary['overall']['success_per_s']:.4f} OK/s. "
                  f"Speedup {result['speedup']:.4f}x, answers changed {result['answers_changed']}. "
                  "Grade both jobs to compare accuracy.")
            if not result["counts_ok"]:
                warn("Failures or length stops increased compared with the baseline.")
            if target is not None:
                print(f"Throughput target {target:g}x ({result['target_success_per_s']:.4f} OK/s)",
                      "MET" if result["target_met"] else "MISSED")
        except (KeyError, ValueError, OSError) as exc:
            summary["comparison_error"] = str(exc)
            warn(f"Comparison unavailable: {exc}")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("Results:", folder, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    compare = argparse.ArgumentParser(add_help=False)
    compare.add_argument("--baseline", type=Path, help="completed SEM job for a matched throughput comparison")
    compare.add_argument("--target-speedup", type=float, help="required generation speedup over --baseline")
    modes.add_parser("report", parents=[compare], help="read saved SEM trials").add_argument("job", type=Path)
    p = modes.add_parser("watch", help="attach without modifying or stopping the running job")
    p.add_argument("job", type=Path)
    p.add_argument("--server", help="SEM manifest (default http://<hostname>:8000)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--pid", type=int, help="optional Linux evaluation client PID, not the vLLM PID")
    p = modes.add_parser("generate", parents=[compare], allow_abbrev=False,
                         help="launch and time a new scripts/vlm_suite.py generate job")
    p.add_argument("--job-name", required=True)
    p.add_argument("--server", required=True)
    if sys.argv[1:2] == ["generate"]:
        args, forwarded = parser.parse_known_args()
        job = Path("jobs") / args.job_name
        if not Path("scripts/vlm_suite.py").is_file():
            parser.error("Run from the simple-evals-mm checkout")
        if job.exists():
            parser.error("Use a new --job-name for a timed run, or use watch/report on an existing job")
    else:
        args = parser.parse_args()
        job = args.job
    if args.mode == "report" and not (job / "config.json").is_file():
        parser.error("No config.json in this job directory")
    if args.mode != "watch":
        if args.target_speedup is not None and (not args.baseline or not math.isfinite(args.target_speedup) or args.target_speedup <= 0):
            parser.error("--target-speedup requires a positive finite value and --baseline")
        if args.baseline and not finished(args.baseline, planned(args.baseline)):
            parser.error("Baseline job missing or incomplete")
    folder = Path.home() / "vlm-profiles" / (job.name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True, mode=0o700)
    samples, launch, exit_time, code = [], None, None, 0
    if args.mode != "report":
        url = endpoint(args.server)
        if args.mode == "generate":
            launch = time.time()
            options = (["--job-name", args.job_name, "--server", args.server, *forwarded]
                       if args.baseline else sys.argv[2:])
            child = subprocess.Popen([sys.executable, "scripts/vlm_suite.py", "generate", *options])
            try:
                samples = monitor(job, url, folder, 0, child.pid, child)
            finally:
                code = child.wait()
                exit_time = time.time()
        elif not finished(job, planned(job)):
            print("Ctrl-C ends monitoring only. Waiting for trials and sampling every ~1 s.", flush=True)
            samples = monitor(job, url, folder, args.gpu, args.pid)
        else:
            print("Job already complete. Reporting stored trials only.")
    result = report(job, folder, samples, launch, exit_time, getattr(args, "baseline", None), getattr(args, "target_speedup", None))
    if not code and "comparison_error" in result:
        return 2
    if not code and result.get("comparison", {}).get("target_met") is False:
        return 3
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as exc:
        sys.exit(f"Profile error: {exc}")
