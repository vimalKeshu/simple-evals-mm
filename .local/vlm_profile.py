#!/usr/bin/env python3
"""Profile a single-GPU SEM VLM run. Standard library only, Python 3.10+.

  python ~/vlm_profile.py report jobs/pilot
  python ~/vlm_profile.py watch jobs/pilot --server jobs/_servers/model.json
  python ~/vlm_profile.py generate --model ... --job-name pilot2 --server ... [other suite options]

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
                reasons = [(step.get("extra") or {}).get("finish_reason") for step in traj.get("steps", [])
                           if step.get("source") == "agent" and not step.get("is_copied_context")]
                yield {"dataset": path.parent.name, "start": datetime.fromisoformat(rec["started_at"]).timestamp(),
                       "end": datetime.fromisoformat(rec["finished_at"]).timestamp(),
                       "failed": bool(rec.get("exception_info")), "length": "length" in reasons,
                       "retries": extra.get("retries", 0), "duration_s": num(extra.get("duration_seconds")),
                       "tokens": (a.get("usage") or {}).get("completion_tokens") or 0}


def trial_stats(rows):
    ok = [r for r in rows if not r["failed"]]
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    durations = [r["duration_s"] for r in ok]
    return {"trials": len(rows), "failures": len(rows)-len(ok), "length_stops": sum(r["length"] for r in ok),
            "retries": sum(r["retries"] for r in rows), "span_s": span,
            "success_per_s": round(len(ok)/span, 4) if span > 0 else None,
            "p50_agent_s": pct(durations, .50), "p95_agent_s": pct(durations, .95),
            "mean_output_tokens": round(mean(r["tokens"] for r in ok), 1) if ok else None}


def report(job, folder, samples, launch=None, exit_time=None):
    plan = planned(job)
    rows = list(trial_rows(job))
    summary = {"complete": finished(job, plan), "planned_trials": sum(plan.values()) or None,
               "samples": len(samples), "datasets": {}}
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
        if during:
            print("During observed generation:", len(during), "samples")
            print("  ".join(f"{k}={v['mean']}" for k, v in summary.items()
                            if isinstance(v, dict) and "mean" in v))
    else:
        warn("No completed, newly generated trials found. Check the job path and startup log.")
    if not summary["complete"]:
        warn("Partial job. Do not use this as a completed benchmark.")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("Results:", folder, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("report", help="read saved SEM trials").add_argument("job", type=Path)
    p = modes.add_parser("watch", help="attach without modifying or stopping the running job")
    p.add_argument("job", type=Path)
    p.add_argument("--server", help="SEM manifest (default http://<hostname>:8000)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--pid", type=int, help="optional Linux evaluation client PID, not the vLLM PID")
    p = modes.add_parser("generate", allow_abbrev=False,
                         help="launch and time a new scripts/vlm_suite.py generate job")
    p.add_argument("--job-name", required=True)
    p.add_argument("--server", required=True)
    if sys.argv[1:2] == ["generate"]:
        args, _ = parser.parse_known_args()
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
    folder = Path.home() / "vlm-profiles" / (job.name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True, mode=0o700)
    samples, launch, exit_time, code = [], None, None, 0
    if args.mode != "report":
        url = endpoint(args.server)
        if args.mode == "generate":
            launch = time.time()
            child = subprocess.Popen([sys.executable, "scripts/vlm_suite.py", "generate", *sys.argv[2:]])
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
    report(job, folder, samples, launch, exit_time)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as exc:
        sys.exit(f"Profile error: {exc}")
