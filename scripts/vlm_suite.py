"""Plan, prepare and compare the Japanese VLM suite using the installed SEM checkout."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from simple_evals_mm import cli, compare, datalock, sources
from simple_evals_mm.dataset import get_dataset
from simple_evals_mm.store import JobStore

if __name__ == "__main__" and not __package__:
    from vlm_prepare import prepare
else:
    from scripts.vlm_prepare import prepare

STOCKMARK = "businessslidevqa_stockmark"
MIRROR = "businessslidevqa"

RULES = {
    "cvqaja_direct": 200, "jmmmu_verified": 1320, "jmmmu_pro_ja": 1320, "mechaja_v2_full": 3990,
    "jawildtext_receipt": 1151, "jawildtext_handwriting": 1065,
    "docvqa_anls": 5349, "infovqa_anls": 2801, "chartqa_relaxed": 2500, "realworldqa_rule": 765,
}
QA = {
    "ccocrjavqa": 145, "heronbench": 88, "jamultiimage": 53, "javlmbench": 49, "jdocqa": 861,
    "jgraphqa": 196, STOCKMARK: 220, "hakushobench": 2053,
}
DENSE = {"jawildtext_dense": 1025}
SUITES = {"rules": RULES, "qa": QA, "dense": DENSE, "all": RULES | QA | DENSE}
WILD = ("jawildtext_dense", "jawildtext_receipt", "jawildtext_handwriting")


def selection(group: str, slides: str = "stockmark", datasets=None) -> dict:
    suite = dict(SUITES[group])
    if slides == "skip":
        suite.pop(STOCKMARK, None)
    elif slides == "mirror" and STOCKMARK in suite:
        suite.pop(STOCKMARK)
        suite[MIRROR] = 216
    if datasets:
        requested = {n.strip() for arg in datasets for n in arg.split(",")}
        if unknown := requested.difference(suite):
            raise ValueError(f"not in selected suite: {sorted(unknown)}")
        suite = {name: count for name, count in suite.items() if name in requested}
    return suite


def generate(args, suite: dict) -> int:
    """One SEM job stores all selected datasets. Grade with separate, explicit judge settings."""
    options = []
    if args.preset is not None:
        options.extend(["--preset", args.preset])
    if args.effort is not None:
        options.extend(["--effort", args.effort])
    for value in args.model_arg:
        options.extend(["--model-arg", value])
    if args.limit is not None:
        options.extend(["-l", str(args.limit)])
    if args.n_concurrent is not None:
        options.extend(["-n", str(args.n_concurrent)])
    if args.image_workers is not None:
        options.extend(["--image-workers", str(args.image_workers)])
    if args.dry_run:
        options.append("--dry-run")
    return cli.main(["run", "-m", args.model, "--server", args.server, "--job-name", args.job_name,
                     "-d", ",".join(suite), "-k", str(args.attempts),
                     "--temperature", "0", "--max-output-tokens", str(args.max_tokens),
                     "--generate-only", *options])


def grade(job: str, group: str, judge: str | None, slides: str = "stockmark", *,
          judge_base_url: str | None = None, judge_api_key_name: str | None = None, datasets=None) -> int:
    options = {"--judge-model": judge, "--judge-base-url": judge_base_url, "--judge-api-key-name": judge_api_key_name}
    if (group == "rules" and any(v is not None for v in options.values())) or (group != "rules" and not judge):
        raise ValueError("use --judge only for qa and dense, where it is required")
    suite = selection(group, slides, datasets)
    store = JobStore.from_path(job)
    missing = set(suite) - set(store.datasets())
    if missing:
        raise ValueError(f"{job} lacks datasets {sorted(missing)}")
    status = cli.main(["job", "regrade", job, "-d", ",".join(suite),
                       *(f"{k}={v}" for k, v in options.items() if v is not None)])
    if status == 0 and "jawildtext_receipt" in suite:
        _, grades = store.read_verification("jawildtext_receipt")
        summary = receipt_summary(grades)
        if summary:
            print("jawildtext_receipt  "
                  "scored={scored}  raw_json={raw_json}  fenced_objects={fenced_objects}  "
                  "schema_valid={schema_valid}  strict_f1={strict_f1:.4f}  f1={f1:.4f}".format(**summary))
    return status


def receipt_summary(grades: dict) -> dict:
    """Keep the raw-only baseline on the same denominator, including policy zeros."""
    rows = [r for attempt in grades.values() for r in attempt if r.reward is not None]
    if not rows:
        return {}
    details = [r.details or {} for r in rows]
    return {"scored": len(rows), "raw_json": sum(bool(d.get("json_valid")) for d in details),
            "fenced_objects": sum(bool(d.get("fenced_json")) for d in details),
            "schema_valid": sum(bool(d.get("schema_valid")) for d in details),
            "strict_f1": mean(r.reward if d.get("json_valid") else 0.0 for r, d in zip(rows, details)),
            "f1": mean(r.reward for r in rows)}


def read_dataset(store: JobStore, name: str) -> dict:
    """Freeze the current verification, match by task ID, and refuse incomplete comparisons."""
    vid, grades = store.read_verification(name)
    entry = store.data_entry(name)
    attempts = store.read_config()["n_attempts"][name]
    if not vid or set(grades) != set(range(1, attempts + 1)) or entry["data_lock"] != "ok":
        raise ValueError(f"{store.dir}/{name}: unverified, incomplete or unlocked job")
    scores, categories = defaultdict(list), defaultdict(list)
    causes, images, references = Counter(), {}, {}
    fields = defaultdict(list)
    summaries = []
    ids = None
    for k in sorted(grades):
        ts = store.read_trials(name, k)
        trials = {t.task_name: t for t in ts}
        results = {r.task_id: r for r in grades[k]}
        if (len(ts) != entry["n_tasks"] or len(trials) != len(ts) or len(results) != len(grades[k])
                or trials.keys() != results.keys() or (ids is not None and ids != set(trials))):
            raise ValueError(f"{name} attempt {k}: missing or duplicate IDs")
        ids = set(trials)
        for key, r in results.items():
            if r.reward is None:
                raise ValueError(f"{name}/{key} attempt {k}: excluded failure {r.cause}, resume or regrade first")
            scores[key].append(r.reward)
            if r.category:
                categories[r.category].append(r.reward)
            if r.cause:
                causes[r.cause] += 1
            traj = trials[key].trajectory
            if traj and key not in images:
                images[key] = tuple(p.source.path for step in traj.steps if step.source == "user"
                                    and isinstance(step.message, list) for p in step.message if p.source)
            details = r.details or {}
            if "reference_option" in details:
                ref = details["reference_option"]
                if references.setdefault(key, ref) != ref:
                    raise ValueError(f"{name}/{key}: reference changed between attempts")
            for field, ok in details.get("field_correct", {}).items():
                fields[field].append(int(ok))
            if name == "jawildtext_receipt":
                for field in ("json_valid", "fenced_json", "schema_valid", "possible_total_tax_swap"):
                    fields[field].append(int(details.get(field, False)))
                steps = traj.agent_steps if traj else []
                finish = (steps[-1].extra or {}).get("finish_reason") if steps else None
                summaries.append({"id": key, "attempt": k, "score": r.reward, "details": details,
                                  "finish_reason": finish, "cause": r.cause})
    per_item = {key: mean(values) for key, values in scores.items()}
    if not per_item:
        raise ValueError(f"{name}: empty evaluation")
    return {**({"receipt_summary": receipt_summary(grades)} if name == "jawildtext_receipt" else {}),
            "verification": vid, "revision": entry.get("revision"), "tasks_sha256": entry["tasks_sha256"],
            "score": mean(per_item.values()), "n": len(per_item), "attempts": attempts, "reference_options": references,
            "causes": dict(causes), "items": per_item, "images": images, "categories": {k: mean(v) for k, v in categories.items()},
            "fields": {k: {"rate": mean(v), "n": len(v)} for k, v in fields.items()}, "receipts": summaries}


def paired(a: dict, b: dict) -> dict:
    if a["items"].keys() != b["items"].keys() or a["attempts"] != b["attempts"]:
        raise ValueError("different question IDs or attempt counts")
    changes = []
    groups = defaultdict(list)
    counts = Counter()
    binary = all(v in (0, 1) for run in (a, b) for v in run["items"].values())
    for key in sorted(a["items"]):
        x, y = a["items"][key], b["items"][key]
        delta = y - x
        groups[a["images"].get(key) or (key,)].append(delta)
        kind = "gain" if delta > 0 else "regression" if delta < 0 else "tie"
        counts[kind] += 1
        if binary:
            counts[("both_wrong", "candidate_only", "baseline_only", "both_right")[int(2*x + y)]] += 1
        if delta:
            changes.append({"id": key, "baseline": x, "candidate": y, "delta": delta})
    # Resample identical image groups together, keeping question weighting within the sample.
    rng = np.random.default_rng(0)
    totals = np.array([sum(g) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    draws = []
    for _ in range(1000):
        take = rng.integers(len(groups), size=len(groups))
        draws.append(totals[take].sum() / sizes[take].sum())
    return {"delta": b["score"] - a["score"], "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "counts": dict(counts), "changes": sorted(changes, key=lambda c: c["delta"])}


def jmmmu_formats(standard: dict, vision: dict) -> dict:
    """Match original IDs and answer keys, excluding unaligned pairs from the denominator."""
    a, b = standard["items"], vision["items"]
    ar, br = standard["reference_options"], vision["reference_options"]
    shared = a.keys() & b.keys()
    aligned = sorted(k for k in shared if ar.get(k) and ar[k] == br.get(k))
    # Count outcomes that hold on every attempt, leaving mixed outcomes separate.
    lost = [k for k in aligned if a[k] == 1 and b[k] == 0]
    return {"aligned": len(aligned), "unpaired": sorted(a.keys() ^ b.keys()),
            "unverified_or_different_answers": sorted(shared.difference(aligned)),
            "standard_only": lost, "standard_only_rate": len(lost) / len(aligned) if aligned else None,
            "vision_only": [k for k in aligned if b[k] == 1 and a[k] == 0],
            "vision_minus_standard": mean(b[k] - a[k] for k in aligned) if aligned else None}


def generation_settings(st: JobStore) -> dict:
    cfg = st.read_config()
    lock = st.read_lock()
    sampler = (lock.get("sampler") or {}).get("config") or {}
    settings = {k: (v or {}).get("value") for k, v in (sampler.get("settings") or {}).items()}
    keys = ("max_output_tokens", "temperature", "top_p", "top_k", "effort")
    return {"settings": {k: settings.get(k, cfg.get(k)) for k in keys},
            "server_digest": (lock.get("server") or {}).get("digest")}


def report(paths: list[str], suite: dict) -> dict:
    stores = [JobStore.from_path(p) for p in paths]
    for st in stores:
        if not st.exists():
            raise ValueError(f"{st.dir}: missing job")
        if missing := set(suite) - set(st.datasets()):
            raise ValueError(f"{st.dir}: missing datasets {sorted(missing)}")
        problems = st.check()
        if problems:
            raise ValueError(str(problems))
    if len(stores) == 2:
        check = compare.compare(paths, datasets=list(suite))
        for name, result in check["datasets"].items():
            if result["status"] != "ok":
                raise ValueError(f"{name}: {result['notes']}")
    jobs, deltas = [], {}
    for st in stores:
        results = {name: read_dataset(st, name) for name in suite}
        for name, result in results.items():
            result["expected"] = suite[name]
            result["full_dataset"] = result["n"] == suite[name]
        job = {"path": st.dir, "model": st.read_config()["model"], "datasets": results, **generation_settings(st)}
        if "jmmmu_verified" in results and "jmmmu_pro_ja" in results:
            job["jmmmu_formats"] = jmmmu_formats(results["jmmmu_verified"], results["jmmmu_pro_ja"])
        if all(name in results for name in WILD):
            job["jawildtext"] = mean(results[name]["score"] for name in WILD)
        jobs.append(job)
    if len(stores) == 2:
        for key in ("temperature", "max_output_tokens"):
            if jobs[0]["settings"][key] != jobs[1]["settings"][key]:
                raise ValueError(f"incompatible generation settings: {key}")
        for name in suite:
            a, b = (j["datasets"][name] for j in jobs)
            if a["revision"] != b["revision"]:
                raise ValueError(f"{name}: dataset revisions differ")
            for k in range(1, a["attempts"] + 1):
                if compare.prompt_fingerprints(stores[0], name, k)[0] != compare.prompt_fingerprints(stores[1], name, k)[0]:
                    raise ValueError(f"{name}: prompts differ on attempt {k}")
            deltas[name] = paired(a, b)
    return {"jobs": jobs, "paired": deltas}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "prepare", "verify", "generate", "grade", "report"):
        p = sub.add_parser(command)
        p.add_argument("--slides", choices=("stockmark", "mirror", "skip"), default="stockmark",
                       help="original Stockmark PDFs (220), llm-jp mirror (216), or skip the slide dataset")
        p.add_argument("-d", "--dataset", action="append", help="limit to named datasets, comma separated")
        if command in ("prepare", "verify"):
            p.add_argument("--output", type=Path, help="readiness JSON (default SEM_DATA_DIR/vlm-readiness.json)")
        if command == "grade":
            p.add_argument("job")
            p.add_argument("--suite", choices=["rules", "qa", "dense"], required=True)
            cli.add_judge_options(p, suite=True)
        else:
            p.add_argument("--suite", choices=SUITES, default="all")
        if command == "generate":
            p.add_argument("--model", required=True, help="SEM model slug including the provider")
            p.add_argument("--preset", help="SEM model family or none")
            p.add_argument("--effort", help="reasoning effort supported by the preset")
            p.add_argument("--model-arg", action="append", default=[], metavar="KEY=VALUE",
                           help="option passed to the model preset, repeatable")
            p.add_argument("--server", required=True, help="path to the SEM server manifest")
            p.add_argument("--job-name", required=True)
            p.add_argument("--limit", type=positive)
            p.add_argument("-n", "--n-concurrent", type=positive, help="concurrent generation trials (default 4)")
            p.add_argument("--image-workers", type=positive, help="prepare file images ahead of requests (default off)")
            p.add_argument("--attempts", type=positive, default=1)
            p.add_argument("--max-tokens", type=positive, default=4096)
            p.add_argument("--dry-run", action="store_true")
        if command == "report":
            p.add_argument("baseline")
            p.add_argument("candidate", nargs="?")
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    suite = selection(args.suite, args.slides, args.dataset)
    if args.command == "plan":
        for name, count in suite.items():
            entry = datalock.entry(name) or {}
            ds = get_dataset(name)
            state = ("locked" if entry.get("n_tasks") == count and entry.get("tasks_sha256")
                     and entry.get("revision") == ds.revision else "prepare")
            print(f"{name:28s} {count:5}  {'judge' if ds.needs_judge else 'rule ':5}  {state}")
        label = "dataset" if len(suite) == 1 else "datasets"
        print(f"{len(suite)} {label}, {sum(suite.values())} questions per pass")
    elif args.command in ("prepare", "verify"):
        prepare(suite, verify=args.command == "verify", output=args.output)
    elif args.command == "generate":
        with sources.cache_only():
            return generate(args, suite)
    elif args.command == "grade":
        with sources.cache_only():
            return grade(args.job, args.suite, args.judge_model, args.slides, datasets=args.dataset,
                         judge_base_url=args.judge_base_url, judge_api_key_name=args.judge_api_key_name)
    else:
        doc = report([args.baseline] + ([args.candidate] if args.candidate else []), suite)
        args.output.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as exc:
        sys.exit(str(exc))
