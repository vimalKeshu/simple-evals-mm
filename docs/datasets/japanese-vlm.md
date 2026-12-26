# Japanese VLM benchmark suite

Run the 17 selected benchmarks as 19 SEM datasets. The suite uses ordinary SEM
jobs. You can also use individual dataset IDs with the regular CLI. Generation
and grading are separate so one set of trials can be scored again.

## Before the first run

Use an editable checkout and follow [installation](../getting-started/installation.md).
From the repository root in the activated environment, inspect the dataset IDs,
question counts, scoring methods and lock status. This step runs offline.

```bash
python scripts/vimal_benchmarks.py plan
```

A full pass has 25,147 questions. Ten rule-based datasets cover 20,461 questions
and nine judge-based datasets cover 4,686. The `ready` label identifies a
complete lock entry. Local data availability is checked at load time.

Six new data selections need task digests built from the real downloads.
The other five new protocols inherit exactly the tasks, file hashes and revisions
of their parent datasets. Prepare the pending entries on a networked machine.

```bash
python scripts/vimal_benchmarks.py prepare
```

This uses SEM's lock builder, checks the expected counts and revisions, and
writes the lock only if all pending datasets succeed. Existing lock entries are
preserved. Review and commit the resulting change to
`src/simple_evals_mm/datasets.lock.json` before running. Re-sync the editable
install after a commit. Keep the JaWildText and slide splits named `train`
reserved for evaluation.

## Generate

Start the model using [a local server](../models/local-models.md) and use its
manifest. Qwen uses vLLM with the qwen3.5 family preset, thinking disabled and
zero presence penalty. Sarashina uses the HF server with its optional dependencies.
Both profiles request temperature zero. Use identical limits across models.

For a smoke test, select two questions per dataset. Use a fresh job name and
omit the limit for the full run.

```bash
python scripts/vimal_benchmarks.py generate --model qwen --limit 2 \
    --server jobs/_servers/qwen.json --job-name qwen-smoke
```

Compare with the Japanese baseline on the same selection.

```bash
python scripts/vimal_benchmarks.py generate --model sarashina --limit 2 \
    --server jobs/_servers/sarashina.json --job-name sarashina-smoke
```

For a fine-tuned checkpoint, pass its SEM slug with `--model` and add
`--qwen-checkpoint` for the same Qwen settings. Defaults are one attempt and
4,096 output tokens. Adjust with `--attempts` and `--max-tokens`. A smoke
run tests plumbing only. Inspect image order, the rendered template and
truncation before committing to a full run. Use `--dry-run` to check the plan.
Resume interrupted generation by repeating the same command.

## Grade each job

Grade the deterministic group without a judge.

```bash
python scripts/vimal_benchmarks.py grade jobs/qwen-smoke --suite rules
```

For the eight general QA datasets, choose a judge explicitly. The following
example sends questions, references and predictions to a paid API. Use it only
when that route is appropriate. A supported local judge slug also works.

```bash
python scripts/vimal_benchmarks.py grade jobs/qwen-smoke --suite qa \
    --judge openai/gpt-5.1-2025-11-13
```

For the Dense STVQA group use the local low-effort judge preset. Set
`VLLM_BASE_URL` to the judge's OpenAI-compatible endpoint with its reasoning
parser configured. Verify the served model ID before grading.

```bash
python scripts/vimal_benchmarks.py grade jobs/qwen-smoke --suite dense \
    --judge vllm/openai/gpt-oss-20b
```

Repeat the grading commands for the candidate job. A new grade creates a new
verification ID. Use `--suite rules`, `--suite qa` or `--suite dense` consistently
to prepare, generate and compare only one of these groups.

## Compare

Produce a JSON report for one job by omitting the second job, or for two jobs
as follows. Keep reports under the ignored jobs directory.

```bash
python scripts/vimal_benchmarks.py report jobs/qwen-smoke jobs/sarashina-smoke \
    --output jobs/comparison.json
```

The report checks job hashes, dataset coverage, attempt counts, question IDs,
prompts, temperature, output budget and judge compatibility. Incomplete grades must be retried before
comparison. It records verification IDs, per-question means, failures, category
means, receipt diagnostics with finish reasons, and candidate minus baseline deltas.
Check `full_dataset` and the expected count before reporting a full run. Its paired 95%
interval uses 1,000 bootstrap samples of identical ordered image groups.
A point estimate from a tiny sample has little predictive value. Inspect the
original job trajectories by ID before interpreting a difference as a model error.

For JMMMU, `jmmmu_formats` matches the two formats by source ID and reference
letter. The report lists missing IDs and unverified or differing answer keys
separately. The `standard_only_rate` is the fraction of aligned questions answered
correctly on every standard attempt and incorrectly on every vision attempt.
It measures sensitivity to presentation, which can include layout and resolution.

## Protocols

| IDs | Definition |
|---|---|
| `ccocrjavqa`, `heronbench`, `jamultiimage`, `javlmbench`, `jdocqa`, `jgraphqa` | Existing JAMMEval refined short-answer datasets with SEM's binary judge. |
| `businessslidevqa`, `hakushobench` | Existing 216-question mirrored slide set and Direct HakushoBench. The [original slides](https://github.com/stockmarkteam/business-slide-questions) list 220 questions. |
| `cvqaja_direct` | Direct Japanese option prompt, no judge fallback. |
| `mechaja_v2_full` | [MECHA-ja v2 test](https://huggingface.co/datasets/llm-jp/MECHA-ja), including 70 multi-answer items. Match the set of selected letters exactly, rejecting duplicates. |
| `jmmmu_verified`, `jmmmu_pro_ja` | [JMMMU-Pro](https://huggingface.co/datasets/JMMMU/JMMMU-Pro) standard and vision configurations respectively. Vision gets the composite image and a generic instruction only. |
| `docvqa_anls`, `infovqa_anls` | Validation ANLS. Best lowercased and trimmed reference similarity, zero below 0.5. |
| `chartqa_relaxed` | Both equally sized test partitions, with per-partition means. Inclusive 5% numeric tolerance, exact zero, percentage support and case-insensitive text equality. |
| `realworldqa_rule` | Whole-answer matching after limited case, punctuation and answer-wrapper normalization. |
| `jawildtext_dense` | Judge only the final boxed answer. Invalid box scores zero. |
| `jawildtext_handwriting` | Join text polygons in annotation order with newlines. Apply NFKC and normalize whitespace within lines. Score one minus character error rate, floored at zero. |
| `jawildtext_receipt` | Strict JSON parsing. Score normalized nonempty field/value pairs as a multiset, including repeated item fields. Report mean document F1. Header accuracy uses references with each field present. |

The [JaWildText protocol](https://llm-jp.github.io/jawildtext/evaluation.html)
gives equal weight to the three scores. Receipt matching ignores item order and
does not test whether two values belong to the same line. Schema validity is
reported separately. Task-specific prompt wording, normalization, parser and
judge choices define this project's protocol. Check parity against the reference
evaluators before comparing these scores with published model cards.
