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

A full pass has 25,151 questions. Ten rule-based datasets cover 20,461 questions
and nine judge-based datasets cover 4,690. A plan marked `locked` has an
expected digest. Run `verify` to check local availability.

### Prepare the data

Choose a data directory with room for the source documents, extracted images
and annotations. The default is the ignored `data/` directory in the checkout.
Keep the same `SEM_DATA_DIR` and Hugging Face cache (`HF_HOME`) between commands.

```bash
export SEM_DATA_DIR="$HOME/datasets/jp-vlm-benchmarks"
```

For the default Stockmark slides install Poppler on the preparation host.
On macOS use Homebrew.

```bash
brew install poppler
```

On Debian or Ubuntu install the utilities package.

```bash
sudo apt install poppler-utils
```

Run the following command on a connected machine. It loads all 19 selections,
including those that already have locks. It checks counts, unique IDs, references,
prompt construction, image decoding, declared files and task digests.
No model or judge is needed.

```bash
python scripts/vimal_benchmarks.py prepare
```

Seven selections need initial locks. Only missing entries are added and only
when the whole selection passes. A failed run retains completed downloads for
the next attempt. Inspect `$SEM_DATA_DIR/vimal-readiness.json` for each
dataset's status, expected and observed counts, image counts and errors.
A `validated` row still needs a committed lock. After success review and
commit the change to `src/simple_evals_mm/datasets.lock.json` and run
`uv sync --frozen` again. A subsequent prepare checks the existing hashes.

To check the selected data without fetching any sources, run this on the
evaluation host. The command exits with an error for missing locks, unavailable
inputs or a digest mismatch. It leaves the lock unchanged. Use `--output`
on either command to save separate readiness reports.

```bash
python scripts/vimal_benchmarks.py verify
```

Generation and regrading use cached dataset inputs. For a separate compute
host, make the prepared data and the pinned Hugging Face datasets cache
available there in accordance with each dataset's terms. Keep the JaWildText
and mirrored slide splits named `train` reserved for evaluation.

### Original BusinessSlideVQA

The default `businessslidevqa_stockmark` uses the 220 questions published by
[Stockmark](https://github.com/stockmarkteam/business-slide-questions).
To prepare only the slides, use the dataset filter. Filters also work for
`plan` and `verify` and accept comma-separated IDs.

```bash
python scripts/vimal_benchmarks.py prepare -d businessslidevqa_stockmark
```

On first use the loader resolves the Stockmark GitHub commit, downloads
`vqa.json` and `pdf_urls.txt` at that commit and records the immutable URLs
and file hashes in the proposed lock. Subsequent machines reuse that commit.
Under `$SEM_DATA_DIR/businessslidevqa_stockmark/` the loader keeps the following files.

| Path | Contents |
|---|---|
| `metadata/`, `revision.json` | Original questions, source URLs and initial commit |
| `pdfs/` | Publisher PDFs cached by URL hash, validated against content hashes |
| `images/` | Only the requested pages, rendered as PNG with Poppler at 200 DPI |
| `manifest.json` | Source and page hashes, page numbers, question IDs, image sizes and renderer version |
| `failed.json` | Download and rendering errors and missing pages with affected question IDs |

The loader matches each filename's document hash against the SHA-256 of its URL
and uses the one-based page number. It retries transient HTTP errors up to
three attempts. Completed files are reused and interrupted files restart.
If a URL breaks, inspect the failures and restore a verified copy where
permitted. Run the same command again. A changed PDF, unresolved page or
different render cannot silently replace locked data. Keep original PDFs and
rendered pages out of Git and public job exports. Preserve the prepared images
across machines because different Poppler or font versions can change pixels.

For historical runs using the 216-question llm-jp mirror, add `--slides mirror`
to each command, including `generate`, `grade` and `report`. It requires mirror
access and changes the suite total to 25,147. No automatic fallback occurs.
Scores from these two question sets must be reported separately.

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
| `businessslidevqa_stockmark` | Original 220 questions, one rendered slide per question, SEM Japanese short-answer prompt and binary judge. |
| `businessslidevqa`, `hakushobench` | Optional 216-question slide mirror and Direct HakushoBench respectively. |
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
