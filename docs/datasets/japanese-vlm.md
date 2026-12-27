# Japanese VLM benchmark suite

Run the 17 selected benchmarks as 19 SEM datasets. The suite uses ordinary SEM
jobs. You can also use individual dataset IDs with the regular CLI. Generation
and grading are separate so one set of trials can be scored again.

## Before the first run

Use an editable checkout and follow [installation](../getting-started/installation.md).
From the repository root in the activated environment, inspect the dataset IDs,
question counts, scoring methods and lock status. This step runs offline.

```bash
python scripts/vlm_suite.py plan
```

A full pass has 25,151 questions. Ten rule-based datasets cover 20,461 questions
and nine judge-based datasets cover 4,690. A plan marked `locked` has an
expected digest. Run `verify` to check local availability.

### Prepare the data

Choose a data directory with room for the source documents, extracted images
and annotations. The default is the ignored `data/` directory in the checkout.
Keep the same `SEM_DATA_DIR` and Hugging Face cache (`HF_HOME`) between commands.

```bash
export SEM_DATA_DIR="$HOME/datasets/vlm-benchmarks"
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
python scripts/vlm_suite.py prepare
```

Seven selections need initial locks. Only missing entries are added and only
when the whole selection passes. A failed run retains completed downloads for
the next attempt. Inspect `$SEM_DATA_DIR/vlm-readiness.json` for each
dataset's status, expected and observed counts, image counts and errors.
A `validated` row still needs a committed lock. After success review and
commit the change to `src/simple_evals_mm/datasets.lock.json` and run
`uv sync --frozen` again. A subsequent prepare checks the existing hashes.

To check the selected data without fetching any sources, run this on the
evaluation host. The command exits with an error for missing locks, unavailable
inputs or a digest mismatch. It leaves the lock unchanged. Use `--output`
on either command to save separate readiness reports.

```bash
python scripts/vlm_suite.py verify
```

Generation and regrading use cached dataset inputs. For a separate compute
host, make the prepared data and the pinned Hugging Face datasets cache
available there in accordance with each dataset's terms. Keep the JaWildText
and mirrored slide splits named `train` reserved for evaluation.

### Original BusinessSlideVQA

The default `businessslidevqa_stockmark` uses the 220 questions published by
[Stockmark](https://github.com/stockmarkteam/business-slide-questions).
To prepare only the slides, use the dataset filter. All six commands accept
`-d` with comma-separated IDs from the selected suite. Use `--suite qa`
when grading only the slides.

```bash
python scripts/vlm_suite.py prepare -d businessslidevqa_stockmark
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

### Recover missing publisher PDFs

After a failed preparation, list the missing documents, expected filenames,
page numbers and questions. This reads cached metadata offline.

```bash
python scripts/stockmark_recovery.py
```

Obtain the original editions from authorized sources. Save them with the listed
filenames in the printed `recovery/` directory, or use `--pdf-dir` for a separate
directory. A filename shared by multiple sources uses the original URL's SHA-256
and a `.pdf` suffix. Check the staged copies without installing them.

```bash
python scripts/stockmark_recovery.py --pdf-dir ~/reviewed-slides
```

The check validates the PDF structure, any known hashes and the ability to render
each requested page. Before the first lock there may be no trusted hash. Compare
each requested page with its question and check the report title and date.
Remove any uncertain copies from the staging directory. Import the matching
files only after that review.

```bash
python scripts/stockmark_recovery.py --pdf-dir ~/reviewed-slides --apply
```

Import leaves existing cached files, the manifest and the dataset lock intact.
It can install individual valid copies even if others fail. Rerun `prepare`
for the slides to update the manifest and render the missing pages. Only the
complete 220-question set can be locked. Verify it offline after preparation.

```bash
python scripts/vlm_suite.py verify -d businessslidevqa_stockmark
```

### Run other datasets while resolving missing sources

Add `--slides skip` at every step to run the 18 other datasets (24,931 questions).
Use separate readiness files to retain the full-suite diagnostic report.

```bash
python scripts/vlm_suite.py prepare --slides skip --output "$SEM_DATA_DIR/ready-18.json"
```

Confirm that all 18 can be loaded offline.

```bash
python scripts/vlm_suite.py verify --slides skip --output "$SEM_DATA_DIR/check-18.json"
```

Keep the same selection for generation, grading and reporting. After recovery,
run `-d businessslidevqa_stockmark` under a different job name. Without an
explicit slide option the full suite still requires all 220 questions.

For historical runs using the 216-question llm-jp mirror, add `--slides mirror`
to each command, including `generate`, `grade` and `report`. It requires mirror
access and changes the suite total to 25,147. No automatic fallback occurs.
Scores from these two question sets must be reported separately.

## Repeated JaWildText image IDs

The receipt and handwriting splits each reuse some `image_id` values. SEM keeps
every row. The first occurrence keeps the source ID and later occurrences get
`-2`, `-3` and so on in the pinned split order. A rename warning is expected.
Preparation still checks for 1,151 receipt tasks and 1,065 handwriting tasks
with unique task IDs. After an earlier failure, rerun `prepare` using the same
data directory and Hugging Face cache.

## Generate

Start a [local server](../models/local-models.md) and use its manifest.
Set `MODEL` to the full SEM model slug, including the provider. For a model
without a registered preset, pass `--preset FAMILY` or `--preset none`.
Use `--effort` and repeat `--model-arg KEY=VALUE` for supported settings.
Keep machine-specific launch scripts in the ignored `.local/` directory and
run outputs under `jobs/`. Job configurations and reports include model IDs
and may contain absolute paths. Review them before sharing.

To check two questions per dataset, use a fresh job name and the manifest
for the running server. Omit the limit for a full run.

```bash
python scripts/vlm_suite.py generate --model "$MODEL" --limit 2 \
    --server jobs/_servers/model.json --job-name run-a
```

Defaults are one attempt, temperature zero and 4,096 output tokens. Adjust
the attempt count and budget with `--attempts` and `--max-tokens`. Inspect
image order, the rendered template and truncation before a full run. Use
`--dry-run` to check the plan. Resume interrupted generation by repeating
the same command. For comparisons, use the same data selection and budget
with a different job name and the corresponding server manifest.

### Profile throughput

Use `-n` or `--n-concurrent` to set the number of concurrent trials (default 4).
The server controls its own batch size. Use `--image-workers` to warm the
existing in-memory PNG cache in parallel with inference. It is off by default.
Workers process declared `image` and `images` files, with up to two additional
tasks queued per worker beyond the active trials. Each worker may decode a
large document at full resolution. Lower the worker count if host memory is
tight. Both settings are recorded per session. Neither changes image resizing,
the PNG encoder, the prompts or decoding settings.

For example, compare a new job with the two-question sample above. Use matching
model options, datasets, slide selection, sample size and cache conditions. Use
a dedicated server so its counters reflect only this job.

```bash
python .local/vlm_profile.py generate --model "$MODEL" --limit 2 \
    --server jobs/_servers/model.json --job-name run-b \
    --n-concurrent 16 --image-workers 4 --baseline jobs/run-a
```

The profiler saves samples and a summary under `~/vlm-profiles/`. The generation
rate divides successful trials by the first-to-last trial span, including
image waits. Startup is reported separately. Timing fields include background
encoding (`image_prefetch_s`), time spent waiting for it (`image_wait_s`) and
foreground Chat Completions request preparation (`request_prepare_s`).
These intervals overlap. Per-dataset summaries include prompt token counts.

To compare completed jobs without another generation pass, use the following.

```bash
python .local/vlm_profile.py report jobs/run-b --baseline jobs/run-a
```

Comparisons require complete single-session jobs with intact trial files, no
reused trials, and matching tasks, model files, templates, sampling options
and sent inputs. Server scheduling flags may differ. Add `--target-speedup N`
to either command to test a positive throughput multiplier. Exit code 3 means
the target was missed or failures or length stops increased. Exit code 2
indicates an invalid comparison or usage error. A failed generator retains
its own exit code. Review changed answers and grade both jobs separately
before accepting a configuration.

## Grade each job

Grade the deterministic group without a judge.

```bash
python scripts/vlm_suite.py grade jobs/run-a --suite rules
```

To rescore only the receipts from a saved job, run the following command.
It keeps the original responses and previous verification, and makes the new
verification current. Use the same verifier for both jobs in a comparison.

```bash
python scripts/vlm_suite.py grade jobs/run-a --suite rules -d jawildtext_receipt
```

The last line and the report's `receipt_summary` give the mean document F1
alongside `strict_f1`, the original score requiring raw JSON. Both means count
cut-off responses as zero. `scored` includes these zeros. `raw_json` counts
responses that are valid JSON as returned. `fenced_objects` counts objects
successfully decoded from a Markdown block. `schema_valid` counts decoded
objects that follow the requested schema. Numeric fields can match reference
strings for F1 even when they fail the string-or-null schema.

For the eight general QA datasets, choose a judge explicitly. The following
example sends questions, references and predictions to a paid API. Use it only
when that route is appropriate. A supported local judge slug also works.

```bash
python scripts/vlm_suite.py grade jobs/run-a --suite qa \
    --judge openai/gpt-5.1-2025-11-13
```

For either `qa` or `dense`, you can also use an OpenAI-compatible Chat Completions
judge. Set `JUDGE_API_KEY` in the shell or the checkout's ignored `.env` file.
Give the model ID exactly as the server expects it, including any slashes.

```bash
python scripts/vlm_suite.py grade jobs/run-a --suite qa \
    --judge org/model-v2 --judge-base-url https://judge.example.test/v1
```

Change `qa` to `dense` to grade Dense STVQA. To use a different key, add
`--judge-api-key-name TEAM_API_KEY` and set `TEAM_API_KEY` locally.
See [Custom judges](../jobs/regrade.md#custom-judges) for endpoint and privacy details.

For Dense STVQA you can also use the local low-effort judge preset. Set
`VLLM_BASE_URL` to the judge's OpenAI-compatible endpoint with its reasoning
parser configured. Verify the served model ID before grading.

```bash
python scripts/vlm_suite.py grade jobs/run-a --suite dense \
    --judge vllm/openai/gpt-oss-20b
```

Repeat the grading commands for the candidate job. A new grade creates a new
verification ID. Use `--suite rules`, `--suite qa` or `--suite dense` consistently
to prepare, generate and compare only one of these groups.

## Compare

Produce a JSON report for one job by omitting the second job, or for two jobs
as follows. Keep reports under the ignored jobs directory.

```bash
python scripts/vlm_suite.py report jobs/run-a jobs/run-b \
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
| `jawildtext_receipt` | Accept a JSON object either raw or in a single Markdown code block. Score normalized nonempty field/value pairs as a multiset, including repeated item fields. Report mean document F1. Header accuracy uses references with each field present. |

The [reference receipt scorer](https://github.com/llm-jp/llm-jp-eval-mm/blob/677ebdd627d9fbb3ea87693f24cc4e6d97c4a799/src/eval_mm/metrics/jawildtext_receipt_kie_scorer.py)
recognizes fenced JSON. This suite accepts a complete block with triple
backticks on separate lines and an optional `json` label. Surrounding prose,
multiple blocks, duplicate keys and invalid JSON still score zero.

The [JaWildText protocol](https://llm-jp.github.io/jawildtext/evaluation.html)
gives equal weight to the three scores. Receipt matching ignores item order and
does not test whether two values belong to the same line. Schema validity is
reported separately. Task-specific prompt wording, normalization, parser and
judge choices define the suite's protocol. Check parity against the reference
evaluators before comparing these scores with published model cards.
