# ICU-RoleQA: dataset construction pipeline

Code used to build ICU-RoleQA, a question-answer dataset derived from published open source intensive care guidelines. Each question has three answers, written for a physician, an ICU nurse and a medical student. All three answers are based on the same question and source guideline, but are adapted to the responsibilities of each role.

The dataset itself is sent for publication on PhysioNet; this repository holds only the code.

The code and data files use "triple" for what the paper calls a question with three role-specific answers (QA pairs).


## What's here

The pipeline runs in four steps, in this order:

![Dataset construction pipeline](figures/figure1_pipeline.png)

- [`2_multimodal_parser.py`](2_multimodal_parser.py) Converts guideline PDFs into clean text. Tables and figures
  are extracted using a vision model, and the extracted content is checked by a second model.

- [`3_generate_questions.py`](3_generate_questions.py) Generates clinical questions from each guideline and
  stores them in a common question pool.

- [`4_generation_and_filter_pipeline.py`](4_generation_and_filter_pipeline.py) Generates three role-specific answers
  for each question and performs the automated quality checks.

- [`build_squad.py`](build_squad.py) Converts the master dataset into SQuAD format.

Numbering starts at 2. There is no step 1 script: the source guidelines were selected by hand and recorded in `sources.csv`.

Supporting files:

- [`config.py`](config.py) Contains model configurations, thresholds, file paths, word limits and prompt filenames.

- [`pipeline_utils.py`](pipeline_utils.py) Contains shared functions for API calls, response caching, progress tracking and file writing.

- [`sample_for_review.py`](sample_for_review.py) Selects a stratified sample of the dataset for expert review and writes a blinded Word document to send to the reviewer.

- [`prompts/`](prompts/) has every prompt used for generation and judging.

- [`sources.csv`](sources.csv) Contains information about the source guidelines, including filename, title, URL, licence, access date and clinical domain.

- [`roles.md`](roles.md) Contains the definitions of the three clinical roles used in the generation prompts.

- [`data/review_sample.jsonl`](data/review_sample.jsonl) Contains the questions and answers selected for expert review, along with their similarity scores, sampling groups and random seed.

- [`VERIFICATION.md`](VERIFICATION.md) Describes the models, licences and settings used in the pipeline and the reasons for selecting them.

The sampling groups recorded in `data/review_sample.jsonl` refer to these bands, taken from the highest of the three pairwise answer similarities:

| band | highest similarity | meaning |
|---|---|---|
| high | 0.85 – 1.00 | closest to being judged too similar |
| mid | 0.78 – 0.85 | typical |
| low | below 0.78 | most clearly differentiated |

A high band means the three answers were close to each other, not that the answers are worse.


## What is not here

**The source PDFs.** Every URL is in [`sources.csv`](sources.csv). They belong in `data/guidelines_raw/`.

**API keys.** Create a `.env` file in the repository root:

```
DEEPSEEK_API_KEY=...
DEEPINFRA_API_KEY=...
```
**The extracted guideline texts and the dataset.** Both are published with the dataset on PhysioNet rather than duplicated here.



## Setup

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p data/guidelines_raw
```



## Running the pipeline

```bash
python 2_multimodal_parser.py              # PDFs        -> data/enriched/*.txt
python 3_generate_questions.py             # text        -> data/question_pool.jsonl
python 4_generation_and_filter_pipeline.py # questions   -> data/dataset_master.jsonl
python build_squad.py                      # master      -> the SQuAD release file
```
`data/dataset_master.jsonl` is the source of truth. The SQuAD file is a view of it and can be rebuilt at any time.



## How the filtering works

Before generating answers, each question is checked to see whether it allows three role-specific answers. Questions that would have essentially the same answer for all three roles are removed.
Each answer then passes through these checks, in this order:

- **faithfulness** — Each answer is divided into individual claims, which are checked against the source guideline.
- **comprehensiveness** — The answer is checked for the information it is expected to cover for its intended role.
- **role boundary** — The answer is checked to ensure that it does not exceed the professional responsibilities of its intended role.
- **conciseness and fluency** — The answer is checked for fluency, and its word count is recorded against the defined word limit. Exceeding the word limit alone does not lead to rejection.
- **role differentiation** — The three answers are compared using semantic similarity to identify answers that are too similar to each other.

![The five filter stages](figures/figure2_filtering.png)

The code numbers these stages differently: `stage4` is role differentiation and `stage5` is conciseness and fluency. The names, not the numbers, identify the check.

When an answer fails an individual quality check, it is regenerated with feedback on what needs to be corrected, subject to the retry limit.

Some answers come out borderline rather than clearly passing or failing. Those are kept rather than dropped, and carry `flagged_for_review: true` in the released dataset, so anyone using it can read those answers and judge for themselves.

The model used for judging belongs to a different model family than the one used for answer generation. This was done to avoid having the same model evaluate its own answers.

The results of the quality checks are stored in the metadata of each record. Dropped answers and the reasons for dropping them are recorded in `data/logs/drops.jsonl`.



## Crash safety and the cache

Running the entire pipeline requires a considerable amount of time and involves several API calls. The pipeline was therefore designed so that it can be stopped and restarted without repeating completed work.

**Ledgers.** Each stage maintains a ledger of completed items. When a script is restarted, the completed items are skipped.

**Atomic writes.** When an existing file needs to be replaced, the new content is first written to a temporary file. The original file is replaced only after the writing process is complete. This reduces the risk of incomplete files if the pipeline is interrupted.

**Append and flush.** New records are appended to the output files and flushed immediately. This helps preserve completed records if a run is interrupted.

**Response cache.** API responses are cached using a hash of the complete request. If the same request is made again, the cached response is used instead of making another API call.

The cache also takes the model, temperature, seed and token limit into account. Changing any of these settings creates a different request, meaning that the previously cached response will not be used. Users should keep this in mind when changing settings, as even a small change may result in additional API calls and costs.


## Reproducibility notes

A temperature of 0 and a fixed seed were used for both generation and judging. The exact model versions and settings are documented in [`VERIFICATION.md`](VERIFICATION.md).

Each record also contains metadata about the model, prompt checksums and settings used during its generation. This makes it possible to trace the conditions under which individual records were created.


## How to cite

(To be added once the paper has a DOI.)


## Licence

The code in this repository is released under the MIT licence, in [`LICENSE`](LICENSE).

The dataset is licensed separately. The source guidelines used in the published dataset carry a CC BY 4.0 licence, and their attribution details are provided in [`sources.csv`](sources.csv).

