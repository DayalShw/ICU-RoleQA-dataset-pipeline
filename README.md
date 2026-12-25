# ICU-RoleQA: dataset construction pipeline

This repository contains the code used to build ICU-RoleQA, a question-answering dataset based on published open-access intensive care guidelines. Each question has three answers,
written for a physician, an ICU nurse and a medical student. All three answers are based on the same question and source guideline, and are adapted to the responsibilities of each role.

The dataset is not included here. This repository holds only the code.

The code and data files use "triple" for what the paper calls QA pairs.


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

A high band means the three answers were close to each other.


## What is not here

**The source PDFs.** Every URL is in [`sources.csv`](sources.csv). They belong in `data/guidelines_raw/`.

**API keys.** Create a `.env` file in the repository root:

```
DEEPSEEK_API_KEY=...
DEEPINFRA_API_KEY=...
```
**The extracted guideline texts and the dataset.** Neither is included in this repository.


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

- **faithfulness**: Each answer is divided into individual claims, which are checked against the source guideline.
- **comprehensiveness**: The answer is checked for the information it is expected to cover for its intended role.
- **role boundary**: The answer is checked to ensure that it does not exceed the professional responsibilities of its intended role.
- **conciseness and fluency**: The answer is checked for fluency, and its word count is recorded against the defined word limit. Exceeding the word limit alone does not lead to rejection.
- **role differentiation**: The three answers are compared using semantic similarity to identify answers that are too similar to each other.

![The five filter stages](figures/figure2_filtering.png)

The code numbers these stages differently: `stage4` is role differentiation and `stage5` is conciseness and fluency. The names, not the numbers, identify the check.

When an answer fails an individual quality check, it is regenerated with feedback on what needs to be corrected, subject to the retry limit.

Some answers come out borderline rather than clearly passing or failing. Those are kept rather than dropped, and carry `flagged_for_review: true` in the released dataset, so anyone using it can read those answers and judge for themselves.

The model used for judging belongs to a different model family than the one used for answer generation. This was done to avoid having the same model evaluate its own answers.

The results of the quality checks are stored in the metadata of each record. Dropped answers and the reasons for dropping them are recorded in `data/logs/drops.jsonl`.



## Crash safety and the cache

Running the entire pipeline takes time and requires many API calls. We wanted to be able to stop a run and continue it later without having to repeat the work that was already done.

**Ledgers.** Each stage keeps track of the items it has already processed. These items are skipped when the script is run again. `EnrichmentLedger` in [`2_multimodal_parser.py`](phase1/2_multimodal_parser.py) and `GuidelineLedger` in [`3_generate_questions.py`](phase1/3_generate_questions.py), with their paths in [`config.py`](config.py).

**Atomic writes.** Instead of overwriting a file directly, the script first writes to a temporary file. Once the writing is complete, it replaces the original file. `atomic_write_text` in [`pipeline_utils.py`](pipeline_utils.py).

**Append and flush.** Each new record is appended to the output file and flushed immediately rather than waiting until the end of the run. If the run stops, the records already written are still in the file. `JsonlSink` in [`pipeline_utils.py`](pipeline_utils.py).

**Response cache.** Each API response is saved using a hash of the request. If the same request is made again, the saved response is used instead of making another API call. `ResponseCache` in [`pipeline_utils.py`](pipeline_utils.py).

The model, temperature, seed and token limit are also part of the hash. If any of these settings are changed, the cached responses for those requests will no longer be used. Changing the temperature re-runs every call.



## Reproducibility notes

A temperature of 0 and a fixed seed were used for both generation and judging. The exact model versions and settings are documented in [`VERIFICATION.md`](VERIFICATION.md).

Each record also contains metadata about the model, prompt checksums and settings used during its generation. This makes it possible to trace the conditions under which individual records were created.


## Citation

If you use ICU-RoleQA or its dataset construction pipeline in your research, please cite:

Dayal, S., & Aghaebrahimian, A. (2026).
Role-aware clinical question answering using Large Language Models in Intensive Care: Dataset Development and Experimental Evaluation.
arXiv:2612.41123.
https://arxiv.org/abs/2612.41123


## Licence

The code in this repository is released under the MIT licence, in [`LICENSE`](LICENSE).

The dataset is licensed separately. The source guidelines used in the published dataset carry a CC BY 4.0 licence, and their attribution details are provided in [`sources.csv`](sources.csv).

