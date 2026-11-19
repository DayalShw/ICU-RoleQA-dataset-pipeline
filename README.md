ICU-ROLEQA: daatset construction pipeline
-----------------------------------------

This repository contains the code used to create ICU-RoleQA. It is a datset of question-answer triples based on published open source intensive care guidelines. Each question has three answers, written for a physician, an ICU nurse and a medical student. All three answers are based on the same question and source guideline, but are adapted to the responsibilities of each role.


What is here:
-------------
    2_multimodal_parser.py: 
    turns guideline PDFs into clean text, page by page    

    3_generate_questions.py: 
    generates clinical questions from each guideline

    4_generation_and_filter_pipeline.py: 
    generates the three role answers and runs the staged filter 

    5_deduplication_questions.py:
    reports near duplicate questions, it's supposed to be run after generating questions. This step is OPTIONAL and is for users who want to examine similarities between generated questions.

    build_squad.py:
    writes the SQuAD-format release file from the master dataset

    config.py:
    models, thresholds, paths, and all the settings

    pipeline_utils.py:
    shared helpers

    prompts/:
    every prompt used for generation and judging

    sources.csv:
    the source guidelines: filename, title, URL, licence, date accessed and domain

    check_sources.py:
    checks sources.csv against the files on disc

    sample for review

    


What is here
------------

    2_multimodal_parser.py                turns guideline PDFs into clean text,
                                          page by page
    3_generate_questions.py               generates clinical questions from
                                          each guideline
    4_generation_and_filter_pipeline.py   generates the three role answers and
                                          runs the staged filter
    5_deduplicate_questions.py            reports near-duplicate questions
    build_squad.py                        writes the SQuAD-format release file
                                          from the master dataset
    config.py                             models, thresholds, paths, word limits
    pipeline_utils.py                     shared helpers
    prompts/                              every prompt used for generation and
                                          judging
    sources.csv                           the source guidelines: filename,
                                          title, URL, licence, date accessed
                                          and domain
    check_sources.py                      checks sources.csv against the files
                                          on disk
    sample_for_review.py                  draws the stratified sample for
                                          expert review
    show_triple.py                        prints one triple for inspection

Numbering starts at 2. There is no step 1 script: source guidelines are
selected by hand and recorded in sources.csv.


What you need that is not here
------------------------------

The source PDFs. Every URL is in sources.csv. Download them into
data/guidelines_raw/.

API keys. Create a .env file in the repository root:

    DEEPSEEK_API_KEY=...
    DEEPINFRA_API_KEY=...

The extracted guideline texts and the dataset. Both are published with the
dataset on PhysioNet, so they are not duplicated here.


Running it
----------

    pip install -r requirements.txt

    python 2_multimodal_parser.py                PDFs to data/enriched/*.txt
    python 3_generate_questions.py               text to data/question_pool.jsonl
    python 4_generation_and_filter_pipeline.py   questions to dataset_master.jsonl
    python 5_deduplicate_questions.py            report only, nothing is deleted
    python build_squad.py                        master to the SQuAD release file

Each stage keeps a ledger, so re-running skips work already done.
data/dataset_master.jsonl is the source of truth. The SQuAD file is a view of
it and can be regenerated at any time.


Answer filtering
----------------

Every answer passes a staged filter. All judging is done by a model from a
different family than the generator, so no model grades its own output. The
stages check faithfulness against the source guideline, comprehensiveness
against the required elements for each role, professional scope, fluency, and
differentiation between the three answers. Every verdict is kept in the
record's metadata. The stages are described in full in the dataset
documentation on PhysioNet.


Licence
-------

The code in this repository is released under the MIT licence, in the LICENSE
file. The dataset is licensed separately. The source guidelines are CC BY 4.0
and their attribution is recorded in sources.csv.


Citation
--------

[ADD once the PhysioNet DOI is issued]
