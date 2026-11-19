# Model verification

The six models this pipeline calls, with the licence, the checkpoint and the
precision each was served at.

Every generated record stores the five API model names in its `run_config`
block, so any triple can be traced back to the models that produced it. The
embedding model is not recorded there — it runs locally and is fixed in
`config.py`.

## Models

| Stage | Model | Licence | Commit | Served at |

| Generation | `deepseek-v4-flash` | MIT |`60d8d70` | fp8 weights, fp4 experts |
| Vision extraction | `Qwen/Qwen3-VL-235B-A22B-Instruct` | Apache 2.0 | `710c138` | fp8 |
| Page classification | `Qwen/Qwen3-VL-30B-A3B-Instruct` | Apache 2.0 | `9c4b90e` | fp8 |
| Cross-model verification | `google/gemma-4-31B-it-turbo` | Apache 2.0 | `842da37` | fp4 |
| Judging (all filter stages) | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | Apache 2.0 | `95a6d26` | fp8 |
| Answer similarity | `sentence-transformers/all-MiniLM-L6-v2` | Apache 2.0 | | runs locally |

Precisions checked 2026-11-13, along with the generation and vision licences.
The remaining licences and the three recorded commits carry over from
2026-08-26.

**Licence sources.** `deepseek-ai/DeepSeek-V4-Flash` states MIT in its LICENSE
file. The Qwen and Mistral repositories are tagged Apache 2.0. 

**Precision source.** The four models served through DeepInfra each carry a
precision tag on their model page. The `-turbo` suffix on Gemma is DeepInfra's
own serving variant, not a Google release.

## Serving precision

A model served at reduced precision can give slightly different answers than the
same weights at full precision. Anyone reproducing this work needs to know which
precision was used, or they will see different results with no explanation.

The verifier runs at fp4, the lowest of the four served through DeepInfra. It
was compared against
`google/gemma-4-31B-it` (non-turbo) on three guidelines and gave identical
results, so the turbo variant is used for its lower price. The rejections that
remain come from the model losing track of many near-identical decimals in
statistical tables, not from serving precision.

The generation model runs on DeepSeek's own API rather than DeepInfra, and
DeepSeek does not state a serving precision. Its released weights are already
fp8 with fp4 experts, so there is no higher-precision version to compare
against. `DeepSeek-V4-Flash` is also offered on DeepInfra, but that page
describes a different deployment and does not apply here.
