"""
config.py — all pipeline settings in one place.

Every script imports this module. RunConfig (bottom of file) is copied into
each generated record, so any triple can be traced back to the settings that
produced it.

All models are open-weight and permissively licensed. Commit IDs, licences and
how each was verified are in VERIFICATION.md. The reasoning behind threshold
choices is in DECISIONS.md.
"""

import os
from dataclasses import dataclass, field, asdict

# --- Paths ---------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")

RAW_DIR        = os.path.join(DATA_DIR, "guidelines_raw")   # source PDFs
ENRICHED_DIR   = os.path.join(DATA_DIR, "enriched")         # PDF -> clean text
LOG_DIR        = os.path.join(DATA_DIR, "logs")
CACHE_DIR      = os.path.join(DATA_DIR, "cache")            # raw API responses
ROLE_PAIRS_DIR = os.path.join(DATA_DIR, "role_pairs")       # Phase 2 training data

CLEAN_DIR      = os.path.join(DATA_DIR, "clean_guidelines")
DUP_DIR        = os.path.join(DATA_DIR, "duplicates")
POOL_DIR       = os.path.join(DATA_DIR, "question_pools")

POOL_PATH        = os.path.join(DATA_DIR, "question_pool.jsonl")
MASTER_PATH      = os.path.join(DATA_DIR, "dataset_master.jsonl")
REVIEW_PATH      = os.path.join(DATA_DIR, "review_queue.jsonl")
SQUAD_PATH       = os.path.join(DATA_DIR, "clinical_role_qa_squad.json")
SOURCES_CSV      = os.path.join(ROOT_DIR, "sources.csv")
LEDGER_PATH      = os.path.join(DATA_DIR, "guideline_ledger.csv")
ENRICH_LEDGER_PATH = os.path.join(DATA_DIR, "enrichment_ledger.csv")
QGEN_LEDGER_PATH   = os.path.join(DATA_DIR, "question_generation_ledger.csv")


def role_pairs_path(role):
    """One file per role, holding question -> single-role answer pairs."""
    return os.path.join(ROLE_PAIRS_DIR, f"{role}_pairs.jsonl")


# --- Models --------------------------------------------------------------
# Generation. Flash was chosen over Pro after comparing both on one guideline:
# equal coverage and category adherence at roughly 1/14 the price.
GEN_MODEL       = "deepseek-v4-flash"
GEN_BASE_URL    = "https://api.deepseek.com"
GEN_API_KEY_ENV = "DEEPSEEK_API_KEY"

# Judge for all filter stages. Different model family from the generator, so
# no model ever grades its own output.
JUDGE_MODEL       = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
JUDGE_BASE_URL    = "https://api.deepinfra.com/v1/openai"
JUDGE_API_KEY_ENV = "DEEPINFRA_API_KEY"

# Enrichment. Qwen extracts figures and tables, Gemma independently verifies
# each extraction against the same page image. Different vendors on purpose —
# two models from one family would share the same blind spots.
# 2_multimodal_parser.py refuses to start if VISION_MODEL == VERIFY_MODEL.
ENRICH_BASE_URL    = "https://api.deepinfra.com/v1/openai"
ENRICH_API_KEY_ENV = "DEEPINFRA_API_KEY"

# The 235B replaced the 30B after measurement: the 30B produced a 49% verifier
# rejection rate against 19% for the 235B on the same 11 guidelines.
VISION_MODEL   = "Qwen/Qwen3-VL-235B-A22B-Instruct"

# Tested against google/gemma-4-31B-it (the non-turbo variant): identical
# results on the same three guidelines, so the turbo variant is kept for its
# lower price. The remaining rejections come from the model losing track of
# many near-identical decimals in statistical tables, not from serving
# precision - a stronger verifier would be needed to fix them, and the loss is
# small enough to accept.
VERIFY_MODEL   = "google/gemma-4-31B-it-turbo"

# Classification runs on every page and only decides noise/text/visual, which
# is a much easier task than reading a dense table — so it stays on the
# cheaper model.
CLASSIFY_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"

# Sentence embeddings for the answer-similarity check. Runs locally.
EMBED_MODEL_EN = "all-MiniLM-L6-v2"
EMBED_MODEL_DE = "paraphrase-multilingual-MiniLM-L12-v2"

# --- API call settings ---------------------------------------------------
TEMPERATURE = 0.0
SEED = 12345

MAX_TOKENS_ANSWER = 8000

# Raised from 1500. Most judges reply with a single word (median 2 tokens),
# but the faithfulness judge returns JSON listing every claim in an answer,
# which for a long answer ran past 1500 and was cut off mid-object. 39 of
# 4,183 judge calls were truncated that way, producing unparseable JSON that
# the pipeline had to treat as a judge error. Costs nothing: tokens are billed
# as used, not as allowed.
MAX_TOKENS_JUDGE  = 4000

# DeepSeek V4 reasons before writing, and those tokens count towards the
# limit. Reasoning grows faster than output: 25 questions cost ~13,800
# reasoning tokens, 60 ~22,600, and 80 ~33,300 - so the marginal cost per
# question roughly doubles as the count rises. At 80 questions a run used
# 37,660 of 48,000, and a longer document exceeded it entirely.
#
# Raise this before raising the per-document question counts. If a document
# still truncates here, its question count is too high for its length and
# QUESTION_COUNT_MAX should come down instead.
MAX_TOKENS_QUESTIONS = 72000

MAX_TOKENS_CLASSIFY = 300     # returns one line of JSON; observed max 137

# Set generously on purpose. Across 57 extractions from three guidelines the
# median was ~680 tokens and the maximum ~1,920, but those were renal,
# antibiotic and neonatal documents. Denser sources - trauma protocols,
# ventilator settings, drug dosing charts - can produce much larger tables,
# and roughly 40 more guidelines are still to be processed.
#
# A high limit costs nothing: tokens are billed as used, not as allowed. A low
# limit costs a silently half-read table, which the verifier then rejects as
# incomplete - a data loss that looks like a quality failure.
MAX_TOKENS_VISION   = 6000

# Cap the number of pages processed per PDF. 0 means process the whole file.
# Only set this to a small number for a quick test run - a capped run is
# recorded in the ledger as mode="multimodal_partial" so it never blocks a
# later full run of the same document.
MAX_PAGES = 0

# 1000, not higher. Raising this made verification WORSE, not better:
# korean_crrt_2025 kept 5 of 6 visual pages at 1000, 4 at 2000, and 2 at 4000.
# The verifier reasons through dense tables out loud, and more room lets it
# talk itself into rejections it cannot justify - several verdicts quote an
# identical value as both the error and the correction. A tighter budget
# produces shorter, more decisive verdicts.
#
# The cost is occasional truncation, which is logged as
# enrich_verify_truncated and marked as infrastructure rather than a quality
# failure. That is the better trade: a truncated verdict loses one page, while
# a rambling verdict loses pages that were correctly extracted.
MAX_TOKENS_VERIFY   = 1000
VISION_DPI = 150

MAX_RETRIES = 3

# --- Questions per document ----------------------------------------------
# Buckets on enriched word count, not page count — page count is meaningless
# once noise pages have been dropped.
#
# 80 was chosen for a ~26,000-word guideline after testing 25, 60 and 80 and
# reading every question. Coverage kept improving at 80, but manual review
# found the weak-question rate rising from ~5% to ~15-20%: administrative
# questions with no bedside nursing response, and questions that had lost
# their patient scenario. 80 still yields more usable questions than 60.
QUESTIONS_PER_DOC = 60          # used only when bucketing is off
USE_LENGTH_PROPORTIONAL = True
QUESTION_COUNT_BUCKETS = [
    # (max_words_inclusive, n_questions)
    (4000,   35),
    (8000,   50),
    (16000,  65),
    (30000,  80),
]
QUESTION_COUNT_MAX = 95


def questions_for_length(word_count):
    """How many questions to request for a document of this length."""
    if not USE_LENGTH_PROPORTIONAL:
        return QUESTIONS_PER_DOC
    for max_words, n in QUESTION_COUNT_BUCKETS:
        if word_count <= max_words:
            return n
    return QUESTION_COUNT_MAX


# --- Question taxonomy ---------------------------------------------------
# Nine categories, based on Ely et al. (2000) and Patrick et al. (2012), with
# monitoring and escalation added from the ANA nursing scope.
#
# Factual and etiology questions are excluded deliberately: all three roles
# answer them the same way, so the triple fails role differentiation later and
# the generation cost is wasted.
QUESTION_TYPES_CORE      = ["treatment", "pharmacologic", "diagnostic",
                            "monitoring", "escalation"]
QUESTION_TYPES_SECONDARY = ["procedural", "preventive", "safety"]
QUESTION_TYPES_SPARING   = ["reasoning"]
QUESTION_TYPES = (QUESTION_TYPES_CORE + QUESTION_TYPES_SECONDARY
                  + QUESTION_TYPES_SPARING)
QUESTION_TYPES_EXCLUDED = ["factual", "etiology"]

# Relative share of each category when a document's question count is split up.
# Without explicit quotas the model produces whichever category is easiest to
# write, which in practice means many near-identical treatment questions.
QUESTION_TYPE_WEIGHTS = {
    "treatment":     16,
    "diagnostic":    14,
    "monitoring":    14,
    "escalation":    14,
    "pharmacologic": 14,
    "procedural":     8,
    "preventive":     8,
    "safety":         8,
    "reasoning":      4,
}


def question_quotas(total):
    """Split a question count across the categories.

    Returns a list of (category, n) pairs summing exactly to `total`.
    Largest-remainder rounding, so the parts never drift short of the whole.

    These are targets, not rules — the prompt tells the model to return fewer
    where the document cannot support a category rather than inventing filler.
    """
    weights = QUESTION_TYPE_WEIGHTS
    weight_sum = sum(weights.values())
    exact = {k: total * w / weight_sum for k, w in weights.items()}
    floors = {k: int(v) for k, v in exact.items()}
    shortfall = total - sum(floors.values())
    order = sorted(weights, key=lambda k: exact[k] - floors[k], reverse=True)
    for k in order[:shortfall]:
        floors[k] += 1
    return [(k, floors[k]) for k in weights]


# --- Filter thresholds ---------------------------------------------------
USE_PREFILTER = True            # Stage 0: screen questions before answering

# False: a question that was prefiltered, partial or dropped in an earlier run
# is not tried again. True: retry them - only useful after a prompt change,
# when earlier failures might now pass.
RETRY_FAILED_QUESTIONS = False

# Stage 1. Above HIGH accept, below LOW reject, in between a second judge decides.
FAITHFULNESS_HIGH = 0.85
FAITHFULNESS_LOW  = 0.50

# Stage 4. Raised from 0.82 after inspecting triples across the whole observed
# range: answers stayed clearly role-differentiated up to 0.93, the highest
# value seen. Similarity between answers to the same question is dominated by
# shared clinical vocabulary, so it is a weak proxy for role differentiation —
# that is measured directly by Stages 2 and 3. This threshold now guards only
# against the model producing the same answer three times.
SIMILARITY_MAX = 0.90
SIMILARITY_REVIEW_BAND = 0.05   # 0.90-0.95: accepted, sent for expert review

# Stage 5. Over-length answers are accepted and the word count recorded as
# metadata; only poor fluency is a failure.
WORD_LIMITS = {"physician": 450, "nurse": 300, "student": 450}

# Stage 2. Judge each checklist item in its own call rather than all three at
# once. A single call covering three criteria produced false failures on long
# answers — one physician answer was failed for a missing diagnosis when it
# opened with an explicit diagnostic assessment.
USE_PER_ITEM_COMPREHENSIVENESS = True

# --- Answer generation ---------------------------------------------------
ROLES = ("physician", "nurse", "student")

# True  : role prompt in the system message, document in the user message.
# False : document in the system message, so it is a shared prefix across all
#         three roles and provider caching applies.
#
# False is much cheaper but measurably weakens role separation: physician and
# student answers converged to 0.89-0.92 similarity, against 0.65-0.79 with
# True. Answers that fail differentiation cost more than the caching saves.
ROLE_PROMPT_IN_SYSTEM = True

# Used only when ROLE_PROMPT_IN_SYSTEM is False.
DOC_SYSTEM_PREAMBLE = (
    "You are given the full text of one ICU clinical guideline. Everything you "
    "state must be grounded in this document. Your task instructions follow in "
    "the next message.\n\nSOURCE DOCUMENT:\n"
)

# Required content per role, checked by Stage 2. Derived from the role
# profiles: CanMEDS 2015 for the physician, ANA Scope of Practice for the
# nurse, GMC Outcomes for Graduates for the student.
#
# The physician and student first items were both reworded after they caused
# most of the Stage 2 failures — each demanded something the source documents
# often do not contain (a diagnosis where the clinical picture is already
# established; pathophysiology where the guideline gives only recommendations).
CHECKLISTS = {
    "physician": [
        "Addresses the clinical situation at the level of a decision-maker: "
        "where the question presents a diagnostic question, states or refines "
        "the diagnosis; where the clinical picture is already established or "
        "the question concerns management, states the clinical assessment "
        "briefly and proceeds to the decision",
        "Gives a clinical-reasoning rationale grounded in the source",
        "Specifies the definitive treatment, management strategy, or "
        "escalation strategy",
    ],
    "nurse": [
        "Administration/monitoring steps for the ordered intervention "
        "(medication OR feeding/other), framed as 'as ordered'",
        "At least one monitoring parameter; include a numeric threshold only "
        "if the source provides one, otherwise name what to monitor",
        "A specific escalation trigger (what to report to the physician and when)",
    ],
    "student": [
        "Explains the underlying mechanism or pathophysiology where the source "
        "describes or clearly implies it; where the source is purely "
        "recommendation-based, explains the clinical principle or rationale "
        "behind the recommendation instead",
        "Explains the 'why' behind the clinical decision",
        "Step-by-step reasoning rather than a bare instruction",
    ],
}

# --- Prompt files --------------------------------------------------------
QUESTION_PROMPT_FILE = "prompts/generate_questions.txt"
CLASSIFY_PROMPT_FILE = "prompts/classify_page.txt"
VISION_PROMPT_FILE   = "prompts/vision_extract.txt"
VERIFY_PROMPT_FILE   = "prompts/verify_extraction.txt"

PROMPT_FILES = {
    "physician": "prompts/answer_physician.txt",
    "nurse":     "prompts/answer_nurse.txt",
    "student":   "prompts/answer_student.txt",
    "judge_faithfulness":           "prompts/judge_faithfulness.txt",
    "judge_faithfulness_claims":    "prompts/judge_faithfulness_claims.txt",
    "judge_comprehensiveness":      "prompts/judge_comprehensiveness.txt",
    "judge_comprehensiveness_item": "prompts/judge_comprehensiveness_item.txt",
    "judge_boundary":               "prompts/judge_boundary.txt",
    "judge_fluency":                "prompts/judge_fluency.txt",
    "judge_prefilter":              "prompts/prefilter_question.txt",
}


@dataclass
class RunConfig:
    """Snapshot of the settings that shaped a record, stored with every triple."""
    gen_model: str = GEN_MODEL
    judge_model: str = JUDGE_MODEL
    vision_model: str = VISION_MODEL
    verify_model: str = VERIFY_MODEL
    classify_model: str = CLASSIFY_MODEL
    temperature: float = TEMPERATURE
    seed: int = SEED
    max_tokens_answer: int = MAX_TOKENS_ANSWER
    # These three are recorded because each has been shown to change results,
    # not just cost. A judge limit that was too low truncated the faithfulness
    # JSON and inflated the measured hallucination rate; a verify limit that
    # was too low discarded correctly extracted figures.
    max_tokens_judge: int = MAX_TOKENS_JUDGE
    max_tokens_verify: int = MAX_TOKENS_VERIFY
    max_tokens_vision: int = MAX_TOKENS_VISION
    faithfulness_high: float = FAITHFULNESS_HIGH
    faithfulness_low: float = FAITHFULNESS_LOW
    similarity_max: float = SIMILARITY_MAX
    similarity_review_band: float = SIMILARITY_REVIEW_BAND
    role_prompt_in_system: bool = ROLE_PROMPT_IN_SYSTEM
    max_retries: int = MAX_RETRIES
    use_prefilter: bool = USE_PREFILTER
    use_per_item_comprehensiveness: bool = USE_PER_ITEM_COMPREHENSIVENESS
    word_limits: dict = field(default_factory=lambda: dict(WORD_LIMITS))

    def as_dict(self):
        return asdict(self)
