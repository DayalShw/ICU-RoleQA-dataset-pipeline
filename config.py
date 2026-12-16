"""All settings for the pipeline, in one place. Every script imports this.

RunConfig at the bottom is copied into each generated triple. The models and
the reasons behind these settings are in VERIFICATION.md.
"""
import os
from dataclasses import dataclass, field, asdict

# ----------------All the Paths ---------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")

RAW_DIR        = os.path.join(DATA_DIR, "guidelines_raw")   # source PDFs
ENRICHED_DIR   = os.path.join(DATA_DIR, "enriched")         # PDF -> clean text
LOG_DIR        = os.path.join(DATA_DIR, "logs")             # enrichment_log, drops are here
CACHE_DIR      = os.path.join(DATA_DIR, "cache")            # raw API responses
ROLE_PAIRS_DIR = os.path.join(DATA_DIR, "role_pairs")       # per-role answer files

POOL_PATH        = os.path.join(DATA_DIR, "question_pool.jsonl")                    # generatd questions
MASTER_PATH      = os.path.join(DATA_DIR, "dataset_master.jsonl")                   # accepted triples
REVIEW_PATH      = os.path.join(DATA_DIR, "review_queue.jsonl")                     # ids flagged for expert review
SQUAD_PATH       = os.path.join(DATA_DIR, "clinical_role_qa_squad.json")            # base name, _open / _nc added
SOURCES_CSV      = os.path.join(ROOT_DIR, "sources.csv")                            # licences and URL per guideline
ENRICH_LEDGER_PATH = os.path.join(DATA_DIR, "enrichment_ledger.csv")                # PDFs that are already parsed, skip on rerun aalready parsed pdfs
QGEN_LEDGER_PATH   = os.path.join(DATA_DIR, "question_generation_ledger.csv")       # documents already given questions

def role_pairs_path(role):
    """One file per role, holding question -> single-role answer pairs."""
    return os.path.join(ROLE_PAIRS_DIR, f"{role}_pairs.jsonl")

# --- Models ---------------------------------
# Writes the questions and the answers.
GEN_MODEL       = "deepseek-v4-flash"
GEN_BASE_URL    = "https://api.deepseek.com"
GEN_API_KEY_ENV = "DEEPSEEK_API_KEY"
# Judge for all filter stages.
JUDGE_MODEL       = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
JUDGE_BASE_URL    = "https://api.deepinfra.com/v1/openai"
JUDGE_API_KEY_ENV = "DEEPINFRA_API_KEY"
# Enrichment. Qwen reads figures and tables, Gemma checks each reading against the same page image.
ENRICH_BASE_URL    = "https://api.deepinfra.com/v1/openai"
ENRICH_API_KEY_ENV = "DEEPINFRA_API_KEY"
VISION_MODEL   = "Qwen/Qwen3-VL-235B-A22B-Instruct"
VERIFY_MODEL   = "google/gemma-4-31B-it-turbo"
# Decides noise / text / visual for each page.
CLASSIFY_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
# Sentence embeddings for the answer-similarity check. Runs locally.
EMBED_MODEL_EN = "all-MiniLM-L6-v2"

# --- API call settings --------------------------------
TEMPERATURE = 0.0
SEED = 12345
VISION_DPI = 150
MAX_RETRIES = 3    # attempts per role answer, each with a revision note
# Pages per PDF; 0 is the whole file. A capped run is recorded as
# mode="multimodal_partial" so it never blocks a later full run.
MAX_PAGES = 0
MAX_TOKENS_ANSWER    = 8000
MAX_TOKENS_JUDGE     = 4000    # the faithfulness judge lists every claim
MAX_TOKENS_QUESTIONS = 72000   # includes DeepSeek's reasoning tokens
MAX_TOKENS_CLASSIFY  = 300     # one line of JSON
MAX_TOKENS_VISION    = 6000    # dense tables produce long readings
MAX_TOKENS_VERIFY    = 1000    # low on purpose: more room, worse verdicts

# --- Questions per document -------------------------------------
QUESTIONS_PER_DOC = 60         # used only when bucketing is off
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
QUESTION_TYPES_CORE      = ["treatment", "pharmacologic", "diagnostic",
                            "monitoring", "escalation"]
QUESTION_TYPES_SECONDARY = ["procedural", "preventive", "safety"]
QUESTION_TYPES_SPARING   = ["reasoning"]
QUESTION_TYPES = (QUESTION_TYPES_CORE + QUESTION_TYPES_SECONDARY
                  + QUESTION_TYPES_SPARING)
QUESTION_TYPES_EXCLUDED = ["factual", "etiology"]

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
    """(category, n) pairs adding up to exactly `total`, split by weight."""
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
RETRY_FAILED_QUESTIONS = False  # retry earlier failures, after a prompt change
# Stage 1. At or above HIGH accept, at or below LOW reject, between the two a second judge decides.
FAITHFULNESS_HIGH = 0.85
FAITHFULNESS_LOW  = 0.50
# Stage 2. Judge each checklist item in its own call, not all three at once.
USE_PER_ITEM_COMPREHENSIVENESS = True
# Stage 4. Catches the model writing the same answer three times. Stages 2 and 3 measure role differentiation itself.
SIMILARITY_MAX = 0.90
SIMILARITY_REVIEW_BAND = 0.05   # 0.90-0.95 accepted, sent for expert review
# Stage 5. Over-length answers are accepted with the count recorded; only poor fluency fails.
WORD_LIMITS = {"physician": 450, "nurse": 300, "student": 450}

# --- Answer generation ---------------------------------------------------
ROLES = ("physician", "nurse", "student")
# True: role prompt in the system message, document in the user message.
# False: document in the system message, shared across the three roles.
ROLE_PROMPT_IN_SYSTEM = True
# Used only when ROLE_PROMPT_IN_SYSTEM is False.
DOC_SYSTEM_PREAMBLE = (
    "You are given the full text of one ICU clinical guideline. Everything you "
    "state must be grounded in this document. Your task instructions follow in "
    "the next message.\n\nSOURCE DOCUMENT:\n"
)
# Required content per role, checked by Stage 2. From CanMEDS 2015 (physician),
# ANA Scope of Practice (nurse), GMC Outcomes for Graduates (student).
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
# ----------- Prompt files ------------------------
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
    """settings that shaped a record. It was stored with every triple."""
    gen_model: str = GEN_MODEL
    judge_model: str = JUDGE_MODEL
    vision_model: str = VISION_MODEL
    verify_model: str = VERIFY_MODEL
    classify_model: str = CLASSIFY_MODEL
    temperature: float = TEMPERATURE
    seed: int = SEED
    max_tokens_answer: int = MAX_TOKENS_ANSWER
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
