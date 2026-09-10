"""
Central configuration for the Hiver support agent prototype.

Everything that could plausibly need tuning lives here so it is documented
in one place instead of scattered as magic numbers through the codebase.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "twcs.csv"          # real Kaggle file (not committed)
SAMPLE_DATA_PATH = ROOT_DIR / "data" / "sample" / "twcs_sample.csv"  # small real fallback, committed

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PAIRS_PATH = PROCESSED_DIR / "pairs.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
DEV_PATH = PROCESSED_DIR / "dev.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"
BRAND_SELECTION_PATH = PROCESSED_DIR / "brand_selection.json"

GOLDEN_SET_PATH = ROOT_DIR / "data" / "golden" / "golden_set.csv"
INTENT_DEFINITIONS_PATH = ROOT_DIR / "data" / "intent_definitions.json"

MODELS_DIR = ROOT_DIR / "models"
CLASSIFIER_PATH = MODELS_DIR / "intent_classifier.joblib"
RETRIEVAL_INDEX_PATH = MODELS_DIR / "retrieval_index.joblib"

RESPONSE_PROMPT_PATH = ROOT_DIR / "prompts" / "response.txt"
JUDGE_PROMPT_PATH = ROOT_DIR / "prompts" / "judge.txt"

RESULTS_DIR = ROOT_DIR / "results"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Brand selection
# ---------------------------------------------------------------------------
# If set, forces a brand instead of auto-selecting the most frequent one.
# Left as None so prepare_data.py always documents *why* it picked a brand
# rather than silently trusting a hardcoded value.
FORCED_BRAND = None
MIN_PAIRS_FOR_BRAND = 5  # sanity floor; real run should be much higher

# The real Kaggle export is ~3M rows. The assignment explicitly says a
# subsample is expected and encouraged ("we will not run your code on the
# full dataset"). RAW_SAMPLE_SIZE bounds how many raw rows are loaded
# before brand selection/pairing, keeping prepare_data.py fast and
# reproducible regardless of machine. Set to None to process everything.
RAW_SAMPLE_SIZE = 200_000

# ---------------------------------------------------------------------------
# Train / dev / test split (conversation-level, not row-level, see DECISIONS.md)
# ---------------------------------------------------------------------------
DEV_FRACTION = 0.15
TEST_FRACTION = 0.25  # remainder goes to train

# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
LOGREG_MAX_ITER = 1000

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
RETRIEVAL_TOP_K = 3

# ---------------------------------------------------------------------------
# Escalation thresholds
# ---------------------------------------------------------------------------
# Selected via scripts/tune_thresholds.py grid search on the DEV split
# (95 examples, never golden/test). The dev grid's best-F1 point was
# (confidence=0.3, similarity=0.15, precision=1.00, recall=0.25) but that
# recall is too low for a safety-net check: missing a genuine escalation
# means auto-sending a reply that shouldn't have gone out. We instead took
# the best-precision point among those with recall >= 0.75
# (confidence=0.3, similarity=0.25), accepting lower precision (more
# unnecessary escalations) as the safer failure direction for a support
# agent. See DECISIONS.md and REPORT.md for the full trade-off.
INTENT_CONFIDENCE_THRESHOLD = 0.3
SIMILARITY_THRESHOLD = 0.25

SENSITIVE_KEYWORDS = [
    "unauthorized", "unauthorised", "fraud", "charged twice", "double charged",
    "cancel my account", "delete my account", "legal action", "lawsuit",
    "data breach", "hacked", "gdpr", "identity theft", "chargeback",
]

# ---------------------------------------------------------------------------
# LLM usage (response generation + judge). Both degrade gracefully with no key.
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
LLM_AVAILABLE = bool(ANTHROPIC_API_KEY or OPENAI_API_KEY)
