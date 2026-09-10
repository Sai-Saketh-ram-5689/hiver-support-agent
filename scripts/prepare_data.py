"""
scripts/prepare_data.py

Loads the raw Twitter customer-support export, picks a brand, builds
(customer_message, context, historical_response) pairs, and writes a
conversation-level train/dev/test split to data/processed/, plus DRAFT
(heuristic, needs-human-review) intent/escalation labels on the train
split via src/bootstrap_labeler.py so scripts/train.py has something to
train on without a separate manual step.

Usage:
    python scripts/prepare_data.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.bootstrap_labeler import draft_intent, draft_should_escalate
from src.preprocessing import (
    load_raw_data,
    basic_clean,
    select_brand,
    build_pairs,
    conversation_level_split,
)


def _label(df):
    df = df.copy()
    df["intent"] = df["customer_message"].map(draft_intent)
    escalation = df["customer_message"].map(lambda t: draft_should_escalate(t, draft_intent(t)))
    df["should_escalate"] = escalation.map(lambda x: x[0])
    df["escalation_reason"] = escalation.map(lambda x: x[1])
    df["label_source"] = "heuristic_bootstrap_needs_human_review"
    return df


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df, source = load_raw_data()
    print(f"[prepare_data] data source: {source}")

    df = basic_clean(df)
    print(f"[prepare_data] {len(df)} usable rows after cleaning")

    brand_report = select_brand(df)
    print(f"[prepare_data] selected brand: {brand_report['brand']} ({brand_report['reason']})")

    pairs = build_pairs(df, brand_report["brand"])
    print(f"[prepare_data] built {len(pairs)} (customer_message, historical_response) pairs")

    if len(pairs) < config.MIN_PAIRS_FOR_BRAND:
        print(
            f"[prepare_data] WARNING: only {len(pairs)} pairs for "
            f"'{brand_report['brand']}' -- below the {config.MIN_PAIRS_FOR_BRAND} sanity floor. "
            "Metrics downstream will be illustrative only, not statistically meaningful. "
            "This is expected when running on the bundled smoke-test sample; "
            "drop the real twcs.csv into data/raw/ and rerun for meaningful volume."
        )

    pairs.to_csv(config.PAIRS_PATH, index=False)

    train, dev, test = conversation_level_split(
        pairs, seed=config.RANDOM_SEED, dev_frac=config.DEV_FRACTION, test_frac=config.TEST_FRACTION
    )
    train.to_csv(config.TRAIN_PATH, index=False)
    dev.to_csv(config.DEV_PATH, index=False)
    test.to_csv(config.TEST_PATH, index=False)
    print(f"[prepare_data] split -> train={len(train)} dev={len(dev)} test={len(test)}")

    train_labeled = _label(train)
    dev_labeled = _label(dev)
    train_labeled.to_csv(config.PROCESSED_DIR / "train_labeled.csv", index=False)
    dev_labeled.to_csv(config.PROCESSED_DIR / "dev_labeled.csv", index=False)
    print(f"[prepare_data] wrote DRAFT (heuristic, needs review) labels for train+dev")
    print(f"[prepare_data] NOTE: golden set is built separately -- run scripts/build_golden_set.py")

    brand_report["data_source"] = source
    brand_report["total_pairs"] = len(pairs)
    brand_report["split_sizes"] = {"train": len(train), "dev": len(dev), "test": len(test)}
    brand_report["random_seed"] = config.RANDOM_SEED
    with open(config.BRAND_SELECTION_PATH, "w") as f:
        json.dump(brand_report, f, indent=2, default=str)
    print(f"[prepare_data] wrote brand selection report to {config.BRAND_SELECTION_PATH}")


if __name__ == "__main__":
    main()
