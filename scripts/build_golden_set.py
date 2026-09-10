"""
scripts/build_golden_set.py

Builds data/golden/golden_set.csv from the dev+test pool (never train, to
avoid tuning leakage), stratified across intents so minority intents
aren't drowned out by common ones, with DRAFT labels from
src/bootstrap_labeler.py (a simple, fully-readable keyword cascade -- not
another opaque model) so a human reviewer has a fast starting point
instead of a blank sheet.

IMPORTANT: every row's `label_source` is
"heuristic_bootstrap_needs_human_review". Per the assignment's own rule
("do NOT claim an LLM-labelled dataset is hand-labelled"), the same
applies here: a rule-based bootstrap label is not a hand label either.
Before submission, actually read each row and correct the `intent` /
`should_escalate` / `escalation_reason` columns -- pay particular
attention to `order_status_inquiry`, which is the catch-all bucket for
anything that didn't match a more specific keyword pattern and is
therefore the most likely to contain mislabeled examples.

Usage:
    python scripts/build_golden_set.py --n 220
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config
from src.bootstrap_labeler import draft_intent, draft_should_escalate


def _label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["intent"] = df["customer_message"].map(draft_intent)
    escalation = df["customer_message"].map(lambda t: draft_should_escalate(t, draft_intent(t)))
    df["should_escalate"] = escalation.map(lambda x: x[0])
    df["escalation_reason"] = escalation.map(lambda x: x[1])
    df["label_source"] = "heuristic_bootstrap_needs_human_review"
    return df


def stratified_sample(pool: pd.DataFrame, target: int, seed: int, small_class_ceiling: int = 30) -> pd.DataFrame:
    """Keep every example of any intent with <= small_class_ceiling
    examples in the pool (so rare intents aren't lost), then fill the rest
    of the budget proportionally from the larger intents.
    """
    counts = pool["intent"].value_counts()
    small_labels = counts[counts <= small_class_ceiling].index.tolist()
    big_labels = [l for l in counts.index if l not in small_labels]

    parts = [pool[pool["intent"].isin(small_labels)]]
    remaining = max(0, target - sum(len(p) for p in parts))
    big_pool = pool[pool["intent"].isin(big_labels)]
    frac = min(1.0, remaining / len(big_pool)) if len(big_pool) else 0.0

    for label in big_labels:
        group = pool[pool["intent"] == label]
        n = max(1, int(round(len(group) * frac))) if frac > 0 else 0
        if n:
            parts.append(group.sample(n=min(n, len(group)), random_state=seed))

    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=220, help="target golden set size (150-250 range)")
    args = parser.parse_args()

    if not (config.DEV_PATH.exists() and config.TEST_PATH.exists()):
        print("[build_golden_set] run scripts/prepare_data.py first.")
        return

    dev = _label(pd.read_csv(config.DEV_PATH))
    test = _label(pd.read_csv(config.TEST_PATH))
    pool = pd.concat([dev, test], ignore_index=True)

    if pool.empty:
        print("[build_golden_set] dev+test pool is empty.")
        return

    n = min(args.n, len(pool))
    if n < args.n:
        print(f"[build_golden_set] WARNING: pool only has {len(pool)} rows, sampling all {n}.")

    golden = stratified_sample(pool, n, seed=config.RANDOM_SEED)
    golden.insert(0, "id", [f"g{str(i+1).zfill(3)}" for i in range(len(golden))])
    golden = golden.rename(columns={"historical_response": "expected_response"})
    golden["excluded"] = False  # set True via scripts/review_golden_set.py for off-topic/junk rows
    golden = golden[
        ["id", "customer_message", "context", "intent", "expected_response",
         "should_escalate", "escalation_reason", "label_source", "excluded"]
    ]

    out_path = config.ROOT_DIR / "data" / "golden" / "golden_set.csv"
    golden.to_csv(out_path, index=False)
    print(f"[build_golden_set] wrote {len(golden)} DRAFT-labeled examples to {out_path}")
    print(f"[build_golden_set] intent distribution:\n{golden['intent'].value_counts()}")
    print("[build_golden_set] NEXT STEP: hand-review every row (especially order_status_inquiry) "
          "before treating this as a real golden set.")


if __name__ == "__main__":
    main()
