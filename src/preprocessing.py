"""
Turns the raw Twitter customer-support export (the `twcs.csv` schema:
tweet_id, author_id, inbound, created_at, text, response_tweet_id,
in_response_to_tweet_id) into (customer_message, context, historical_response)
pairs for one selected brand.

Design notes (see DECISIONS.md for the "why"):
  * `inbound == True`  -> tweet from a customer.
  * `inbound == False` -> tweet from a company/support account. The
    `author_id` of these rows IS the brand handle (e.g. "AmazonHelp").
  * A pair exists when a customer tweet's `response_tweet_id` points to a
    tweet authored by the target brand. That agent tweet is the
    "historical resolution" we retrieve against later.
  * Context is reconstructed by walking `in_response_to_tweet_id` backwards
    from the customer tweet. Many brands in this dataset (Apple included)
    resolve in a single public exchange before moving to DM, so context is
    frequently empty -- that is a real property of the data, not a bug.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import pandas as pd

from src import config

URL_RE = re.compile(r"https?://\S+")
WHITESPACE_RE = re.compile(r"\s+")
_ENGLISH_STOPWORDS = {
    "the", "i", "you", "my", "is", "to", "for", "and", "a", "it", "me",
    "this", "your", "have", "not", "on", "in", "of", "was", "please", "can",
}


def is_probably_english(text: str) -> bool:
    """Cheap heuristic, not a real language detector (no extra dependency
    per the "no huge dependency lists" instruction): a message is treated
    as English if it's mostly ASCII and contains at least one common
    English stopword. This dataset is heavily multilingual (Amazon runs
    support in many locales on the same handle); this filter is a
    documented simplification, not a claim of perfect language ID -- see
    DECISIONS.md.
    """
    if not text:
        return False
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    if ascii_chars / max(len(text), 1) < 0.85:
        return False
    tokens = set(re.findall(r"[a-zA-Z']+", text.lower()))
    return len(tokens & _ENGLISH_STOPWORDS) > 0


def clean_text(text: str) -> str:
    """Light cleaning: strip URLs and collapse whitespace.

    We deliberately do NOT strip @mentions or emoji -- they carry signal
    for intent/sentiment and TF-IDF handles them fine as tokens.
    """
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_raw_data() -> tuple[pd.DataFrame, str]:
    """Load the real Kaggle export if present, else fall back to the small
    bundled real sample. Returns (dataframe, source_label) so callers can
    log/record which one was actually used -- never silently pretend.

    If the real export is larger than config.RAW_SAMPLE_SIZE, take a fixed-
    seed random row sample before returning. This is the "manageable
    subsample" the assignment explicitly expects (section 4), applied
    before brand selection so it stays fast and reproducible regardless of
    the raw file's size. Random sampling at the row level can break some
    in_response_to_tweet_id chains across the sample boundary -- build_pairs
    already handles a missing parent/response gracefully (it just yields
    fewer/shorter-context pairs), so this is a documented trade-off, not a
    bug.
    """
    if config.RAW_DATA_PATH.exists():
        df = pd.read_csv(config.RAW_DATA_PATH)
        full_n = len(df)
        if config.RAW_SAMPLE_SIZE and full_n > config.RAW_SAMPLE_SIZE:
            df = df.sample(n=config.RAW_SAMPLE_SIZE, random_state=config.RANDOM_SEED)
            source = (
                f"real Kaggle dataset ({config.RAW_DATA_PATH.name}), subsampled "
                f"{config.RAW_SAMPLE_SIZE} of {full_n} rows (seed={config.RANDOM_SEED})"
            )
        else:
            source = f"real Kaggle dataset ({config.RAW_DATA_PATH.name}, {full_n} rows, no subsampling needed)"
    else:
        df = pd.read_csv(config.SAMPLE_DATA_PATH)
        source = (
            f"bundled smoke-test sample ({config.SAMPLE_DATA_PATH.name}, {len(df)} rows) "
            "-- NOT the full Kaggle dataset. Drop the real twcs.csv into data/raw/ "
            "and rerun to get real headline numbers."
        )
    return df, source


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values / duplicates / obviously unusable rows."""
    before = len(df)
    df = df.dropna(subset=["text", "author_id", "inbound"]).copy()
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["tweet_id"])
    # inbound arrives as True/False (bool) or "True"/"False" (str) depending
    # on which export produced the CSV -- normalize it.
    if df["inbound"].dtype != bool:
        df["inbound"] = df["inbound"].astype(str).str.strip().str.lower() == "true"
    after = len(df)
    if after < before:
        print(f"[preprocessing] dropped {before - after} rows (missing text/author/inbound, or duplicate tweet_id)")
    return df


def select_brand(df: pd.DataFrame) -> dict:
    """Pick the brand with the most support-side activity, unless
    config.FORCED_BRAND overrides it. Returns a small report dict that gets
    saved alongside the processed data so the choice is auditable.
    """
    agent_rows = df[~df["inbound"]]
    counts = agent_rows["author_id"].value_counts()

    if config.FORCED_BRAND:
        brand = config.FORCED_BRAND
        reason = "forced via config.FORCED_BRAND"
    else:
        if counts.empty:
            raise ValueError("No agent (inbound=False) rows found in the dataset.")
        brand = counts.index[0]
        reason = (
            f"'{brand}' has the most support-side tweets in this export "
            f"({int(counts.iloc[0])} of {int(counts.sum())} total agent tweets)."
        )

    return {
        "brand": brand,
        "reason": reason,
        "agent_tweet_count": int(counts.get(brand, 0)),
        "top_brands_by_agent_tweets": counts.head(10).to_dict(),
    }


def _build_thread_index(df: pd.DataFrame) -> dict:
    return df.set_index("tweet_id")["text"].to_dict()


def _walk_context(tweet_id, parent_map: dict, text_index: dict, max_depth: int = 3) -> str:
    """Walk in_response_to_tweet_id backwards to collect prior turns."""
    turns = []
    current = tweet_id
    for _ in range(max_depth):
        parent_id = parent_map.get(current)
        if parent_id is None or pd.isna(parent_id):
            break
        parent_id = int(parent_id)
        if parent_id not in text_index:
            break
        turns.append(text_index[parent_id])
        current = parent_id
    turns.reverse()
    return " || ".join(turns)


def build_pairs(df: pd.DataFrame, brand: str) -> pd.DataFrame:
    """Build (customer_message, context, historical_response) rows for `brand`."""
    agent = df[(~df["inbound"]) & (df["author_id"] == brand)]
    agent_by_id = agent.set_index("tweet_id")

    customers = df[df["inbound"]].copy()
    customers = customers.dropna(subset=["response_tweet_id"])
    customers = customers[customers["text"].map(is_probably_english)]

    parent_map = df.set_index("tweet_id")["in_response_to_tweet_id"].to_dict()
    text_index = _build_thread_index(df)

    records = []
    n_before_lang_filter = len(df[df["inbound"]].dropna(subset=["response_tweet_id"]))
    print(f"[preprocessing] {len(customers)}/{n_before_lang_filter} candidate customer "
          f"messages passed the English-heuristic filter")
    for _, row in customers.iterrows():
        # response_tweet_id can contain a comma-separated list of ids in the
        # full Kaggle export; take the first, which is the direct reply.
        raw_resp = str(row["response_tweet_id"]).split(",")[0].strip()
        if not raw_resp or raw_resp == "nan":
            continue
        try:
            resp_id = int(float(raw_resp))
        except ValueError:
            continue
        if resp_id not in agent_by_id.index:
            continue

        agent_row = agent_by_id.loc[resp_id]
        context = _walk_context(row["tweet_id"], parent_map, text_index)

        records.append(
            {
                "conversation_id": row["tweet_id"],  # customer tweet anchors the thread
                "customer_message": row["text"],
                "context": context,
                "historical_response": agent_row["text"],
                "customer_tweet_id": row["tweet_id"],
                "agent_tweet_id": resp_id,
                "created_at": row.get("created_at", ""),
            }
        )

    pairs = pd.DataFrame.from_records(records)
    if pairs.empty:
        return pairs
    pairs = pairs.drop_duplicates(subset=["customer_message", "historical_response"])
    return pairs.reset_index(drop=True)


def conversation_level_split(pairs: pd.DataFrame, seed: int, dev_frac: float, test_frac: float):
    """Split by conversation_id so no thread leaks across train/dev/test.

    With this dataset, each customer tweet IS its own conversation anchor
    (see DECISIONS.md), so this is equivalent to a row-level split here --
    but the function is written generically so it stays correct once run on
    the full dataset, where multi-turn threads are common.
    """
    conv_ids = pairs["conversation_id"].drop_duplicates().sample(frac=1.0, random_state=seed)
    n = len(conv_ids)
    n_test = max(1, int(round(n * test_frac))) if n >= 4 else 0
    n_dev = max(1, int(round(n * dev_frac))) if n >= 6 else 0

    test_ids = set(conv_ids.iloc[:n_test])
    dev_ids = set(conv_ids.iloc[n_test:n_test + n_dev])
    train_ids = set(conv_ids.iloc[n_test + n_dev:])

    train = pairs[pairs["conversation_id"].isin(train_ids)].reset_index(drop=True)
    dev = pairs[pairs["conversation_id"].isin(dev_ids)].reset_index(drop=True)
    test = pairs[pairs["conversation_id"].isin(test_ids)].reset_index(drop=True)
    return train, dev, test
