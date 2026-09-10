import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.preprocessing import clean_text, basic_clean, select_brand, build_pairs


def test_clean_text_strips_urls_and_whitespace():
    assert clean_text("check   this  out https://t.co/abc123") == "check this out"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_basic_clean_drops_missing_and_duplicates():
    df = pd.DataFrame({
        "tweet_id": [1, 1, 2, 3],
        "author_id": ["a", "a", "b", None],
        "inbound": [True, True, False, True],
        "text": ["hello", "hello", "hi there", "orphan"],
    })
    cleaned = basic_clean(df)
    # duplicate tweet_id=1 collapsed, row with missing author_id dropped
    assert len(cleaned) == 2
    assert set(cleaned["tweet_id"]) == {1, 2}


def test_select_brand_picks_most_frequent_agent():
    df = pd.DataFrame({
        "author_id": ["BrandA", "BrandA", "BrandB", "cust1"],
        "inbound": [False, False, False, True],
    })
    report = select_brand(df)
    assert report["brand"] == "BrandA"
    assert report["agent_tweet_count"] == 2


def test_build_pairs_links_customer_to_agent_reply():
    df = pd.DataFrame({
        "tweet_id": [1, 2],
        "author_id": ["cust1", "BrandA"],
        "inbound": [True, False],
        "text": ["I need help", "We can help, DM us"],
        "response_tweet_id": [2, None],
        "in_response_to_tweet_id": [None, 1],
        "created_at": ["t1", "t2"],
    })
    pairs = build_pairs(df, "BrandA")
    assert len(pairs) == 1
    assert pairs.iloc[0]["customer_message"] == "I need help"
    assert pairs.iloc[0]["historical_response"] == "We can help, DM us"
