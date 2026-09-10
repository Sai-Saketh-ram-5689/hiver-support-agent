"""
scripts/review_golden_set.py

Interactive, resumable hand-review of data/golden/golden_set.csv.

This is the tool that actually makes the golden set "hand-labelled" --
src/bootstrap_labeler.py only drafted a starting point. Every row you
confirm or correct here gets label_source="human_reviewed"; anything you
haven't reached yet stays "heuristic_bootstrap_needs_human_review" so you
can always tell how much real review has happened.

IMPORTANT: pressing Enter accepts the current label AS-IS. Only do that
when you've actually read the message and agree with the draft -- marking
a row "human_reviewed" without reading it is worse than leaving it
heuristic, because it hides that it was never really checked.

Review order (matches REPORT.md Section 5's priority):
  1. order_status_inquiry rows -- the bootstrap labeler's catch-all bucket,
     most likely to be wrong.
  2. should_escalate=True rows -- verify each is genuinely sensitive /
     account-specific, not a keyword coincidence.
  3. everything else.

For each row:
  [Enter]        accept the current intent + escalation label as correct
  1-6            change the intent to that number (list shown each row)
  e              toggle should_escalate
  n              edit escalation_reason
  x              exclude this row (off-topic / not a real support message --
                 e.g. spam, an unrelated request, not directed at the brand)
  b              go back to the previous row (undo a misclick)
  s              skip for now (leave unreviewed, comes back next run)
  q              save progress and quit

You can combine intent/escalate/exclude in one line, e.g. "3 e".

Progress is saved after every row, so you can stop anytime with 'q' or
Ctrl+C and resume later -- already-reviewed rows aren't shown again.

Usage:
    python scripts/review_golden_set.py
"""

import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config

INTENTS = [
    "order_status_inquiry",
    "delivery_issue",
    "refund_or_billing",
    "account_access",
    "product_quality_damage",
    "service_complaint",
]


def _priority(row) -> int:
    if row["intent"] == "order_status_inquiry":
        return 0
    if bool(row["should_escalate"]):
        return 1
    return 2


def _print_row(df, idx, position, total):
    row = df.loc[idx]
    print("=" * 70)
    print(f"[{position}/{total}] id={row['id']}")
    print(f'MESSAGE: "{row["customer_message"]}"')
    if isinstance(row.get("context"), str) and row["context"]:
        print(f"CONTEXT: {row['context']}")
    excluded_note = "  [EXCLUDED]" if bool(row.get("excluded", False)) else ""
    print(f"DRAFT INTENT: {row['intent']}{excluded_note}")
    print(f"DRAFT ESCALATE: {row['should_escalate']}  (reason: {row.get('escalation_reason', '')})")
    for i, name in enumerate(INTENTS):
        print(f"  {i+1}. {name}")


def main():
    path = config.GOLDEN_SET_PATH
    df = pd.read_csv(path)
    if "label_source" not in df.columns:
        df["label_source"] = "heuristic_bootstrap_needs_human_review"
    if "excluded" not in df.columns:
        df["excluded"] = False

    unreviewed = df[df["label_source"] != "human_reviewed"].copy()
    if unreviewed.empty:
        print("[review] every row is already marked human_reviewed. Nothing to do.")
        return

    order = unreviewed.apply(_priority, axis=1)
    unreviewed = unreviewed.loc[order.sort_values(kind="stable").index]

    total = len(df)
    already_done = total - len(unreviewed)
    queue = deque(unreviewed.index.tolist())
    history = []  # stack of idx we've already processed THIS session, for 'b'

    print(f"[review] {already_done}/{total} already reviewed. "
          f"{len(queue)} left, ordered by priority (order_status_inquiry -> escalations -> rest).")
    print("[review] [Enter]=accept  1-6=change intent  e=toggle escalate  n=edit reason  "
          "x=exclude (off-topic/junk)  b=back one row  s=skip  q=save+quit. "
          "Combine actions, e.g. '3 e'.\n")

    count_this_session = 0
    while queue:
        idx = queue.popleft()
        position = already_done + count_this_session + 1
        _print_row(df, idx, position, total)

        try:
            choice = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "q":
            break

        if choice == "b":
            if not history:
                print("  (nothing to go back to)")
                queue.appendleft(idx)  # re-show the same row
                continue
            prev_idx = history.pop()
            df.at[prev_idx, "label_source"] = "heuristic_bootstrap_needs_human_review"
            count_this_session -= 1
            queue.appendleft(idx)      # put the current row back at the front
            queue.appendleft(prev_idx)  # show the previous row next
            df.to_csv(path, index=False)
            continue

        if choice == "s":
            continue

        tokens = [t for t in choice.replace(",", " ").split(" ") if t]

        for tok in tokens:
            if tok in {str(i + 1) for i in range(len(INTENTS))}:
                df.at[idx, "intent"] = INTENTS[int(tok) - 1]
            elif tok == "e":
                df.at[idx, "should_escalate"] = not bool(df.at[idx, "should_escalate"])
                if not df.at[idx, "should_escalate"]:
                    df.at[idx, "escalation_reason"] = ""
            elif tok == "x":
                df.at[idx, "excluded"] = not bool(df.at[idx, "excluded"])

        if "n" in tokens or ("e" in tokens and df.at[idx, "should_escalate"]):
            try:
                new_reason = input("  new escalation_reason (Enter to keep current): ").strip()
            except (EOFError, KeyboardInterrupt):
                new_reason = ""
            if new_reason:
                df.at[idx, "escalation_reason"] = new_reason

        df.at[idx, "label_source"] = "human_reviewed"
        history.append(idx)
        count_this_session += 1
        df.to_csv(path, index=False)  # save after every row -- safe to interrupt anytime

    reviewed_total = (df["label_source"] == "human_reviewed").sum()
    excluded_total = df["excluded"].astype(bool).sum()
    print(f"\n[review] saved. {count_this_session} rows reviewed this session, "
          f"{reviewed_total}/{total} reviewed overall, {excluded_total} excluded so far.")
    if reviewed_total < total:
        print("[review] run again to continue with the remaining rows.")
    else:
        print("[review] all rows reviewed! Re-run scripts/train.py and scripts/evaluate.py "
              "to get numbers based on the reviewed golden set (excluded rows are skipped automatically).")


if __name__ == "__main__":
    main()
