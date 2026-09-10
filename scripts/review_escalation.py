import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config


def main():
    path = config.GOLDEN_SET_PATH
    df = pd.read_csv(path)
    if "escalation_reviewed" not in df.columns:
        df["escalation_reviewed"] = False

    unreviewed = df[~df["escalation_reviewed"].astype(bool)]
    if unreviewed.empty:
        print("[review_escalation] every row already reviewed for escalation. Nothing to do.")
        return

    total = len(df)
    already_done = total - len(unreviewed)
    print(f"[review_escalation] {already_done}/{total} already reviewed. {len(unreviewed)} left.")
    print("[review_escalation] [Enter]=keep as-is  e=flip escalate  n=edit reason  s=skip  q=save+quit\n")

    count = 0
    for idx in unreviewed.index:
        row = df.loc[idx]
        print("=" * 70)
        print(f"[{already_done + count + 1}/{total}] id={row['id']}  intent={row['intent']}")
        print(f'MESSAGE: "{row["customer_message"]}"')
        print(f"CURRENT should_escalate: {row['should_escalate']}  (reason: {row.get('escalation_reason', '')})")

        try:
            choice = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "q":
            break
        if choice == "s":
            continue

        tokens = choice.split()
        if "e" in tokens:
            df.at[idx, "should_escalate"] = not bool(df.at[idx, "should_escalate"])
            if not df.at[idx, "should_escalate"]:
                df.at[idx, "escalation_reason"] = ""

        if "n" in tokens or ("e" in tokens and df.at[idx, "should_escalate"]):
            try:
                reason = input("  escalation_reason (Enter to keep current): ").strip()
            except (EOFError, KeyboardInterrupt):
                reason = ""
            if reason:
                df.at[idx, "escalation_reason"] = reason

        df.at[idx, "escalation_reviewed"] = True
        count += 1
        df.to_csv(path, index=False)

    reviewed_total = df["escalation_reviewed"].astype(bool).sum()
    print(f"\n[review_escalation] saved. {count} reviewed this session, {reviewed_total}/{total} overall.")
    if reviewed_total < total:
        print("[review_escalation] run again to continue.")
    else:
        print("[review_escalation] done! Re-run scripts/evaluate.py.")


if __name__ == "__main__":
    main()