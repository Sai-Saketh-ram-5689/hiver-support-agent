import pandas as pd

df = pd.read_csv("data/golden/golden_set.csv")

corrections = {
    "g105": "Unexplained charge on account, no reason given",
    "g213": "Money taken, refund refused, referred elsewhere -- unresolved billing dispute",
    "g014": "Stuck in a login loop, cannot access account",
    "g036": "Account linking blocked despite proof of ownership",
    "g038": "Money dispute unresolved after repeated contact attempts",
    "g053": "2-step verification code rejected, locked out of account",
    "g148": "Customer reports account compromise / possible phishing, needs security review",
    "g168": "Refund issued but never credited -- unresolved billing discrepancy",
}

for id_, reason in corrections.items():
    mask = df["id"] == id_
    if not mask.any():
        print(f"WARNING: {id_} not found")
        continue
    df.loc[mask, "should_escalate"] = True
    df.loc[mask, "escalation_reason"] = reason

df.to_csv("data/golden/golden_set.csv", index=False)
print(f"Updated {len(corrections)} rows.")
print(df[df["id"].isin(corrections)][["id", "should_escalate", "escalation_reason"]].to_string())