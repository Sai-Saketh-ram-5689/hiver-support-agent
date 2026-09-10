import pandas as pd, json

golden = pd.read_csv("data/golden/golden_set.csv")
print("New intent distribution:")
print(golden["intent"].value_counts())
print()
print("should_escalate distribution:")
print(golden["should_escalate"].value_counts())
print()

with open("results/evaluation.json") as f:
    ev = json.load(f)
print("Per-class report:")
print(json.dumps(ev["classification"]["tfidf_logreg"]["per_class_report"], indent=2))