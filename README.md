# Hiver Customer Support Agent (AmazonHelp)

An AI support agent for one brand's Twitter customer-support conversations:
classifies intent, drafts a grounded reply from historical resolutions, and
decides auto-handle vs. escalate with a stated reason.

**Read `REPORT.md` Section 0 before trusting any number in this repo.**
Runs on the real Kaggle dataset (`data/raw/twcs.csv`, 2.8M usable rows,
subsampled to 200k), auto-selected **AmazonHelp** as the brand, and has a
381-example training set and a **220-example golden set that has been
genuinely hand-reviewed** by the candidate across two independent passes
(intent categorization, then escalation judgment -- see "Data provenance"
below). Training labels remain heuristic; only the evaluation set required
hand-labeling per the assignment.

## Quick start (< 15 minutes, no API key needed)

```bash
pip install -r requirements.txt
python scripts/prepare_data.py      # builds data/processed/ from data/raw/twcs.csv
python scripts/train.py             # trains the classifier + retrieval index
python scripts/evaluate.py          # evaluates against the held-out, hand-reviewed golden set
python -m pytest tests/ -v          # 18 tests
python demo.py "my package never arrived and it's been a week"
```

Note: `data/golden/golden_set.csv` in this repo is already the final,
hand-reviewed version -- don't re-run `scripts/build_golden_set.py`, since
that would overwrite it with a fresh, unreviewed heuristic draft.

## Data provenance (read this before citing any number)

- **Dataset:** real Kaggle `twcs.csv`, subsampled to 200,000 rows (seed 42). Source:
  [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
  by Stuart Axelbrooke (Thought Vector), CC BY-NC-SA 4.0. The committed excerpts carry the same
  license; see [data/README.md](data/README.md#source-and-license).
- **Brand:** AmazonHelp, auto-selected by support-tweet volume.
- **Golden set (220 examples):** hand-reviewed in two passes:
  1. `scripts/review_golden_set.py` -- every message read and
     intent-categorized by hand (`label_source` = `human_reviewed` on all
     220 rows).
  2. `scripts/review_escalation.py` -- a second, independent pass judging
     only whether each message should escalate (`escalation_reviewed` =
     `True` on all 220 rows).
- **Training set (381 examples):** still heuristic-labeled
  (`src/bootstrap_labeler.py`) -- not hand-reviewed. This matters:
  REPORT.md Section 8 shows the classifier's failures are best explained
  by training on this unreviewed, catch-all-biased data, even though the
  set it's *evaluated against* is now trustworthy.

## What hand review actually changed

Intent accuracy **dropped** from 0.68 (against heuristic labels) to 0.39
(against hand-reviewed labels) -- not a regression, but proof the
heuristic labeler was inflating the number by sharing the classifier's own
bias. `order_status_inquiry` dropped from 127 to 65 examples once
mislabeled catch-all rows were corrected; every other intent grew.
Escalation recall dropped from 0.78 to 0.53 for the same reason: hand
review found 15 real escalation-worthy cases (vs. 9 heuristic ones),
including messages like "my account has been compromised" that the
original heuristic missed entirely. Full story: `REPORT.md` Sections 6, 8, 9.

## Architecture

```
Customer message -> Intent classifier -> Escalation check
                            |
                            v
                  Historical retrieval (TF-IDF)
                            |
                            v
                  LLM response draft (or fallback)
                            |
                            v
              Final response + escalation reason
```

- `src/preprocessing.py` -- load, clean, English-filter, brand selection, conversation pairing
- `src/bootstrap_labeler.py` -- transparent keyword-cascade draft labeler (used for training data; golden set has since been hand-corrected)
- `src/classifier.py` -- majority baseline + TF-IDF/LogReg intent classifier
- `src/retrieval.py` -- TF-IDF cosine-similarity historical-response retrieval
- `src/escalation.py` -- rule-based auto-handle/escalate decision (see REPORT.md failure mode 3 for a known gap, left unfixed deliberately -- DECISIONS.md #18)
- `src/response.py` -- LLM reply generation with a retrieval-based fallback
- `src/agent.py` -- `run_agent()`, the single public interface
- `src/evaluation.py` -- classification/escalation metrics, LLM judge, human agreement
- `scripts/prepare_data.py`, `build_golden_set.py`, `train.py`, `tune_thresholds.py`, `evaluate.py`, `review_golden_set.py`, `review_escalation.py`
- `demo.py` -- CLI demo

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Python 3.10+ required (developed and tested on 3.12).

## Configuration

All tunable values (random seed, brand override, raw-sample size,
thresholds, sensitive keywords, paths) live in `src/config.py`, documented
inline. Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` for
LLM-generated replies and LLM-judge scoring; both are optional.

## Running preprocessing

```bash
python scripts/prepare_data.py
```
Loads `data/raw/twcs.csv`, subsamples to 200,000 rows, cleans it, filters
to English customer messages, auto-selects a brand, builds pairs, and
writes a conversation-level train/dev/test split plus heuristic-labeled
`train_labeled.csv`/`dev_labeled.csv` to `data/processed/`.

## Training

```bash
python scripts/train.py
```
Trains on `data/processed/train_labeled.csv` (still heuristic-labeled),
fits the retrieval index, saves both to `models/`. Never touches the
golden set.

## Evaluation

```bash
python scripts/evaluate.py
```
Evaluates against `data/golden/golden_set.csv` (the hand-reviewed 220).
Writes `results/evaluation.json`, `results/agent_outputs_on_golden.csv`,
`results/confusion_matrix.png`.

## Re-reviewing the golden set (if you want to redo or extend it)

```bash
python scripts/review_golden_set.py     # intent, resumable, tracks label_source
python scripts/review_escalation.py     # escalation, resumable, tracks escalation_reviewed
```
Both skip rows already marked reviewed, so they're safe to re-run --
they'll report "nothing to do" if everything's already been through both
passes (which this repo's `golden_set.csv` already has).

## Tuning escalation thresholds (optional)

```bash
python scripts/tune_thresholds.py
```
Grid-searches confidence/similarity thresholds against the dev split
(still heuristic-labeled -- REPORT.md Section 10 flags this as an
inconsistency worth fixing next).

## Running the demo

```bash
python demo.py "my package never arrived and it's been a week"
```

## Results

See `REPORT.md` Section 6. Summary: TF-IDF+LogReg beats the majority
baseline (0.39 vs 0.30 accuracy) on the real, hand-reviewed 220-example
golden set, but macro F1 is poor (0.16) -- 4 of 6 intents are never
predicted. Escalation: precision 0.08, recall 0.53 -- 7 of 15 real
escalation-worthy cases are missed, including a message explicitly
reporting account compromise. **Read REPORT.md Section 9 before citing
any number out of context.**

## Failure analysis

Top 5 failure modes with real, hand-verified examples: `REPORT.md` Section 8.

## Limitations

- Training data is still heuristic-labeled; only the golden/evaluation set
  was hand-reviewed (per the assignment's specific requirement).
- A known escalation gap (missing sensitive-keyword coverage, an
  unused shouting signal) was found during review and deliberately left
  unfixed to avoid tuning against the evaluation set -- see
  `DECISIONS.md` #18.
- No LLM API key was available, so response generation and judge scoring
  are unmeasured.
- Only a 200,000-row subsample (of 2.8M) was processed.

Full detail in `REPORT.md`.

## Decision log

18 non-obvious decisions with reasons and trade-offs: `DECISIONS.md`.

## AI usage disclosure

AI coding assistance (Claude) was used for implementation, debugging,
documentation, and to build the interactive review tools that made
hand-reviewing 220 examples across two dimensions practical. The intent
and escalation labels in the final `data/golden/golden_set.csv` were
personally read and judged by the candidate  -- verifiable via the
`label_source` (`human_reviewed`) and `escalation_reviewed` (`True`)
columns on all 220 rows.
