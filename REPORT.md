# Hiver Customer Support Agent — Report

## 0. Read this first: what data these numbers come from

The real Kaggle dataset (`thoughtvector/customer-support-on-twitter`, ~2.8M
usable rows) was downloaded and placed at `data/raw/twcs.csv`.
`scripts/prepare_data.py` subsamples it to 200,000 rows (fixed seed) and
auto-selects **AmazonHelp** as the brand (12,188 of 90,725 agent tweets in
the subsample -- see `data/processed/brand_selection.json`).

**The golden evaluation set (220 examples) is genuinely hand-reviewed by
the candidate**, in two independent passes:
1. **Intent review** (`scripts/review_golden_set.py`) -- every one of the
   220 messages read and categorized by hand, correcting a keyword-cascade
   draft (`src/bootstrap_labeler.py`).
2. **Escalation review** (`scripts/review_escalation.py`) -- a second,
   independent pass over the same 220 messages judging only
   "should this escalate to a human," also correcting the same draft.

This is the actual, defensible "hand-labelled golden set" the assignment
asks for -- not an AI-drafted approximation. The training data
(`data/processed/train_labeled.csv`, 381 examples) is still
heuristic-labeled; the assignment requires hand-labeling for the
evaluation set specifically, and Section 9 discusses what that means for
training-side numbers.

One number to hold onto while reading this report: **classification
accuracy dropped from 0.68 to 0.39 once the golden labels were corrected
from the heuristic draft to real hand review.** That is not a regression
in the system -- it is the review working exactly as intended, and it is
the single most important finding in this report (Section 9).

## 1. Problem framing

**What we're building:** for one brand's Twitter support conversations,
classify an incoming customer message into a small intent taxonomy, draft
a reply grounded in how that brand has actually resolved similar issues
before, and decide auto-handle vs. escalate-to-human with a stated reason.

**What "good" means here:** a reply is good if it is *grounded* (traceable
to a real historical resolution, not invented) and the escalation call is
*safe* (it escalates when a human should look at it, even if the
classifier is confident and retrieval found a plausible match). Section 8
shows this second property is where the current system falls shortest.

**What we intentionally did not build:** a vector database, an LLM agent
framework, a polished dashboard, multi-brand support, or a system tuned to
produce an impressive headline number -- see `DECISIONS.md` #17 for a
concrete case where we deliberately chose not to patch the code to
improve a number after seeing it in evaluation.

## 2. Dataset

- **Source:** real Kaggle export, `data/raw/twcs.csv` (2,811,774 usable
  rows), subsampled to 200,000 rows (seed 42).
- **Brand selected:** **AmazonHelp**, auto-selected by support-side tweet
  volume (12,188 of 90,725), ahead of AppleSupport (7,555).
- **English-language filter:** a documented heuristic (mostly-ASCII +
  common English stopword) kept 83,925 of 92,760 candidate customer
  messages -- this dataset spans many languages on one brand handle.
- **Pairs built:** 635, split 381 train / 95 dev / 159 test
  (conversation-level, no leakage). Golden set (220) is a stratified
  sample of dev+test.

## 3. System design

```
Customer message
      |
      v
Intent classifier (TF-IDF + Logistic Regression)
      |
      +---------> intent_confidence
      |
      v
Historical retrieval (TF-IDF cosine similarity, top-3)
      |
      +---------> top_similarity, evidence[]
      v
Escalation check (rule-based: confidence, similarity, sensitive keywords)
      |
      v
Response generation (LLM if API key present, else best-match fallback)
      |
      v
Final: {intent, confidence, reply, needs_escalation, reason, evidence}
```

## 4. Intent taxonomy

The 6 intents (unchanged from the draft taxonomy -- only the row-level
labels moved during review):

| Intent | Description | Golden support (post-review) | (heuristic draft, for comparison) |
|---|---|---|---|
| `delivery_issue` | Package not delivered, late, lost, stolen, misdelivered | **69** | 59 |
| `order_status_inquiry` | Simple order/tracking/membership question, no complaint | **65** | 127 |
| `service_complaint` | Frustration about the support experience itself | **33** | 8 |
| `refund_or_billing` | Refund not processed, wrong/unauthorized charge | **25** | 18 |
| `product_quality_damage` | Item damaged/defective/wrong | **18** | 4 |
| `account_access` | Can't log in, reset password, verify account | **10** | 4 |

The shift is the headline finding of the whole review process:
`order_status_inquiry` was cut nearly in half (127 -> 65) once the
bootstrap labeler's catch-all bias was corrected, and every other intent
grew -- `service_complaint` alone grew 4x (8 -> 33). This confirms exactly
what `REPORT.md`'s earlier draft predicted before review even started
(then-Section 9: "`order_status_inquiry` is overrepresented as the
labeler's catch-all bucket").

## 5. Evaluation methodology

- **Golden set:** `data/golden/golden_set.csv`, 220 examples, **hand
  reviewed in full** across two independent passes (intent, then
  escalation) -- see Section 0. `label_source` is `human_reviewed` for
  all 220 rows; `escalation_reviewed` is `True` for all 220.
- **Training data:** `data/processed/train_labeled.csv`, 381 examples,
  still heuristic-labeled (`src/bootstrap_labeler.py`). Only the
  evaluation set was hand-reviewed, per the assignment's specific
  requirement -- this asymmetry matters and is discussed in Section 9.
- **Metrics:** accuracy, macro F1, weighted F1, per-class precision/recall/F1,
  confusion matrix (classification); accuracy/precision/recall/F1
  (escalation).
- **LLM judge & human agreement:** mechanism implemented, not run in this
  session (no LLM API key set).

## 6. Results

All numbers from `results/evaluation.json`, golden set n=220 (fully hand-reviewed).

| System | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Majority baseline (trivial) | 0.30 | 0.08 | 0.13 |
| TF-IDF + Logistic Regression (simple) | 0.39 | 0.16 | 0.29 |

Per-class breakdown:

| Intent | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `order_status_inquiry` | 0.33 | 1.00 | 0.50 | 65 |
| `delivery_issue` | 0.91 | 0.30 | 0.46 | 69 |
| `account_access` | 0.00 | 0.00 | 0.00 | 10 |
| `product_quality_damage` | 0.00 | 0.00 | 0.00 | 18 |
| `refund_or_billing` | 0.00 | 0.00 | 0.00 | 25 |
| `service_complaint` | 0.00 | 0.00 | 0.00 | 33 |

**Escalation** (`INTENT_CONFIDENCE_THRESHOLD=0.3`, `SIMILARITY_THRESHOLD=0.25`,
tuned earlier against the dev split): accuracy 0.56, precision 0.08,
recall 0.53, F1 0.14. Confusion: of 15 hand-confirmed escalation-worthy
examples, 8 were caught; of 205 that didn't need escalation, 89 were
escalated anyway.

**Leakage check:** 0 golden messages flagged as near-duplicates of the
retrieval corpus.

**Reply generation:** fallback mode throughout (no LLM key); LLM judge:
not measured in this prototype.

## 7. Response evaluation

Same as the pre-review draft's finding: without an LLM key, replies are
reused historical responses, traceable but not tailored. Review didn't
change this -- it only affects labels, not the response-generation code
path.

## 8. Failure analysis: top 5 failure modes

**1. Four of six intents are never predicted at all -- and this is now
confirmed against real ground truth, not noisy labels.**
`account_access`, `product_quality_damage`, `refund_or_billing`, and
`service_complaint` all score exactly 0 precision/recall despite having
real support in the hand-reviewed golden set (10-33 examples each).
*Real example:* "@AmazonHelp I put in email and password and sign in and
goes back to where I signed in" (g014) -- unambiguously `account_access`,
predicted `order_status_inquiry` (confidence 0.58).
*Hypothesis:* the training data (`train_labeled.csv`) is still
heuristic-labeled and was never hand-reviewed, so it almost certainly has
the same catch-all bias the golden set had *before* review -- the
classifier was trained on exactly the kind of mislabeled data the golden
review just proved is wrong. Fixing the golden set's labels didn't fix
the training data generating the predictions being measured.
*Fix:* apply the same hand-review process to `train_labeled.csv` --
Section 10.

**2. `delivery_issue`, the single largest real intent (69 examples), is
missed 70% of the time.**
Recall is only 0.30 -- 48 of 69 real delivery complaints get predicted as
`order_status_inquiry`.
*Real example:* "est ce qu'il est possible de me faire livrer avant 20h
quand même?" (g001, French: "is it possible to deliver to me before 8pm
anyway?") -- predicted `order_status_inquiry` at 0.76 confidence, high for
this model.
*Hypothesis:* same root cause as failure mode 1 -- `order_status_inquiry`
dominates training data, so the classifier defaults to it whenever a
delivery message doesn't contain training data's most delivery-specific
vocabulary.
*Fix:* same as failure mode 1 (retrain on hand-reviewed data), plus
consider class-weighting given how skewed even a corrected distribution
likely still is.

**3. The escalation policy misses genuine security/billing cases even
when correctly informed by real ground truth -- the report's central
finding.**
7 of 15 hand-confirmed escalation-worthy messages were auto-handled
anyway. The mechanism is precise and reproducible:
- **g148**: "my account has been compromised" -- explicit account-security
  language, but "compromised" is not in `SENSITIVE_KEYWORDS`
  (`unauthorized`, `fraud`, `hacked`, etc. are, but this phrasing wasn't
  anticipated).
- **g105, g168, g213**: real, unresolved billing disputes ("charged a
  random £3", "refund issued but not credited", "taken £15... referred me
  to my bank"). Classifier confidence (0.44-0.60) and retrieval similarity
  (0.26-0.27) were both just high enough to avoid the numeric thresholds,
  because these messages resemble *other* billing complaints in training
  data closely enough for the model to feel "confident" -- confidence here
  measures "this looks like other refund messages," not "this case is
  safe to auto-handle."
- **g036**: account-linking dispute, confidence 0.63, similarity 0.27 --
  same pattern.
- **g028**: "NOT A WAY TO PACK A [product] DISGRACE" -- all-caps,
  emotionally intense, but the *production* escalation logic
  (`src/escalation.py`) has no shouting/intensity signal at all. (A
  shouting heuristic exists, but only inside `src/bootstrap_labeler.py`'s
  *draft-labeling* function -- it was never wired into the actual
  inference-time policy. This is a real architecture gap the review
  surfaced, not a tuning issue.)
*Hypothesis:* the escalation rule answers "do we have enough evidence to
act," which is a different question from "does this case need a human
regardless of evidence quality." Billing disputes and account-security
messages can be classified confidently and retrieved well while still
being exactly the cases a human should see.
*Fix considered and deliberately NOT applied:* adding "compromised" to
`SENSITIVE_KEYWORDS` and wiring the shouting heuristic into
`escalation.py` would likely improve this number -- but both changes would
be informed directly by reading golden-set failures, which is a mild form
of tuning against the evaluation set. We chose to report the mechanism
honestly instead of patching it post-hoc (`DECISIONS.md` #17). This is the
clearest, most concrete "one more week" item (Section 10).

**4. Retrieval sometimes grounds a reply in a topically-similar but
substantively-wrong past case.**
Unchanged from the pre-review finding: TF-IDF ranks by shared tokens, not
meaning, so a generic emotional phrase can outrank a more relevant
specific example. This is a property of the retrieval method, not
affected by golden-set label quality.

**5. Brand selection and the English-filtered pairing pool represent
related but distinct populations.**
Unchanged from the pre-review finding (`REPORT.md` predecessor, Section
8 #5) -- brand selection runs on all agent tweets regardless of language;
pairing then filters customer messages to English only.

## 9. What is misleading about my headline number?

- **The intent-accuracy drop (0.68 -> 0.39) after hand review is the
  central finding of this report, not a footnote.** The earlier,
  heuristic-labeled golden set made the classifier look nearly twice as
  accurate as hand review shows it actually is, because the heuristic
  labeler and the classifier shared the same bias (both defaulted
  ambiguous messages to `order_status_inquiry`). Any evaluation using
  AI-drafted or heuristic labels as ground truth risks measuring
  "agreement with the labeler's bias," not real performance -- and this
  report has a concrete, reproducible before/after number showing exactly
  how large that risk was here (29 percentage points of accuracy).
- **The training data was never subjected to the same review.** The
  classifier producing every prediction in Section 6 was trained on
  `train_labeled.csv`, which is still heuristic-labeled. The golden
  review proved the heuristic labeler is unreliable; nothing in this
  report has yet verified whether the *training* data has the same
  problem, though failure modes 1-2 strongly suggest it does.
- **Escalation recall also dropped after review (0.78 -> 0.53), for the
  right reason.** The pre-review escalation number was measured against
  9 heuristic `True` labels; hand review found 15 real ones (adding 6 the
  heuristic missed, like g148's account-compromise message) while
  confirming most of the original 9. The lower recall isn't the system
  getting worse -- it's the same policy being tested against a harder,
  more honest bar.
- **A concrete, deliberate choice not to fix a discovered gap is
  disclosed, not hidden** (failure mode 3) -- readers should not assume
  every discovered issue was patched, and should specifically expect the
  escalation numbers to look worse than they would if we had incorporated
  golden-set-derived fixes.
- **200,000 of 2,811,774 real rows were used (~7%)**, a different brand
  might be selected at full scale or with a different seed.
- **Reply-quality and judge/human-agreement remain entirely unmeasured**
  in this run -- no LLM key is set.
- **Golden-set review was done by one reviewer** (the candidate), with no
  second annotator to check inter-annotator agreement -- a single
  reviewer's judgment calls (e.g., the 3 borderline escalation cases
  discussed during review) are still a source of label noise, just a much
  smaller one than an unreviewed heuristic.

## 10. What I'd do with one more week

1. **Apply the same hand-review process to the 381-example training
   set.** This is now the highest-value next step by a wide margin --
   failure modes 1 and 2 both trace back to training data that almost
   certainly has the same catch-all bias the golden set had before review.
2. **Decide on and apply the escalation fix from failure mode 3** (expand
   `SENSITIVE_KEYWORDS` to include phrases like "compromised", and wire
   the existing-but-unused shouting heuristic into `src/escalation.py`),
   then re-evaluate and report both the before/after numbers and the
   reasoning transparently -- rather than silently improving the number.
3. **Rebalance or class-weight the classifier** given the training
   distribution is likely still skewed toward `order_status_inquiry`.
4. **Get a second reviewer** for even a 30-example overlap with the
   golden set to measure inter-annotator agreement on intent and
   escalation calls.
5. **Add an `ANTHROPIC_API_KEY`**, run the real LLM response + judge path,
   and collect a genuine human audit for judge/human agreement.
6. **Re-run `scripts/tune_thresholds.py`** now that dev-split labels could
   also be hand-reviewed, rather than relying on heuristic dev labels for
   threshold selection while golden labels are hand-verified -- currently
   an inconsistency in label quality across splits.

## 11. Decision log

See `DECISIONS.md` (17 entries).

## AI assistance

AI coding assistance (Claude) was used for implementation, debugging,
documentation, and to build the two interactive review tools
(`scripts/review_golden_set.py`, `scripts/review_escalation.py`) that made
hand-reviewing 220 examples across two dimensions practical. The actual
intent and escalation labels in `data/golden/golden_set.csv` were read and
judged by the candidate (Rishi), row by row, across two independent
review sessions -- this is disclosed in `label_source`
(`human_reviewed`, all 220 rows) and `escalation_reviewed` (`True`, all
220 rows). The candidate is responsible for understanding every design
decision in `DECISIONS.md` and being able to explain and modify this code
live, as the assignment requires.
