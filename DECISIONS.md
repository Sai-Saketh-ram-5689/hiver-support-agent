# Decision log

Sixteen non-obvious decisions made while building this, with reasons and trade-offs.

---

**1. Decision:** Auto-select the brand by counting agent-side (`inbound=False`) tweets, rather than hardcoding one.
**Reason:** The assignment requires inspecting the data before picking a brand, not choosing one from prior knowledge of well-known brands. An automatic, auditable rule (most support-side activity) is reproducible and explains itself in `data/processed/brand_selection.json`.
**Trade-off:** "Most tweets" isn't the same as "most useful, cleanest conversations" -- a brand with lots of tweets but mostly boilerplate replies could still win. This rule was validated in practice: it picked AppleSupport from a tiny 93-row convenience sample early on, then correctly switched to AmazonHelp once the real dataset was available (Section 2) -- exactly the self-correcting behavior an inspectable rule should have.

**2. Decision:** Selected brand is AmazonHelp.
**Reason:** On a 200,000-row random subsample of the real Kaggle dataset, AmazonHelp has by far the most support-side activity (12,188 of 90,725 agent tweets), ahead of AppleSupport (7,555) and Uber_Support (3,957) -- see `data/processed/brand_selection.json` for the full top-10.
**Trade-off:** Amazon's support volume spans many countries/languages on one handle, which is why an English-language filter (decision 15) was needed before this could produce a coherent English-language taxonomy and classifier.

**3. Decision:** 6 intents (`order_status_inquiry`, `delivery_issue`, `refund_or_billing`, `account_access`, `product_quality_damage`, `service_complaint`), derived from reading real AmazonHelp messages after the brand changed.
**Reason:** The taxonomy from an earlier AppleSupport-based test run (battery/update/crash categories) no longer applied once the real brand turned out to be AmazonHelp -- intents must come from the selected brand's actual conversations, not be carried over from a different brand's data.
**Trade-off:** `order_status_inquiry` ended up as a de facto catch-all in the bootstrap-labeling pass (decision 16) and is heavily overrepresented (127/220 golden examples) as a direct result -- see REPORT.md failure mode 4.

**4. Decision:** TF-IDF + Logistic Regression as the primary classifier, not an LLM or embeddings.
**Reason:** The assignment explicitly asks whether a classical model does reasonably well before reaching for an LLM. It's also fast, seed-reproducible, and fully explainable in an interview (a coefficient per token per class).
**Trade-off:** On the real, class-imbalanced training data (60% `order_status_inquiry`), it defaults to the majority-ish classes and scores 0 precision/recall on all 4 minority intents (REPORT.md Section 6) -- a real limitation of an unweighted linear classifier on imbalanced data, not a bug.

**5. Decision:** TF-IDF cosine similarity for retrieval, not a vector database or embeddings.
**Reason:** Spec explicitly discourages FAISS/vector DBs unless truly necessary. TF-IDF retrieval is transparent -- you can see exactly which tokens drove a match -- and trivial to explain live.
**Trade-off:** Misses semantic matches that share no vocabulary -- a real, documented failure mode (REPORT.md failure mode 3: a generic complaint outranked a topically relevant delivery example because it shared more/rarer tokens).

**6. Decision:** Conversation-level train/dev/test split (by `conversation_id`, anchored on the customer tweet), not a row-level random split.
**Reason:** Avoids the same thread appearing in both train and test, which is the assignment's explicit leakage warning.
**Trade-off:** At this scale, conversation-level splitting can leave some rare intents thin in one split -- e.g. `account_access` has only 3 train / 4 golden examples total across the whole 635-pair dataset.

**7. Decision:** The golden set (`data/golden/golden_set.csv`) is a stratified sample of the dev+test portion of the split (220 of 254 available); it is never touched during classifier training.
**Reason:** The assignment is explicit: "the golden set must be kept separate from training/tuning data." Stratifying (rather than pure random sampling) ensures the 4 minority intents (3-18 examples each in the pool) actually appear in the golden set instead of being drowned out by the 2 common ones.
**Trade-off:** None of the 220 golden examples were used to pick escalation thresholds (decision 16 used the dev split's own labels for that, computed separately) or to train the classifier -- the separation is real, not just labeled as such.

**8. Decision:** Use the real Kaggle dataset (`data/raw/twcs.csv`, 2.8M usable rows) once it became available, rather than continuing to rely on the earlier small real sample.
**Reason:** An earlier version of this repo ran on a 93-row public sample because this sandbox couldn't reach kaggle.com. Once the candidate downloaded the real file and provided it, every downstream number became far more meaningful (381 train / 220 golden vs. 8 / 5) with no code changes needed -- the pipeline was written for exactly this handoff.
**Trade-off:** None -- this is strictly an improvement. It's listed here because it caused the earlier AppleSupport-specific documentation (taxonomy, decision log entries, report) to need a full rewrite, which is itself worth knowing if you're comparing repo history.

**9. Decision:** Escalation thresholds were tuned via grid search on the real dev split (95 examples, `scripts/tune_thresholds.py`), not set by judgment alone.
**Reason:** At the earlier 8-training-example scale, a dev-set grid search would have been tuned on noise, so thresholds were set by judgment instead. With a real 95-example dev split, an honest grid search (dev only, never golden) became possible and is what the assignment actually asks for.
**Trade-off:** The grid search surfaced a stark trade-off (decision 10) rather than a clean winner -- tuning didn't produce a "good" number, just a more honestly-chosen one.

**10. Decision:** Among the threshold grid's options, chose the best-precision point with recall >= 0.75 (confidence=0.3, similarity=0.25) over the raw best-F1 point (confidence=0.3, similarity=0.15, which had recall=0.25).
**Reason:** True escalation-worthy cases are rare (~4% base rate) and represent the safety net -- missing one means auto-sending a reply that should have gone to a human. A lower-recall, higher-F1 threshold looks better on paper but is the wrong failure mode to optimize for in a support context.
**Trade-off:** Precision is still poor (0.07 on golden) -- 90 of 211 non-escalation-worthy examples get escalated anyway. This is an explicit, reasoned trade-off (recall over precision), not evidence the tuning failed; a business that weighs support-team load more heavily could reasonably pick a different point from the same grid search output.

**11. Decision:** Removed "refund" and "money back" from the sensitive-keyword escalation list; replaced "legal" and "privacy" with more specific phrases ("legal action", removed "privacy" entirely).
**Reason:** Discovered directly from real data: "refund" alone matched 12/220 (5.5%) of golden messages, most of which were ordinary billing questions, not fraud/legal/account-security issues the sensitive-keyword check is meant to catch. Generic words that are simply common in this domain make poor "sensitive" triggers.
**Trade-off:** The remaining list (`unauthorized`, `fraud`, `chargeback`, `data breach`, `hacked`, `gdpr`, `identity theft`, `legal action`, `lawsuit`, `cancel/delete my account`, `charged twice`/`double charged`) is more specific and therefore rarer -- it will also miss some real sensitive cases phrased in words not on this list. This is an inherent limitation of a keyword list rather than a model; documented, not hidden.

**12. Decision:** Response generation checks for `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` and falls back to the single best retrieved historical response (verbatim, labeled `[FALLBACK]`) when neither is set.
**Reason:** Assignment section 28 requires the core pipeline to run with zero API keys. No key is configured in this sandbox, so the fallback path is what actually produced every one of the 220 replies in this run.
**Trade-off:** Fallback replies can be near-duplicates of a real historical reply rather than tailored to the new message's specifics; disclosed via `generation_mode: "fallback"` on every output.

**13. Decision:** LLM-judge reply-quality scoring and judge/human agreement are built as a working mechanism but report `"Not measured in this prototype"` rather than a number.
**Reason:** No API key -> no judge scores -> nothing to compute agreement against. Inventing a plausible-looking agreement table would be indistinguishable from fabrication to a reader.
**Trade-off:** The reply-quality and human-agreement deliverables are demonstrated as working code paths (`data/golden/human_audit_template.csv` has all 220 rows ready), not as reported results, until run with a key and a human reviewer.

**14. Decision:** Near-duplicate/leakage check runs golden messages against the retrieval corpus (TF-IDF cosine similarity >= 0.97).
**Reason:** Assignment section 18 specifically warns against retrieving the exact target response and calling the result "well grounded."
**Trade-off:** 0 flagged in this run -- reassuring, but the check only catches near-identical *text*, not paraphrased leakage.

**15. Decision:** Added a lightweight English-language heuristic filter (`src/preprocessing.is_probably_english`: mostly-ASCII + contains a common English stopword) applied to customer messages before pairing.
**Reason:** AmazonHelp's real Twitter support spans many languages on one handle (Spanish, Portuguese, French, Japanese, and more were all visible in a raw sample). Mixing languages into one intent taxonomy and one TF-IDF vocabulary would make both far less meaningful, and the assignment explicitly permits documented preprocessing simplifications over pretending the data is cleaner than it is.
**Trade-off:** Not a real language detector -- some short/slangy English messages may be dropped, and some short non-English messages heavy in ASCII/English loanwords may pass through. No extra dependency was added for this (kept in line with "no huge dependency lists"); a real `langdetect`-style library would be a one-week improvement (REPORT.md Section 10).

**16. Decision:** Built `src/bootstrap_labeler.py`, a fully transparent keyword-cascade heuristic, to draft intent/escalation labels across the real 635-pair dataset (381 train + 220 golden), rather than either (a) hand-reading all 635 messages in this session or (b) leaving them unlabeled.
**Reason:** At 13 pairs, manual reading was feasible and was done directly. At 635 pairs it is not, in one sitting -- but leaving the golden set unlabeled would make the evaluation harness untestable. A simple, fully-readable keyword cascade (documented top-to-bottom in the module itself) gives a fast, auditable starting point.
**Trade-off:** This is explicitly NOT a hand-labeled set -- every row is tagged `label_source: heuristic_bootstrap_needs_human_review`, and REPORT.md Section 5 gives a priority order for the human review this still requires before submission. The cascade's catch-all bucket (`order_status_inquiry`) is known to over-absorb messages that don't match a more specific keyword (REPORT.md failure mode 4) -- the single most valuable manual-review target.

**17. Decision:** Built two dedicated interactive review tools (`scripts/review_golden_set.py` for intent, `scripts/review_escalation.py` for escalation) rather than hand-editing the CSV, and used them to actually review all 220 golden examples across both dimensions.
**Reason:** Editing a 220-row CSV by hand in a spreadsheet is slow and error-prone (easy to lose track of what's been checked). A resumable, one-row-at-a-time terminal tool with an explicit "reviewed" flag per dimension makes the review process itself auditable -- `label_source` and `escalation_reviewed` on every row prove real review happened, not just that a script ran. Splitting escalation into its own pass (rather than reviewing it alongside intent) mattered in practice: an early attempt reviewing both at once resulted in intent being corrected but escalation being silently left at its heuristic default on every row, because a single combined review session made it easy to focus on one dimension and forget the other.
**Trade-off:** Two separate passes over the same 220 messages takes longer than one combined pass would in principle -- but the alternative (a combined pass) is exactly what produced the silent-miss failure this decision describes, so the extra time is the cost of the review actually being complete.

**18. Decision:** After hand review surfaced a specific, reproducible escalation blind spot (7 of 15 real escalation-worthy messages auto-handled -- e.g. g148's "my account has been compromised" not matching any `SENSITIVE_KEYWORDS` entry), we deliberately did NOT patch `src/config.py` or `src/escalation.py` to fix it before final evaluation.
**Reason:** The specific fixes suggested by these examples (adding "compromised" to the keyword list, wiring the existing-but-unused shouting heuristic from `src/bootstrap_labeler.py` into the real inference-time escalation logic) would be informed directly by reading golden-set failures. Applying them now and re-evaluating would improve the reported escalation numbers using knowledge of the exact test set they're measured against -- a mild form of tuning to the test set, which the assignment explicitly warns against ("these thresholds MUST NOT simply be chosen to produce the best-looking result").
**Trade-off:** The final escalation numbers in REPORT.md (precision 0.08, recall 0.53) are therefore worse than what a quick post-hoc patch could show, and worse than the pre-review numbers (recall 0.78) -- because the pre-review ground truth was wrong (only 9 of the real 15 escalation-worthy cases), not because the system regressed. This is the single most important trade-off in the whole project to be able to explain live: a lower, honestly-measured number was chosen over a higher one produced by fitting to the evaluation set. The fix itself is documented as the top "one more week" item (REPORT.md Section 10) rather than silently applied.
