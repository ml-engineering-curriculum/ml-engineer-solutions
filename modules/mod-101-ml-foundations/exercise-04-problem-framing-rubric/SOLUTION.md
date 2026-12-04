# SOLUTION — Exercise 04: Problem-framing rubric

> Reference solution for
> [`lessons/mod-101-ml-foundations/exercises/exercise-04-problem-framing-rubric.md`](https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-04-problem-framing-rubric.md)
> in the paired learning repo. Read it only after attempting your own
> submission.

## 1. Solution overview

This is a **design exercise**, not a coding drill. The deliverable is
a reusable rubric a reviewer can walk through end-to-end in under 30
minutes to decide whether a proposed ML project is well-framed enough
to begin, plus a worked example applying the rubric to a concrete
scenario.

A well-framed ML problem needs crisp answers to seven questions:

1. **Decision.** What action does the model's output cause?
2. **Target.** What is being predicted, and how is it measured?
3. **Inputs.** What features are legally and operationally available
   *at inference time*?
4. **Metric.** What offline metric correlates with the decision's
   value, and what threshold is "ship-worthy"?
5. **Baseline.** What's the best non-ML answer, and how will the ML
   solution beat it?
6. **Risk.** What goes wrong when the model is wrong — for whom, and
   at what cost?
7. **Feedback loop.** How is ground truth collected post-deployment?

The reference solution is a single document:

| Section | Role |
| --- | --- |
| The rubric | The seven-question checklist + what "complete / partial / missing" looks like for each. |
| Worked example | Applying the rubric to a realistic scenario (fraud triage). |
| Grading key | How reviewers score a learner's submission. |

Three non-obvious decisions:

- **"Inference-time features" is a separate check.** Many project
  proposals list a feature that is only known after the event you're
  trying to predict (leakage). The rubric calls this out explicitly
  because it is a single-question killer.
- **Harms framing uses NIST AI RMF categories.** NIST AI RMF
  ([nist.gov/itl/ai-risk-management-framework](https://www.nist.gov/itl/ai-risk-management-framework))
  provides a stable, vendor-neutral vocabulary (`Valid and Reliable`,
  `Safe`, `Secure and Resilient`, `Accountable and Transparent`,
  `Explainable and Interpretable`, `Privacy-Enhanced`, `Fair`) that the
  rubric maps the risk question onto. Using an official framework
  keeps review conversations grounded.
- **The baseline question comes before the metric question.** If the
  team cannot articulate the non-ML baseline they will chase a metric
  improvement that produces no decision improvement. Google's
  *Rules of ML* calls this "Rule #1: Don't be afraid to launch a
  product without machine learning" for exactly this reason.

<!-- needs-research: Confirm the learning lesson's canonical scenario (fraud, churn, forecasting, etc.) matches the worked example here; swap the example if the lesson uses a different domain. -->

## 2. Worked answer or implementation

### Part A — the seven-question rubric

For each question, a submission scores **complete / partial / missing**.
"Complete" means a reviewer with no domain context could reproduce the
team's reasoning from what's written. "Partial" means the answer is
present but qualitative where it needs a number, or hand-wavy where it
needs a mechanism.

#### 1. Decision

- What **action** does the model's output trigger? Approve a
  transaction? Route a ticket? Surface a recommendation? Page a human?
- What is the **unit of decision** (per user, per request, per day)?
- Who or what **consumes** the output (another service, a dashboard, a
  human reviewer)?

**Complete** example: "For every incoming transaction, output
`score ∈ [0, 1]`; auto-approve if `< 0.1`, send to reviewer if
`0.1 ≤ score < 0.9`, auto-decline if `≥ 0.9`. Each decision is logged
to Kafka topic `fraud.decisions.v1`."

**Missing** example: "Predict whether the transaction is fraud."
— no action, no threshold, no consumer.

#### 2. Target

- What is the **target variable**? Define it with the exact
  boolean/integer/numeric type and the exact collection procedure.
- Is the target **noisy** or **delayed**? If so, by how much?

**Complete** example: "`is_chargeback_within_90d`: boolean, true iff
the transaction receives a chargeback claim within 90 days. ~1–2%
positive rate, ~30-day median reporting delay."

**Missing** example: "Is this transaction fraud." — undefined
operationally.

#### 3. Inputs (inference-time only)

- List every feature you plan to use.
- For each, mark whether it is available **at the moment the decision
  is made**, not just in the training data.
- Features derived from the *outcome* (customer feedback, downstream
  system flags) are **leakage**. The rubric scores any such feature as
  an automatic fail on this question.

**Complete** example: "merchant category, amount, hour-of-day, user's
7-day transaction count, historical chargeback rate on this card.
All five are populated by the request-enrichment service before the
model is called; verified via a replay of production traffic."

**Missing** example: "whatever the data warehouse has." — no feature
list, no inference-time availability guarantee.

#### 4. Metric and threshold

- What **offline metric** will you use? (AUC, PR-AUC, recall at
  fixed precision, ...) Why that metric for this decision?
- What **threshold** turns "better" into "ship-worthy"? E.g.
  "recall ≥ 0.6 at precision ≥ 0.9 on the Q4 2024 holdout."
- What **business metric** will the offline metric move, and by how
  much before anyone cares?

Reference: scikit-learn
[Model Evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
and
[Precision-Recall tutorial](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html).

**Complete** example: "Primary metric: recall at precision=0.9 on the
held-out Q4 2024 dataset, stratified by merchant category. Ship
threshold: recall ≥ 0.6. Expected downstream effect: 20% reduction in
chargeback losses with no net increase in false-decline rate."

**Missing** example: "AUC should be high." — no threshold, no
decision-aware metric, no business tie-in.

#### 5. Baseline

- What is the **best non-ML answer** today? (Hand-written rules,
  always-predict-majority, last-value-carried-forward, etc.)
- By what margin must the ML answer beat it to justify the operational
  cost?

**Complete** example: "Today's rule engine flags any transaction with
amount > $5k from a merchant with historical chargeback rate > 3%.
That rule has recall 0.42 at precision 0.9. ML must match precision
and lift recall by ≥ 10 absolute points to justify the serving
infrastructure."

**Missing** example: "ML will be much better than the current system."
— no numbers, no mechanism.

#### 6. Risks and harms

Map the model's possible failure modes onto NIST AI RMF categories
([NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework)):

- **Valid and Reliable**: what does degraded accuracy cost?
- **Safe**: can the output cause physical or financial harm?
- **Secure and Resilient**: can the model be gamed? (Adversarial ML
  context from [MITRE ATLAS](https://atlas.mitre.org/) and
  [OWASP ML Top 10](https://owasp.org/www-project-machine-learning-security-top-10/)
  applies here.)
- **Accountable and Transparent**: who owns a wrong decision?
- **Explainable and Interpretable**: does the user get a reason?
- **Privacy-Enhanced**: what PII flows in or out?
- **Fair**: what population slices get systematically worse decisions?

**Complete** example: Named failure modes per category; concrete
mitigations for the top two (e.g. "false declines on new-customer
cohort — mitigated by routing ambiguous decisions to a reviewer").

**Missing** example: "We'll monitor for drift." — not a harm analysis.

#### 7. Feedback loop

- How is **ground truth collected** after the model goes live?
- What is the **delay** between decision and label?
- Is there **feedback-induced bias** (e.g. the model's own decisions
  censor the labels)?

**Complete** example: "Chargeback claims surface 1–90 days after the
transaction. For auto-declined transactions the label never arrives
(the transaction didn't happen); we mitigate by sampling 1% of
proposed declines as uncensored holdouts, approved despite the model.
Documented risk, signed off by Fraud Ops."

**Missing** example: "We'll retrain monthly on new data." — no
label-collection mechanism, no acknowledgement of censoring.

### Part B — worked example: fraud triage

A payments team proposes an ML model to replace their hand-written
fraud rules. Applying the rubric:

| # | Question | Score | Notes |
| --- | --- | --- | --- |
| 1 | Decision | Complete | Score + thresholded routing to approve / reviewer / decline, with a logged decision record. |
| 2 | Target | Complete | `is_chargeback_within_90d`; known delay and noise. |
| 3 | Inputs | **Partial** | Six features listed, but "customer_support_tickets_last_30d" includes tickets *created in response to* a disputed charge — leakage risk. Move to an upstream-only version or drop. |
| 4 | Metric | Complete | Recall-at-precision=0.9 with named holdout; business-metric tie-in. |
| 5 | Baseline | Complete | Existing rule engine with measured recall + precision. |
| 6 | Risks | Partial | Only "model drift" called out. Missing: false-decline bias on new-customer cohort (fairness), adversarial actors (security). Reviewer must push back. |
| 7 | Feedback loop | Complete | Chargeback delay acknowledged; counterfactual holdout sampling for auto-declines. |

**Overall**: Two "partial" findings. The team should fix question 3
(leakage) before any modelling work starts, because the leaking
feature will inflate offline metrics in a way that cannot be detected
in training. Question 6 can be resolved in parallel.

### Part C — short written analysis (template)

For each of the seven questions, a submission should include:

1. One-sentence restatement of the question in the project's domain.
2. The team's answer, in concrete nouns and numbers.
3. One sentence on how the reviewer verified the answer (replayed
   traffic, read code, interviewed the on-call, etc.).

A pattern a reviewer can call out: **"you answered #4 before you
answered #1."** It usually means the team is picking a metric before
they have a decision, which is how projects end up over-fit to AUC and
under-fit to shipping anything.

## 3. Validation steps

This is a design artifact, so "validation" is a structured walkthrough,
not `pytest`.

1. **Readability test.** A reviewer unfamiliar with the project reads
   the submission end-to-end in under 15 minutes and can summarise
   what the model does, to whom, on what input, in two sentences.
2. **Leakage check.** For each feature in question 3, the reviewer
   writes "known at decision time? yes / no" next to the feature.
   Any "no" flips question 3 to "missing".
3. **Counterfactual-baseline check.** If you turned the model off
   tomorrow, could the team describe what happens next? If not,
   question 5 is incomplete.
4. **Harm category sweep.** Explicitly walk the NIST AI RMF
   categories list; a submission that skips a category gets
   "partial" on question 6.
5. **Red-team question.** "Which single feature or label definition,
   if wrong, invalidates the whole project?" — the team should be
   able to answer this in one sentence.

## 4. Rubric or review checklist

Scoring: each question scores 0 (missing) / 1 (partial) / 2 (complete)
for a total of 14 points. **Ship bar: 12/14 with no "missing" on
questions 1, 2, 3, or 6.** The four load-bearing questions cover
"what's the decision", "what are you predicting", "what features do
you really have", and "what harms are you accepting". A "missing"
score on any of those is a hard block regardless of total.

| # | Dimension | Looking for | Points |
| --- | --- | --- | --- |
| 1 | Decision | Specific action, threshold, consumer | 2 |
| 2 | Target | Operational definition, delay/noise characterised | 2 |
| 3 | Inputs | Inference-time list; explicit leakage sweep | 2 |
| 4 | Metric | Decision-aware metric with a ship threshold and a business tie-in | 2 |
| 5 | Baseline | Non-ML baseline with numbers; required margin stated | 2 |
| 6 | Risks | At least four NIST AI RMF categories walked; two with mitigations | 2 |
| 7 | Feedback | Ground-truth path, delay, and censoring acknowledged | 2 |

Binary reviewer checklist:

- [ ] A reader can state the decision in one sentence.
- [ ] Every feature in question 3 is verifiably available at inference time.
- [ ] A ship threshold is attached to the primary metric.
- [ ] The non-ML baseline has measured recall/precision (or equivalent).
- [ ] At least one harm per NIST RMF category is named.
- [ ] Feedback loop describes both label latency and censoring.

## 5. Common mistakes

1. **Picking the metric before the decision.** Leads to projects that
   ship AUC improvements no one can translate into business value.
   Rule of thumb: if you can't state what action changes when the
   metric moves 10%, the metric is wrong.
2. **Listing training-time features as inference-time features.**
   Especially common when the feature store is populated nightly;
   anything that wasn't written to the store *before* the decision
   timestamp is leakage.
3. **Skipping the non-ML baseline.** Leads to teams declaring victory
   because their model is 2% better than random. If the baseline is
   already at 90% precision, the ML model has to clear a very different
   bar than if the baseline is 55%.
4. **Framing risk as "we'll monitor for drift".** Drift monitoring is
   a mitigation, not a risk. The risk is "when the model is wrong,
   X suffers Y harm"; drift is one mechanism that makes it wrong.
5. **Ignoring feedback censoring.** Auto-declined transactions never
   get labelled — the label distribution the model sees in retraining
   is biased toward the examples it was unsure about. The rubric
   requires the team to call this out.
6. **Assuming adversarial behaviour is out of scope.** For any
   decision with a financial or access incentive, adversarial drift
   is in scope by default; see
   [MITRE ATLAS](https://atlas.mitre.org/) for the catalogue of
   observed tactics and
   [OWASP ML Top 10](https://owasp.org/www-project-machine-learning-security-top-10/)
   for a developer-focused view.
7. **Using "explainable" as a substitute for "right".** An interpretable
   wrong decision is still a wrong decision. Question 6's
   "Explainable and Interpretable" row asks whether the *user* gets a
   reason, not whether the ML team can produce one in the modelling
   environment.

## 6. References

Local exercise context:

- Learning exercise —
  <https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-04-problem-framing-rubric.md>

Official standards and projects:

- NIST AI Risk Management Framework —
  <https://www.nist.gov/itl/ai-risk-management-framework>
- MITRE ATLAS (adversary tactics for ML systems) —
  <https://atlas.mitre.org/>
- OWASP Machine Learning Security Top 10 —
  <https://owasp.org/www-project-machine-learning-security-top-10/>

Project documentation (evaluation metrics):

- scikit-learn Model Evaluation guide —
  <https://scikit-learn.org/stable/modules/model_evaluation.html>
- scikit-learn Precision-Recall example —
  <https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html>
