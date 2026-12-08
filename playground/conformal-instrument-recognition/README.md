# Conformal Prediction on Our Own Instrument Classifier

Day186 of the "surgeon learning surgical video AI" series. Day188 (holding
back by the cost of each error, same model) is added at the end:
[Day188](#day188-answer-or-hold-back-by-the-cost-of-each-error).

## Why

Day184-185 read Angelopoulos & Bates, *A Gentle Introduction to Conformal
Prediction and Distribution-Free Uncertainty Quantification*
([arXiv:2107.07511](https://arxiv.org/abs/2107.07511)). Conformal
prediction does not make the model output one answer with a confidence. It
outputs a *set* of answers, and promises that the true answer is inside the
set with probability at least 1 − α (e.g. 90%). The promise needs no
assumption about the model, only that the calibration data and the new data
are **exchangeable** (roughly: drawn the same way).

**What "the promise" means in this README.** Over many new cases, the
fraction whose correct answer is inside the output set is at least 90% (or
99%). It is *not* a statement that the AI is confident, and *not* that each
single answer is right: an output of "present or absent" always counts as
containing the correct answer. "The promise holds" means this fraction
reached the target; "it fails" means it fell short.

Day182 found that our instrument classifier is overconfident and that
temperature scaling fixed it only partly, and differently depending on which
video it was fitted on. Today asks three questions about the same model:

1. Does the 90% / 99% promise hold when we calibrate on one operation and
   use the model on another?
2. Does a promise about *all* answers on average also protect the answers
   that matter, such as "this instrument is present"?
3. What does conformal prediction add over Day182's rule "commit only when
   the calibrated probability is high"?

## Setup

- **Model and data**: identical to Day182. The Day38 classifier (ResNet18,
  CholecT50, 6 instruments), and its logits on the two videos it never saw in
  training (VID05, 2,345 frames; VID12, 1,091 frames), loaded from
  `../calibration-instrument-recognition/outputs/test_logits.npz`. No
  network is run today.
- **One binary question per (frame, instrument)**: "is it present?". A
  prediction set is then one of `{present}`, `{absent}` (the model commits),
  `{present, absent}` (either is possible), or `{}` (neither answer passes the
  threshold, see below). This is the same shape as CVS achieved / not
  achieved in the Day184-185 discussion.
- **Score** (paper Section 1): s = 1 − (probability the model gave the true
  answer), using the **raw, uncalibrated** sigmoid output. Conformal
  prediction is supposed to work even for a miscalibrated model.
- **Threshold**: q̂ = the ⌈(n+1)(1−α)⌉-th smallest calibration score. An
  answer enters the set if its score is ≤ q̂, i.e. "present" if p ≥ 1 − q̂,
  "absent" if p ≤ q̂.
- **Three variants**:
  - *pooled*: one q̂ for all instruments (Section 1).
  - *pooled per instrument*: one q̂ per instrument (instrument as group,
    known at test time; Section 4.1).
  - *class-conditional per instrument*: per instrument, separate q̂ for
    present and absent pairs (Section 4.2), so the promise should hold
    separately when the instrument is present.
- **Coverage** = fraction of evaluation pairs whose true answer is in the
  set. We report it overall and separately for present and absent pairs.
- **Four experiments**:
  1. *Cross-video*: calibrate on one video, evaluate on the other, then swap
     (as in Day182).
  2. *Within-video, random split*: random half of one video's frames to
     calibrate, the other half to evaluate, repeated 200 times. The closest
     to exchangeable we can get.
  3. *Within-video, temporal split*: first half of the operation to
     calibrate, second half to evaluate. Same patient, but different phases.
  4. *Conformal vs the temperature rule*: let the Day182 temperature-scaled
     model commit on exactly as many pairs as pooled conformal (α = 0.1)
     does, by taking its most confident pairs, and compare errors.

## Results

### 1. Within one video, the promise holds almost exactly

Random half/half split, 200 repetitions, pooled per instrument:

| Video | α | Coverage, mean [5–95%] | Coverage when present, mean |
|---|---:|---:|---:|
| VID05 | 0.10 | 0.900 [0.890–0.909] | 0.855 |
| VID05 | 0.01 | 0.990 [0.988–0.993] | 0.973 |
| VID12 | 0.10 | 0.901 [0.885–0.914] | 0.883 |
| VID12 | 0.01 | 0.991 [0.987–0.995] | 0.981 |

Exactly as the paper says: when calibration and new data are drawn the same
way, overall coverage lands on 90% and 99%, even with an overconfident
model. But already here, coverage *when the instrument is present* is below
target (0.855, 0.883 at α = 0.1). The promise is about the average of all
pairs, most of which are easy "absent" pairs.

### 2. Across operations, and even across phases, it does not hold

| Setting | α | Overall coverage | When present | When absent |
|---|---:|---:|---:|---:|
| Cross-video VID05 → VID12, pooled | 0.10 | 0.933 | 0.880 | 0.949 |
| Cross-video VID12 → VID05, pooled | 0.10 | **0.827** | **0.724** | 0.853 |
| Cross-video VID12 → VID05, per instrument | 0.10 | **0.765** | 0.791 | 0.759 |
| Temporal split VID05 (1st → 2nd half) | 0.10 | **0.847** | **0.750** | 0.864 |
| Temporal split VID12 (1st → 2nd half) | 0.10 | **0.864** | 0.800 | 0.883 |
| Cross-video VID05 → VID12, pooled | 0.01 | 0.982 | 0.942 | 0.994 |
| Cross-video VID12 → VID05, pooled | 0.01 | 0.994 | 0.972 | 0.999 |
| Temporal split VID05 | 0.01 | **0.952** | **0.819** | 0.974 |

- One direction of the cross-video swap over-covers (0.933), the other
  falls well short (0.827, and 0.765 when calibrated per instrument). The
  promise is not "about 90%, a bit more or less"; it simply is not given when
  exchangeability is broken.
- **Even within the same operation**, calibrating on the first half and using
  the second half missed the target (0.847, 0.864). Instruments differ by
  phase: in both videos, bipolar, scissors and (in VID05) irrigator appear
  **only in the second half** (0 present frames in the first half), so the
  calibration half never saw them present. The two halves are not drawn the
  same way.

### 3. The average hides instruments the promise does not protect

Cross-video VID05 → VID12, α = 0.1, pooled: overall coverage **0.933**
(above target), but per instrument, coverage when the instrument is present:

| grasper | bipolar | hook | scissors | clipper | irrigator |
|---:|---:|---:|---:|---:|---:|
| 0.96 | 0.51 | 0.94 | **0.00** | **0.04** | (none present) |

When scissors or clipper were present, the set almost never contained
"present": the model confidently answered `{absent}`. These are the rare
instruments (29 and 48 present frames in VID12), and they vanish into an
average dominated by thousands of easy absent pairs. This is the same
pattern as Day182, where the average ECE barely moved while the
high-confidence region changed a lot.

![Coverage per instrument](outputs/day186_coverage.png)

### 4. Class-conditional calibration helps only where there is enough data

Calibrating present and absent pairs separately (Section 4.2):

- VID05 → VID12, α = 0.1: coverage when present rose from 0.88 to **0.93**
  overall, and for bipolar from 0.41 to 1.00. The price: the model committed
  to a single answer on 81.5% of pairs instead of 96.4%, i.e. it said "could
  be either" much more often.
- VID12 → VID05: it **failed**. VID12 has 29 scissors frames, 48 clipper
  frames and **0 irrigator frames**. With so few (or no) present examples, the
  present threshold becomes "always include present" (q̂ = 1.0, or infinite
  for irrigator, as the formula requires). Then whenever "absent" did not
  pass its own threshold, the set was `{present}`, and in VID05 those
  instruments are mostly absent. Accuracy of the committed answers dropped to
  **0.67** (pooled: 0.96).
- This is the paper's Section 4.1 warning in practice: each group needs
  enough calibration examples. A per-group promise is only as good as the
  smallest group.

### 5. Empty sets appear at α = 0.1

With α = 0.1 the fitted q̂ was below 0.5 (0.29 and 0.054 in the two pooled
folds). Then a pair with p between q̂ and 1 − q̂ gets the empty set: neither
answer is good enough. In VID12 → VID05 that was 14% of all pairs. An empty
set always counts as a miss. In practice it means the same as
`{present, absent}`: "do not commit". At α = 0.01, q̂ was above 0.5, and the
uncertain pairs got `{present, absent}` instead (no empty sets).

### 6. Pooled conformal commits on exactly the same pairs as the temperature rule

| Fold | Committed pairs | Errors, conformal | Errors, temperature rule | Same pairs |
|---|---:|---:|---:|---:|
| VID05 → VID12 | 6,402 / 6,546 | 296 | 296 | 6,402 / 6,402 |
| VID12 → VID05 | 12,075 / 14,070 | 434 | 434 | 12,075 / 12,075 |

Not a coincidence. For a binary question with this score, conformal commits
when p is far enough from 0.5 in either direction, and temperature scaling
does not change the order of how far each p is from 0.5. So both rank the
pairs identically, and with the same number of commits they pick the same
pairs. **Conformal prediction did not make the model better at telling
easy from hard cases.** What it adds is *how* the cut-off is chosen: from a
target miss rate α, with a promise attached, instead of from a probability
we have to trust. The ranking itself comes from the model.

## Interpretation

Discussed with the owner (a gastrointestinal surgeon) after the run.

**1. Calibration cases must be collected the same way the model will be
used. For CVS, that argues for a model built only for CVS.**
The promise failed not only between two operations but between the first
and second half of the same one, because the instruments seen differ by
phase. The owner's view: a CVS model should be calibrated on images from
around the moment CVS is judged, and a general intra-operative model and a
CVS-specific model should be thought of separately. Claude Code's addition:
the images should be chosen by a fixed rule (for example, every case's frames
in the minute before the first clip), not hand-picked as "typical" or
"difficult" cases, since choosing by hand is itself a different way of
drawing the data (Day184). Narrowing to one moment of the operation does not
remove the differences between surgeons and hospitals; that remains the open
problem of Day185.

**2. Fixing the miss rate first and letting the model answer "either" when
unsure is acceptable, but how surgeons will use "either" is unknown.**
The owner considers the choice between such models partly a matter of
preference, and finds this design reasonable: the target (for example 90%)
is fixed in advance, and when the model is unsure it outputs "achieved or
not achieved" rather than a confident wrong answer. How a surgeon would
actually act on that output was not tested.

Claude Code's additions, to keep two points from being lost:

- *The target and who it protects are set by the cost of errors, not by
  taste.* Day182 concluded that the confidence needed follows from what a
  wrong answer costs. The same applies here to α, and to whether the promise
  should hold separately when CVS is *not* achieved (class-conditional,
  Result 4): a missed "not achieved" is the case that leads to bile duct
  injury.
- *Coverage alone can always be met by answering "either".* Result 6 shows
  conformal prediction does not improve the model's ability to separate easy
  from hard cases; it only places the line. So any report should give, next
  to coverage, how often the model commits to one answer and how often those
  answers are right (as in Results 4 and 6). A model that reaches 90% mostly
  by saying "either" is not useful in the operating room.

**Also:** as on Day182, the average hid the rare instruments (Result 3). A
promise about all cases together said nothing about scissors or clipper.

## Limits of this check

- Instrument presence, not CVS.
- Only 2 held-out videos; the cross-video results are two data points.
- Consecutive frames are nearly identical, so the number of independent
  observations is far smaller than the 2,345 / 1,091 frames. The random
  within-video split puts near-duplicate frames on both sides, which makes it
  the most favourable possible case for exchangeability.
- One score function (1 − probability of the true answer). The paper also
  describes adaptive scores (APS); for a binary question they make little
  difference.
- Labels are CholecT50's single annotation per frame.

## Files

- `day186_conformal.py`: all four experiments and the figure (numpy only;
  reads Day182's cached logits and the CholecT50 labels).
- `outputs/day186_results.json`: every number above, with thresholds per
  instrument.
- `outputs/day186_coverage.png`: coverage when present / absent per
  instrument, cross-video, α = 0.1.
- `outputs/run_log.txt`: console output of the run.

## References

- Angelopoulos & Bates. A Gentle Introduction to Conformal Prediction and
  Distribution-Free Uncertainty Quantification. arXiv:2107.07511 (Day184-185).
- Vovk. Conditional validity of inductive conformal predictors. 2012
  (group- and class-conditional coverage, Sections 4.1-4.2 of the above).
- Guo et al. On Calibration of Modern Neural Networks. ICML 2017
  (Day181-182, temperature scaling).
- Day182: `../calibration-instrument-recognition/` (same model, same logits).

---

# Day188: answer or hold back by the cost of each error

## Why

Day187 read Kompa, Snoek & Beam, *Second opinion needed: communicating
uncertainty in medical machine learning*, npj Digital Medicine 2021
([doi:10.1038/s41746-020-00367-3](https://doi.org/10.1038/s41746-020-00367-3)).
Its eq. 6 scores a model that may hold back: a correct answer costs 0,
holding back costs α, a wrong answer costs 1. The owner's point was that for
CVS the two wrong answers are not equally bad: a false "achieved" is far
worse than a false "not achieved" (the surgeon can keep dissecting, or bail
out if CVS never comes).

Today gives the two errors different costs and lets the Day182 classifier
choose, for every (frame, instrument) pair, between **say "present"**,
**say "absent"** and **hold back**. "Present" stands in for "CVS achieved".

## Setup

**Scoring as penalty points.** Every answer the model gives is scored, and
the model tries to lose as few points as possible:

| what happens | penalty |
|---|---|
| the answer is right | 0 |
| the model holds back ("not sure yet") | 1 |
| it says "absent", but the instrument is there | 2 (twice as bad as holding back) |
| it says "present", but the instrument is not there | **c** |

c is how much worse a false "present" (= false "CVS achieved") is than
holding back. We try c = 2, 10 and 100. c = 100 means "a false 'achieved' is
100 times worse than saying 'not sure yet'". These numbers are our own
assumptions, chosen to make the asymmetry visible; they are not clinical
estimates.

**How the model chooses.** For each frame and instrument, the model has a
probability p that the instrument is present. It works out the penalty it
should expect from each of the three choices and picks the smallest:

- say "present": it is wrong with probability 1 − p, so expect (1 − p) × c
- say "absent": it is wrong with probability p, so expect p × 2
- hold back: always 1

Example, c = 100 and p = 0.95: saying "present" expects 0.05 × 100 = 5
points, holding back costs 1, saying "absent" expects 0.95 × 2 = 1.9. The
model holds back. Only when p is above 0.99 does "present" become the
cheapest choice (0.01 × 100 = 1).

In general: "absent" whenever p ≤ 0.5; "present" only when p > 1 − 1/c,
i.e. above 0.5, 0.9 and **0.99** for c = 2, 10, 100; hold back in between.
(c = 100 is the Day187 calculation.)

This rule trusts p. We run it on

- **raw p**: the sigmoid output (overconfident, Day182);
- **temperature p**: temperature fitted on the calibration video (Day182);
- **oracle temperature p**: temperature fitted on the evaluation video's own
  labels. Not usable in practice; it shows the best this rule could do with
  this model;
- **conformal (Day186)**: pooled, α = 0.1, raw p. One answer in the set →
  say it; {present, absent} or {} → hold back. This does not look at the
  costs at all, so it is shown only as a reference.

Cross-video (calibrate on one operation, evaluate on the other) and
within-video random halves (50 repetitions). Same cached logits as Day182/186.

## Results

### 1. With raw p, the 99% rule does not do what it says

The rule also gives the number of false "present" answers the model itself
expects: the sum of (1 − p) over the pairs where it said "present".

| c = 100, cross-video | false "present": actual | model expected | held back | cost per pair |
|---|---|---|---|---|
| VID05→VID12, raw p | 55 | 1.1 | 6.0% | 0.949 |
| VID05→VID12, temperature p | **2** | 1.5 | 18.5% | 0.264 |
| VID12→VID05, raw p | 103 | 2.1 | 8.5% | 0.874 |
| VID12→VID05, temperature p | **6** | 1.6 | 17.7% | 0.277 |

With raw p, the model expected about 1–2 false "present" answers and made
55–103. With temperature p the count dropped to 2 and 6, close to the
oracle (1 and 7). The rule is only as good as the probability it is fed:
the overconfidence measured on Day182 turns directly into dangerous errors.
Even with temperature p, VID12→VID05 made about 4 times the expected count.

### 2. The price: "present" is confirmed less often

Fraction of truly present pairs that were answered "present" (temperature p):

| c | VID05→VID12 | VID12→VID05 |
|---|---|---|
| 2 | 0.897 | 0.854 |
| 10 | 0.680 | 0.495 |
| 100 | **0.239** | **0.180** |

At c = 100 the model says "present" for only about 1 in 4–5 pairs where the
instrument really is there; the rest are held back (or called absent). For
CVS this would mean: "achieved" is rarely shown, and "not sure yet" is shown
for most of the time CVS is actually achieved.

### 3. False "absent" answers do not move

Because a false "absent" costs only 2, the rule says "absent" for every
p ≤ 0.5, whatever c is. The false "absent" count stays at 158 (VID12) and
403 (VID05) in every row. In VID12, 121 of the 158 are the rare instruments
(scissors 29/29 present frames missed, clipper 46/48, bipolar 46/100); in
VID05, 210 of the 403 are (bipolar 75/98, scissors 27/35, clipper 29/103,
irrigator 79/106), and grasper adds 125 (of 1,489). For these instruments
the model mostly answers "absent" with confidence, so no cost setting on the
"present" side can reach them (Day186 Result 3 showed the same).
This is the cost setting working as designed, not a fix: if a false
"not achieved" were costlier, holding back would also appear below 0.5.

### 4. Conformal does not respond to the costs

The conformal rule makes the same decisions for every c, so its cost grows
with c: at c = 100 it is 2.4 and 1.7 per pair, worse than always saying
"absent" (0.47 / 0.39). This is not a flaw of conformal prediction: its α
was chosen without the costs. To use it for asymmetric errors, the α for the
"present" side would have to be set from the cost (class-conditional
calibration, Day186 Result 4), which we did not do today.

### 5. Within one video the picture is the same

Within-video random halves (mean of 50) give the same pattern: at c = 100,
false "present" 52.8 (raw) vs 3.8 (temperature) in VID05, 27.3 vs 0.7 in
VID12, with temperature p matching the oracle almost exactly. So the
problem with raw p is the model's overconfidence itself, not only the
change of operation.

## Interpretation

Discussed with the owner. Points marked *(Claude)* are Claude's additions.

**1. How much holding back is acceptable depends on the task, so the costs
must be set per task.** For instrument detection, holding back on about 80%
of the frames where the instrument is present would make the model useless,
and a false "present" is not dangerous enough to justify c = 100 in the
first place. For a CVS judgement, the owner's view is that this level of
holding back can be acceptable: "not sure yet" only means looking a little
longer or dissecting further, and if CVS never comes, switching to a bail-out
procedure. What is unacceptable is a false "achieved". The instrument task
here only shows the *mechanism*; the cost values, and how much holding back
is tolerable, have to come from the clinical task.

*(Claude)* The 18-24% figure itself does not carry over to a CVS model. How
much a model must hold back depends on how well it separates the two answers
for that task; a CVS model could hold back much more or much less.

**2. A cost-based rule is only usable after its probabilities have been
checked.** The rule is written in terms of p, and with uncorrected p it
expected 1-2 false "present" answers and made 55-103 (Result 1). So before a
cost-based display is used, calibration has to be checked on data collected
the same way as where the model will be used (the Day182 check, and the
Day186 lesson that the promise holds only when data are drawn the same way).
This is the condition Kompa et al. (Day187) leave implicit: their eq. 6 is
only as good as the probabilities it is given. The owner agrees.

**3.** *(Claude)* **Costs cannot reach what the model is confidently wrong
about.** The missed rare instruments (Result 3) are answered "absent" with
p ≤ 0.5; no setting of c changes them. For a CVS model, the equivalent would
be confidently wrong "not achieved" in unusual anatomy. That has to be
addressed with data and the model itself (Day186: calibrate a CVS model on
frames around the CVS moment), not with the decision rule.

## Limits of this check

- Instrument presence, not CVS; the costs are invented to make the
  asymmetry visible, not estimated from clinical outcomes.
- One frame at a time. A real CVS display would see a run of frames, and
  "held back for a while, then achieved" is not modelled.
- Two held-out videos; consecutive frames are nearly identical, so counts
  like "2 vs 6 false present" rest on few independent events.
- One cost per error type for all instruments.

## Files (Day188)

- `day188_cost_abstention.py`: all policies, both experiments and the figure.
- `outputs/day188_results.json`: every number above.
- `outputs/day188_cost.png`: false "present" (actual vs expected) and cost
  per pair as c grows, cross-video.
- `outputs/day188_run_log.txt`: console output.

## References (Day188)

- Kompa, Snoek & Beam. Second opinion needed: communicating uncertainty in
  medical machine learning. npj Digit Med 4, 4 (2021) (Day187, eq. 6).
- Guo et al. On Calibration of Modern Neural Networks. ICML 2017
  (temperature scaling, Day181-182).
- Angelopoulos & Bates. arXiv:2107.07511 (Day184-186).
