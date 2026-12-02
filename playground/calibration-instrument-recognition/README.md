# Calibration of Our Own Instrument Classifier

Day182 of the "surgeon learning surgical video AI" series.

## Why

Day181 read Guo et al. 2017, *On Calibration of Modern Neural Networks*
(ICML 2017, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)).
A model is calibrated if, among predictions made with confidence p, a
fraction p are correct. Guo found that modern networks are accurate but
overconfident, and that dividing the logits by one number (temperature
scaling, fitted on held-out data) fixes most of it without changing
accuracy.

This matters for the CVS discussion of Day171-177. There the owner
proposed that an AI whose confidence reaches nearly 100% has confirmed
CVS, and on Day181 added: if confidence is calibrated, 90% means wrong
once in ten, which is far too often when bile duct injury occurs in under
1% of cases, so only confidence above 99% would justify moving on. That
only works if "99%" really means 99%. Today checks whether that holds for
a model we trained ourselves.

## Setup

- **Model**: the Day38 instrument classifier (ResNet18, ImageNet weights,
  `layer4` + final layer fine-tuned on CholecT50, class-weighted loss,
  macro F1 0.512). The checkpoint is only loaded; nothing is retrained.
- **Task**: multi-label (several instruments at once), so each
  (frame, instrument) pair is one binary prediction p = P(present). This
  is the binary case in Guo Section 4.1.
- **Data**: only 10 CholecT50 videos are available locally. Day38 trained
  on 8 of them; the other 2 (VID05, 2,345 frames; VID12, 1,091 frames)
  were never seen in training. Calibration must be fitted on data the
  model did not train on, so we use a 2-fold swap: fit on one of these
  videos, evaluate on the other, then swap.
- **Methods** (all fitted by minimizing NLL on the calibration video):
  - *uncalibrated*: p = sigmoid(z)
  - *temperature*: p = sigmoid(z / T), one T for all instruments (Guo)
  - *Platt per instrument*: p = sigmoid(a·z + b), separate a, b for each
    instrument
- **Metrics**: ECE with 15 equal-width bins (as in Guo Table 1), NLL,
  macro F1 at threshold 0.5, and, closest to the clinical question:
  among predictions with p ≥ 0.90 and p ≥ 0.99, how many there are and
  what fraction are actually present.

**Expectation stated before running.** Day38's class weighting
(`pos_weight` = negatives / positives) pushes logits *up* for rare
instruments, i.e. it shifts them. Temperature scaling can only stretch or
shrink logits around 0, not shift them, while Platt scaling can. So we
expected temperature scaling to help less than in Guo, and Platt to help
more.

## Results

Calibrated on VID05, evaluated on VID12 (T = 2.52):

| Method | ECE | NLL | Macro F1 | n (p ≥ 0.90) | present | n (p ≥ 0.99) | present |
|---|---:|---:|---:|---:|---:|---:|---:|
| uncalibrated | 0.043 | 0.303 | 0.412 | 1,404 | 92.4% | 1,181 | 95.3% |
| temperature | 0.026 | 0.175 | 0.412 | 1,078 | 96.5% | 368 | 99.5% |
| Platt per instrument | 0.023 | 0.180 | 0.312 | 953 | 96.7% | 402 | 98.3% |

Calibrated on VID12, evaluated on VID05 (T = 2.93):

| Method | ECE | NLL | Macro F1 | n (p ≥ 0.90) | present | n (p ≥ 0.99) | present |
|---|---:|---:|---:|---:|---:|---:|---:|
| uncalibrated | 0.051 | 0.302 | 0.506 | 2,371 | 88.1% | 1,804 | 94.3% |
| temperature | 0.054 | 0.220 | 0.506 | 1,406 | 97.3% | 503 | 98.8% |
| Platt per instrument | 0.043 | 0.305 | 0.451 | 1,561 | 95.5% | 774 | 99.0% |

![Reliability diagrams](outputs/day182_reliability.png)

Numbers above each bar are the number of predictions in that bin (Guo
notes the diagram alone hides this).

What the numbers show:

1. **The uncalibrated model is overconfident, as in Guo.** Every
   reliability diagram bar lies below the diagonal, and the fitted
   temperature is above 1 in both folds (2.5 and 2.9). Most concretely:
   when the model says p ≥ 0.99, the instrument is absent in 4.7% and
   5.7% of those predictions, roughly five times more often than "99%"
   promises.
2. **Temperature scaling makes "99%" nearly honest, but the model says
   it far less often.** Among p ≥ 0.99 predictions, the fraction present
   rises to 99.5% and 98.8%, but their number falls from 1,181 to 368
   and from 1,804 to 503 (to about 30%). Accuracy and F1 are unchanged,
   as Guo says.
3. **The pooled ECE barely moves, and in fold 2 it gets slightly worse
   (0.051 to 0.054)**, even though the high-confidence predictions became
   much more honest. Most predictions are easy "absent" cases near p = 0
   (4,769 and 5,966 of them in the lowest bin of the uncalibrated
   diagrams), and they dominate the average. A small ECE did not mean the
   high-confidence region was trustworthy.
4. **Temperature does not fix the shift.** After temperature scaling the
   middle bins still lie below the diagonal (clearest in fold 2): the
   model still overestimates presence there. Platt's fitted offsets b are
   negative for almost every instrument, consistent with the
   class-weighting shift expected above.
5. **Per-instrument Platt did not reliably do better, and broke on rare
   instruments.** It changes the threshold, so F1 dropped (0.412 to 0.312,
   0.506 to 0.451). VID12 has 0 irrigator frames, so Platt fitted on VID12
   learned b = −17 for irrigator, i.e. "never present"; VID05 has 106
   irrigator frames. Per-instrument ECE for scissors and clipper (only 29 and
   48 positive frames in VID12, the calibration video of fold 2) got worse
   in fold 2 (0.04 to 0.11). With one video of calibration data, more parameters
   overfit, which is Guo's argument for using few of them.
6. **The two folds differ.** The same method gives different T, different
   ECE changes and different high-confidence rates depending on which
   video was used to calibrate. Two videos, each from one surgery, are
   too few to say how well a fitted calibration transfers to the next
   patient.

## Interpretation

Discussed with the owner (a gastrointestinal surgeon) after the run.

**1. An honest model is sure less often. Whether that is acceptable
depends on the task.**
Without calibration, "99%" was wrong about 1 in 20 times. With
temperature scaling it was wrong close to 1 in 100 times, but the model
reached that confidence for only about 30% as many predictions. This
echoes Xiang 2026 (Day174), where fewer false CVS confirmations cost
timely confirmation (35% down to 10%).

The owner's view separates two uses:

- *A safety judgement such as CVS*, made when the surgeon pauses
  (the owner's Day174 idea of judging only when the hands stop): a model
  that says "yes" only when it is truly sure is preferable to one that is
  confidently wrong. A long silence is acceptable here. It also fits the
  concern about alarm fatigue in Arboit 2026.
- *Continuous, real-time recognition such as instrument presence*: a
  model that is silent 70% of the time would not be useful.

So the confidence level needed is not one universal number. It follows
from what a wrong answer costs in that task. The 99% of Day181 came from
the CVS setting, where the comparison is with bile duct injury in under
1% of cases. It should not be carried over to every task.

**2. Calibration did not transfer between two surgeries. Some things must
be adjusted locally; some must not.**
Guo assumes validation and test data come from the same distribution.
Two operations, possibly by different surgeons, are already not that:
the temperature fitted on one video gave different results on the other.
The owner's view: different surgeons, hospitals, instruments and habits
make local adjustment unavoidable. On Day177 the owner proposed
per-facility fine-tuning, and Claude Code warned it could loosen the
safety standard. Today's result suggests a way to separate the two:

- *Not adjustable*: the standard itself (for CVS, the required
  confidence, such as above 99%).
- *Adjustable locally*: the calibration that makes a site's numbers mean
  what they say, refitted on that site's own data.

Exactly which parts belong to which side is not settled here. The owner
considers working this out an open problem that has to be thought
through before any clinical use.

**3. CVS is very likely harder. This is a guess, not tested here.**
Instrument presence has nearly objective labels, and still the
uncalibrated "99%" was wrong about five times more often than promised.
CVS labels split even among experts (SAGES CVS Challenge; Xiang 2026),
and calibration can only be as good as the labels it is fitted to. We
therefore *guess* that miscalibration and its site-to-site variation
would be at least as large for CVS. This was not measured. As with point
2, the owner sees this as something to be agreed on site, within a
minimum standard that is set in advance and not negotiated.

**Also:** checking calibration where a surgeon would act (p ≥ 0.99) told
us more than the average (ECE), which barely moved.

**Limits of this check:** instrument presence, not CVS; a classifier
trained with class weighting, which Guo's models were not; only 2
held-out videos; consecutive frames within a video are strongly
correlated, so "1,181 predictions" is far fewer independent
observations; labels are CholecT50's single annotation per frame.

## Files

- `day182_calibration.py` -- loads the Day38 checkpoint, computes logits
  on the two held-out videos (cached), fits temperature and per-instrument
  Platt scaling, writes the tables and the figure.
- `outputs/test_logits.npz` -- cached logits (re-running the analysis does
  not need the GPU or the images).
- `outputs/day182_results.json` -- all metrics, T, and Platt a, b per fold.
- `outputs/day182_reliability.png` -- reliability diagrams.
- `outputs/run_log.txt` -- console output of the run.

## References

- Guo, Pleiss, Sun, Weinberger. On Calibration of Modern Neural Networks.
  ICML 2017. https://arxiv.org/abs/1706.04599 (reference implementation:
  https://github.com/gpleiss/temperature_scaling)
- Platt. Probabilistic outputs for support vector machines. 1999.
- Xiang et al. When accuracy hides risk: risk-controlled confirmation of
  the critical view of safety. arXiv 2026 (Day174).
- Arboit et al. Optimizing human-machine interface for real-time AI
  support in the operating room: the CVS Copilot. 2026 (alarm fatigue).
- Alapatt et al. The SAGES Critical View of Safety Challenge. 2025
  (expert disagreement on CVS labels).
- Day38 of this repository (`day38_finetuned_instrument_verb_conditioning/`)
  for the classifier.
