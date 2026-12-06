"""Day186: split conformal prediction on our own instrument classifier.

Day184-185 read Angelopoulos & Bates, "A Gentle Introduction to Conformal
Prediction and Distribution-Free Uncertainty Quantification"
(arXiv:2107.07511). Today applies its basic recipe (Section 1) and the
class-conditional variant (Section 4.2) to the Day38 instrument classifier,
whose calibration we checked on Day182.

Nothing is trained or recomputed with the network: we reuse the logits that
Day182 cached for the two videos the classifier never saw in training
(VID05, VID12). Labels are read from CholecT50 exactly as on Day182.

Setting. The task is multi-label, so each (frame, instrument) pair is one
binary question "is this instrument present?". For a binary question a
conformal prediction set is one of four sets:
    {present}, {absent}  -> the model commits to one answer
    {present, absent}    -> the model says "could be either"
    {}                   -> no answer passes the threshold (possible when
                            the threshold is strict, see README)
This is the same shape as the CVS achieved / not achieved discussion of
Day184-185.

Score (Angelopoulos Section 1): s = 1 - (model's probability of the true
answer). Probabilities are the RAW sigmoid outputs, not temperature-scaled:
conformal prediction is supposed to give its guarantee even for a
miscalibrated model, and Day182 showed this one is overconfident.
"""

import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------
# Settings
# ----------------------------------------

DATASET_ROOT = Path("/Users/katsutoshimakino/Datasets/CholecT50/CholecT50")
LABELS_DIR = DATASET_ROOT / "labels"
NUM_INSTRUMENTS = 6

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
LOGITS_CACHE = (HERE.parent / "calibration-instrument-recognition"
                / "outputs" / "test_logits.npz")
TEST_VIDEOS = ["VID05", "VID12"]  # Day38 held-out videos (see Day182)

ALPHAS = [0.10, 0.01]      # target miss rates: 90% and 99% coverage
NUM_RANDOM_SPLITS = 200    # repetitions of the within-video random split
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ----------------------------------------
# Data: cached logits (Day182) + labels (same parsing as Day182)
# ----------------------------------------

cache = np.load(LOGITS_CACHE)
logits, targets = {}, {}
instrument_names = None
for v in TEST_VIDEOS:
    with open(LABELS_DIR / f"{v}.json") as f:
        data = json.load(f)
    if instrument_names is None:
        instrument_names = [data["categories"]["instrument"][str(i)]
                            for i in range(NUM_INSTRUMENTS)]
    frames = sorted(int(k) for k in data["annotations"].keys())
    y = np.zeros((len(frames), NUM_INSTRUMENTS), dtype=np.int64)
    for row, frame in enumerate(frames):
        for triplet in data["annotations"][str(frame)]:
            if triplet[1] != -1:
                y[row, triplet[1]] = 1
    logits[v] = cache[f"{v}_logits"].astype(np.float64)
    targets[v] = y
    assert logits[v].shape == y.shape, (v, logits[v].shape, y.shape)
    print(f"{v}: {y.shape[0]} frames, positives per instrument "
          f"{dict(zip(instrument_names, y.sum(0).tolist()))}")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

# ----------------------------------------
# Split conformal prediction (Angelopoulos Section 1)
# ----------------------------------------


def conformal_quantile(scores, alpha):
    """q_hat = the ceil((n+1)(1-alpha))-th smallest calibration score.
    If that rank exceeds n there are too few calibration points for this
    alpha, and q_hat is infinite: every set contains every answer."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def true_class_score(p, y):
    """s = 1 - probability the model gave to the true answer."""
    return np.where(y == 1, 1.0 - p, p)


def prediction_sets(p, q_present, q_absent):
    """Include 'present' if its score 1-p <= q_present,
    include 'absent'  if its score p   <= q_absent.
    Returns two boolean arrays of the same shape as p."""
    return (1.0 - p) <= q_present, p <= q_absent


def calibrate(p_cal, y_cal, alpha, method):
    """Returns (q_present, q_absent) for one group of calibration pairs.
    pooled            : one threshold from all pairs (Section 1).
    class_conditional : separate thresholds from present pairs and from
                        absent pairs (Section 4.2), so that coverage holds
                        separately for each true answer."""
    s = true_class_score(p_cal, y_cal)
    if method == "pooled":
        q = conformal_quantile(s, alpha)
        return q, q
    if method == "class_conditional":
        return (conformal_quantile(s[y_cal == 1], alpha),
                conformal_quantile(s[y_cal == 0], alpha))
    raise ValueError(method)


def fit_thresholds(p_cal, y_cal, alpha, method, per_instrument):
    """Thresholds per instrument, shape (2, NUM_INSTRUMENTS).
    per_instrument=False: one set of thresholds shared by all instruments
    (all pairs pooled). True: each instrument calibrated on its own pairs
    (instrument = group, known at test time; Section 4.1)."""
    q = np.zeros((2, NUM_INSTRUMENTS))
    if per_instrument:
        for k in range(NUM_INSTRUMENTS):
            q[:, k] = calibrate(p_cal[:, k], y_cal[:, k], alpha, method)
    else:
        q[:, :] = np.array(calibrate(p_cal.ravel(), y_cal.ravel(), alpha,
                                     method))[:, None]
    return q


def evaluate_sets(p, y, q):
    """Coverage and set composition on the evaluation pairs."""
    has_present, has_absent = prediction_sets(p, q[0][None, :], q[1][None, :])
    covered = np.where(y == 1, has_present, has_absent)
    size = has_present.astype(int) + has_absent.astype(int)
    single = size == 1
    single_correct = single & covered
    out = {
        "coverage": float(covered.mean()),
        "coverage_if_present": float(covered[y == 1].mean()),
        "coverage_if_absent": float(covered[y == 0].mean()),
        "frac_single": float(single.mean()),
        "frac_both": float((size == 2).mean()),
        "frac_empty": float((size == 0).mean()),
        # among committed (single-answer) pairs, how often the answer is right
        "single_accuracy": (float(single_correct.sum() / single.sum())
                            if single.any() else None),
        # misses split by type: a present instrument answered {absent},
        # an absent one answered {present}, or an empty set
        "missed_present_as_absent": int(((y == 1) & single & has_absent).sum()),
        "missed_absent_as_present": int(((y == 0) & single & has_present).sum()),
        "missed_empty": int((size == 0).sum()),
        "n_pairs": int(y.size),
        "n_present": int((y == 1).sum()),
        "per_instrument": {},
    }
    for k, name in enumerate(instrument_names):
        yk = y[:, k]
        out["per_instrument"][name] = {
            "n_present": int(yk.sum()),
            "coverage_if_present": (float(covered[yk == 1, k].mean())
                                    if yk.sum() else None),
            "coverage_if_absent": float(covered[yk == 0, k].mean()),
            "frac_single": float(single[:, k].mean()),
        }
    return out


def q_to_list(q):
    return [[None if math.isinf(v) else round(float(v), 5) for v in row]
            for row in q]

# ----------------------------------------
# Experiment 1: cross-video (calibrate on one surgery, test on the other).
# Exchangeability between two different operations is NOT given.
# ----------------------------------------

METHODS = [
    ("pooled", False),               # Section 1, one threshold for everything
    ("pooled", True),                # one threshold per instrument (4.1)
    ("class_conditional", True),     # per instrument and per true answer (4.2)
]


def method_name(method, per_instrument):
    return f"{method}{'_per_instrument' if per_instrument else ''}"


results = {"cross_video": [], "within_video_random": [],
           "within_video_temporal": [], "temperature_comparison": []}

print("\n=== Experiment 1: cross-video ===")
for calib_v, eval_v in [TEST_VIDEOS, TEST_VIDEOS[::-1]]:
    p_cal, y_cal = sigmoid(logits[calib_v]), targets[calib_v]
    p_ev, y_ev = sigmoid(logits[eval_v]), targets[eval_v]
    for alpha in ALPHAS:
        for method, per_inst in METHODS:
            q = fit_thresholds(p_cal, y_cal, alpha, method, per_inst)
            r = evaluate_sets(p_ev, y_ev, q)
            r.update({"calibrate_on": calib_v, "evaluate_on": eval_v,
                      "alpha": alpha, "method": method_name(method, per_inst),
                      "q_present_absent": q_to_list(q)})
            results["cross_video"].append(r)
            print(f"{calib_v}->{eval_v} a={alpha:.2f} "
                  f"{method_name(method, per_inst):32s} "
                  f"cov={r['coverage']:.3f} (present {r['coverage_if_present']:.3f}, "
                  f"absent {r['coverage_if_absent']:.3f}) single={r['frac_single']:.3f} "
                  f"both={r['frac_both']:.3f} empty={r['frac_empty']:.3f} "
                  f"single_acc={r['single_accuracy']}")

# ----------------------------------------
# Experiment 2: within one video, random half of the frames to calibrate,
# the other half to test. Closest to exchangeable we can get here (though
# neighbouring frames are nearly identical, so the halves are not
# independent). Repeated to see the spread of coverage.
# ----------------------------------------

print("\n=== Experiment 2: within-video random split "
      f"({NUM_RANDOM_SPLITS} repetitions, pooled per instrument) ===")
for v in TEST_VIDEOS:
    p_all, y_all = sigmoid(logits[v]), targets[v]
    n = len(y_all)
    for alpha in ALPHAS:
        covs, covs_present = [], []
        for _ in range(NUM_RANDOM_SPLITS):
            idx = rng.permutation(n)
            cal, ev = idx[: n // 2], idx[n // 2:]
            q = fit_thresholds(p_all[cal], y_all[cal], alpha, "pooled", True)
            r = evaluate_sets(p_all[ev], y_all[ev], q)
            covs.append(r["coverage"])
            covs_present.append(r["coverage_if_present"])
        summary = {
            "video": v, "alpha": alpha,
            "coverage_mean": float(np.mean(covs)),
            "coverage_p05": float(np.percentile(covs, 5)),
            "coverage_p95": float(np.percentile(covs, 95)),
            "coverage_if_present_mean": float(np.mean(covs_present)),
            "coverage_if_present_p05": float(np.percentile(covs_present, 5)),
        }
        results["within_video_random"].append(summary)
        print(f"{v} a={alpha:.2f} coverage mean {summary['coverage_mean']:.3f} "
              f"[5-95%: {summary['coverage_p05']:.3f}-{summary['coverage_p95']:.3f}] "
              f"| if present mean {summary['coverage_if_present_mean']:.3f} "
              f"(5%: {summary['coverage_if_present_p05']:.3f})")

# ----------------------------------------
# Experiment 3: within one video, FIRST half of the operation to calibrate,
# SECOND half to test. Same surgery, but the phases differ (e.g. clipping
# happens later), so the two halves are not exchangeable.
# ----------------------------------------

print("\n=== Experiment 3: within-video temporal split (first half -> second half) ===")
for v in TEST_VIDEOS:
    p_all, y_all = sigmoid(logits[v]), targets[v]
    half = len(y_all) // 2
    for alpha in ALPHAS:
        q = fit_thresholds(p_all[:half], y_all[:half], alpha, "pooled", True)
        r = evaluate_sets(p_all[half:], y_all[half:], q)
        r.update({"video": v, "alpha": alpha})
        results["within_video_temporal"].append(r)
        print(f"{v} a={alpha:.2f} coverage {r['coverage']:.3f} "
              f"(present {r['coverage_if_present']:.3f}, absent "
              f"{r['coverage_if_absent']:.3f})")

# ----------------------------------------
# Experiment 4: conformal vs the Day182 rule "commit if calibrated p is
# confident enough". For a fair comparison we let the temperature rule
# commit on exactly as many pairs as conformal (pooled, alpha=0.1) does,
# and compare how often the committed answers are wrong.
# Temperature is fitted on the calibration video as on Day182 (NLL grid).
# ----------------------------------------


def nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(z, y):
    candidates = np.exp(np.linspace(np.log(0.05), np.log(20.0), 2000))
    losses = [nll(sigmoid(z / t), y) for t in candidates]
    return float(candidates[int(np.argmin(losses))])


print("\n=== Experiment 4: conformal (pooled, alpha=0.1) vs temperature rule "
      "with the same number of committed answers ===")
for calib_v, eval_v in [TEST_VIDEOS, TEST_VIDEOS[::-1]]:
    z_cal, y_cal = logits[calib_v], targets[calib_v]
    z_ev, y_ev = logits[eval_v], targets[eval_v]
    p_ev = sigmoid(z_ev)
    q = fit_thresholds(sigmoid(z_cal), y_cal, 0.10, "pooled", False)
    has_present, has_absent = prediction_sets(p_ev, q[0][None, :], q[1][None, :])
    single = has_present ^ has_absent
    conformal_errors = int((single & np.where(y_ev == 1, has_absent, has_present)).sum())
    n_commit = int(single.sum())

    T = fit_temperature(z_cal, y_cal)
    p_T = sigmoid(z_ev / T)
    confidence = np.maximum(p_T, 1 - p_T)
    # commit on the n_commit most confident pairs
    order = np.argsort(-confidence.ravel())
    commit = np.zeros(confidence.size, dtype=bool)
    commit[order[:n_commit]] = True
    pred_present = (p_T.ravel() >= 0.5)
    temp_errors = int((commit & (pred_present != (y_ev.ravel() == 1))).sum())
    tau = float(confidence.ravel()[order[n_commit - 1]])

    # Does the temperature rule commit on the SAME pairs?
    overlap = int((commit & single.ravel()).sum())
    row = {"calibrate_on": calib_v, "evaluate_on": eval_v, "T": T,
           "q_hat": float(q[0, 0]), "n_pairs": int(y_ev.size),
           "n_committed": n_commit,
           "conformal_errors": conformal_errors,
           "temperature_errors": temp_errors,
           "temperature_confidence_cutoff": tau,
           "same_committed_pairs": overlap}
    results["temperature_comparison"].append(row)
    print(f"{calib_v}->{eval_v}: q_hat={q[0,0]:.4f} (commit 'present' if p>={1-q[0,0]:.4f}, "
          f"'absent' if p<={q[0,0]:.4f}); T={T:.2f}; committed {n_commit}/{y_ev.size}; "
          f"errors conformal {conformal_errors}, temperature {temp_errors}; "
          f"same pairs {overlap}/{n_commit}")

with open(OUTPUT_DIR / "day186_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {OUTPUT_DIR / 'day186_results.json'}")

# ----------------------------------------
# Figure: coverage when the instrument is PRESENT vs ABSENT, per instrument,
# cross-video, alpha = 0.1. Pooled-per-instrument vs class-conditional.
# ----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (calib_v, eval_v) in zip(axes, [TEST_VIDEOS, TEST_VIDEOS[::-1]]):
    x = np.arange(NUM_INSTRUMENTS)
    width = 0.2
    bars = [
        ("pooled_per_instrument", "coverage_if_present", "pooled: present", "tab:red", 0.7),
        ("class_conditional_per_instrument", "coverage_if_present", "class-cond.: present", "tab:red", 1.0),
        ("pooled_per_instrument", "coverage_if_absent", "pooled: absent", "tab:blue", 0.7),
        ("class_conditional_per_instrument", "coverage_if_absent", "class-cond.: absent", "tab:blue", 1.0),
    ]
    for i, (m, key, label, color, alpha_c) in enumerate(bars):
        r = next(r for r in results["cross_video"]
                 if r["calibrate_on"] == calib_v and r["alpha"] == 0.10
                 and r["method"] == m)
        vals = [r["per_instrument"][name][key] for name in instrument_names]
        vals = [np.nan if v is None else v for v in vals]
        ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color,
               alpha=alpha_c, hatch="" if "pooled" in m else "//",
               edgecolor="black", linewidth=0.5)
    ax.axhline(0.9, color="black", linestyle="--", linewidth=1, label="target 90%")
    n_pos = [r["per_instrument"][name]["n_present"] for name in instrument_names]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{name}\nn={n}" for name, n in zip(instrument_names, n_pos)],
                       fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"calibrate on {calib_v} -> evaluate on {eval_v}", fontsize=10)
    ax.set_ylabel("coverage (true answer inside the set)")
    ax.set_xlabel("instrument (n = present frames in the EVALUATION video)", fontsize=8)
axes[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Day186: conformal coverage when the instrument is present vs absent "
             "(alpha = 0.1, per instrument)", fontsize=11)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "day186_coverage.png", dpi=130)
print(f"Saved {OUTPUT_DIR / 'day186_coverage.png'}")
