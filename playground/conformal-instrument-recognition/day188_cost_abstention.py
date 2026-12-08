"""Day188: answer or hold back, decided by the cost of each kind of error.

Day187 read Kompa, Snoek & Beam, "Second opinion needed: communicating
uncertainty in medical machine learning" (npj Digit Med 2021,
doi:10.1038/s41746-020-00367-3). Its eq. 6 scores a model that may abstain:
a correct answer costs 0, holding back costs alpha, a wrong answer costs 1.
The owner's point on Day187 was that for CVS the two wrong answers are NOT
equally bad: a false "achieved" is far worse than a false "not achieved".

Today we give the two errors different costs and let the classifier choose,
for every (frame, instrument) pair, between three actions:
    say "present", say "absent", or hold back.
"present" plays the role of "CVS achieved" (the dangerous answer to get
wrong). The instrument task is only a stand-in for CVS, and the cost values
are our own assumptions, not clinical estimates.

Costs (in units of one hold-back):
    hold back                         : 1
    say "absent" but it is present   : COST_FALSE_ABSENT  (mild, fixed at 2)
    say "present" but it is absent   : c_fp, varied over 2, 10, 100

Decision rule (minimum expected cost, Kompa eq. 6 with unequal costs).
With p = the model's probability that the instrument is present:
    expected cost of saying "present" = (1 - p) * c_fp
    expected cost of saying "absent"  = p * COST_FALSE_ABSENT
    cost of holding back              = 1
Pick the smallest. With c_fp = 100 this means: say "present" only when
p > 0.99 -- the Day187 calculation.

This rule only works if p is an honest probability. So we run it with the
raw sigmoid (overconfident, Day182) and with temperature-scaled p (fitted on
the calibration video, as on Day182), and compare with the Day186 conformal
sets turned into actions (one answer in the set -> say it, otherwise hold
back). Same cached logits, same two held-out videos as Day182/186.
"""

import json
import math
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
TEST_VIDEOS = ["VID05", "VID12"]

COST_HOLD = 1.0
COST_FALSE_ABSENT = 2.0
COSTS_FALSE_PRESENT = [2.0, 10.0, 100.0]
CONFORMAL_ALPHA = 0.10
NUM_RANDOM_SPLITS = 50
rng = np.random.default_rng(42)

# ----------------------------------------
# Data (same parsing as Day182 / Day186)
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
    assert logits[v].shape == y.shape


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(z, y):
    """Single temperature, NLL grid search (as Day182)."""
    candidates = np.exp(np.linspace(np.log(0.05), np.log(20.0), 2000))
    losses = [nll(sigmoid(z / t), y) for t in candidates]
    return float(candidates[int(np.argmin(losses))])

# ----------------------------------------
# Actions: 1 = say present, 0 = say absent, -1 = hold back
# ----------------------------------------

PRESENT, ABSENT, HOLD = 1, 0, -1


def cost_rule(p, c_fp):
    """Minimum expected cost among the three actions."""
    exp_present = (1 - p) * c_fp
    exp_absent = p * COST_FALSE_ABSENT
    exp_hold = np.full_like(p, COST_HOLD)
    stacked = np.stack([exp_absent, exp_present, exp_hold])  # index 0,1,2
    choice = np.argmin(stacked, axis=0)
    return np.select([choice == 0, choice == 1], [ABSENT, PRESENT], HOLD)


def conformal_q(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(np.sort(scores)[k - 1])


def conformal_rule(p_cal, y_cal, p_ev, alpha):
    """Day186 pooled conformal (raw sigmoid, one threshold). A set with one
    answer becomes that answer; {present, absent} or {} becomes hold back."""
    s = np.where(y_cal == 1, 1 - p_cal, p_cal).ravel()
    q = conformal_q(s, alpha)
    has_present = (1 - p_ev) <= q
    has_absent = p_ev <= q
    return np.select([has_present & ~has_absent, has_absent & ~has_present],
                     [PRESENT, ABSENT], HOLD)


def score(actions, y, c_fp, p_used=None):
    """Counts and realized cost. If p_used is given, also the number of
    false 'present' answers the model itself EXPECTED (sum of 1 - p over
    the pairs where it said present) -- to check whether its own estimate
    of risk can be trusted."""
    said_p, said_a, held = actions == PRESENT, actions == ABSENT, actions == HOLD
    false_present = int((said_p & (y == 0)).sum())
    false_absent = int((said_a & (y == 1)).sum())
    n = y.size
    answered = said_p | said_a
    total = (false_present * c_fp + false_absent * COST_FALSE_ABSENT
             + held.sum() * COST_HOLD)
    out = {
        "n_pairs": int(n),
        "frac_say_present": float(said_p.mean()),
        "frac_say_absent": float(said_a.mean()),
        "frac_hold": float(held.mean()),
        "answered_accuracy": (float(((actions == y) & answered).sum() / answered.sum())
                              if answered.any() else None),
        "false_present": false_present,
        "false_absent": false_absent,
        "cost_per_pair": float(total / n),
        # of the truly present pairs, how many did we confirm as present?
        "present_confirmed": float((said_p & (y == 1)).sum() / max(1, (y == 1).sum())),
    }
    if p_used is not None:
        out["expected_false_present"] = float((1 - p_used)[said_p].sum())
    return out


def baselines(y, c_fp):
    """Two trivial policies for reference: always hold back, and
    always say absent (never risk the dangerous answer)."""
    hold = np.full(y.shape, HOLD)
    absent = np.full(y.shape, ABSENT)
    return {"always_hold": score(hold, y, c_fp)["cost_per_pair"],
            "always_absent": score(absent, y, c_fp)["cost_per_pair"]}


def run_policies(z_cal, y_cal, z_ev, y_ev, c_fp):
    T = fit_temperature(z_cal, y_cal)
    p_raw, p_T = sigmoid(z_ev), sigmoid(z_ev / T)
    rows = {
        "cost_rule_raw_p": score(cost_rule(p_raw, c_fp), y_ev, c_fp, p_raw),
        "cost_rule_temperature_p": score(cost_rule(p_T, c_fp), y_ev, c_fp, p_T),
        "conformal_alpha0.1": score(conformal_rule(sigmoid(z_cal), y_cal, p_raw,
                                                   CONFORMAL_ALPHA), y_ev, c_fp),
        # best the cost rule could do if we knew the true probabilities of
        # the evaluation video: thresholds tuned ON the evaluation labels.
        # Not a usable method -- only shows how far the others are from it.
        "cost_rule_oracle_temperature": None,
    }
    T_oracle = fit_temperature(z_ev, y_ev)
    p_o = sigmoid(z_ev / T_oracle)
    rows["cost_rule_oracle_temperature"] = score(cost_rule(p_o, c_fp), y_ev, c_fp, p_o)
    return T, T_oracle, rows

# ----------------------------------------
# Experiment 1: cross-video (different operation for calibration)
# Experiment 2: within-video random half split (same operation)
# ----------------------------------------

results = {"settings": {"cost_hold": COST_HOLD,
                        "cost_false_absent": COST_FALSE_ABSENT,
                        "costs_false_present": COSTS_FALSE_PRESENT,
                        "conformal_alpha": CONFORMAL_ALPHA},
           "cross_video": [], "within_video_random": []}


def fmt(r):
    acc = r["answered_accuracy"]
    s = (f"present {r['frac_say_present']:.3f} absent {r['frac_say_absent']:.3f} "
         f"hold {r['frac_hold']:.3f} | acc {acc if acc is None else round(acc, 3)} "
         f"| FP {r['false_present']:4d} FA {r['false_absent']:4d} "
         f"| cost/pair {r['cost_per_pair']:.3f}")
    if "expected_false_present" in r:
        s += f" | expected FP {r['expected_false_present']:.1f}"
    return s


print("=== Experiment 1: cross-video ===")
for calib_v, eval_v in [TEST_VIDEOS, TEST_VIDEOS[::-1]]:
    for c_fp in COSTS_FALSE_PRESENT:
        T, T_o, rows = run_policies(logits[calib_v], targets[calib_v],
                                    logits[eval_v], targets[eval_v], c_fp)
        base = baselines(targets[eval_v], c_fp)
        results["cross_video"].append({"calibrate_on": calib_v, "evaluate_on": eval_v,
                                       "c_false_present": c_fp, "T": T,
                                       "T_oracle": T_o, "baselines": base,
                                       "policies": rows})
        thr = 1 - COST_HOLD / c_fp
        print(f"\n{calib_v}->{eval_v}  c_fp={c_fp:g} (say present only if p > {thr:.2f})"
              f"  T={T:.2f}  T_oracle={T_o:.2f}  "
              f"baselines: always_hold {base['always_hold']:.3f}, "
              f"always_absent {base['always_absent']:.3f}")
        for name, r in rows.items():
            print(f"  {name:30s} {fmt(r)}")

print(f"\n=== Experiment 2: within-video random split "
      f"({NUM_RANDOM_SPLITS} repetitions, mean) ===")
for v in TEST_VIDEOS:
    z_all, y_all = logits[v], targets[v]
    n = len(y_all)
    for c_fp in COSTS_FALSE_PRESENT:
        acc = {}
        for _ in range(NUM_RANDOM_SPLITS):
            idx = rng.permutation(n)
            cal, ev = idx[: n // 2], idx[n // 2:]
            _, _, rows = run_policies(z_all[cal], y_all[cal], z_all[ev], y_all[ev], c_fp)
            for name, r in rows.items():
                for key in ["frac_hold", "false_present", "false_absent",
                            "cost_per_pair", "expected_false_present"]:
                    if key in r:
                        acc.setdefault(name, {}).setdefault(key, []).append(r[key])
        summary = {name: {k: float(np.mean(vals)) for k, vals in d.items()}
                   for name, d in acc.items()}
        results["within_video_random"].append({"video": v, "c_false_present": c_fp,
                                                "mean": summary})
        print(f"\n{v} c_fp={c_fp:g}")
        for name, d in summary.items():
            extra = (f" expected FP {d['expected_false_present']:.1f}"
                     if "expected_false_present" in d else "")
            print(f"  {name:30s} hold {d['frac_hold']:.3f} FP {d['false_present']:.1f} "
                  f"FA {d['false_absent']:.1f} cost/pair {d['cost_per_pair']:.3f}{extra}")

with open(OUTPUT_DIR / "day188_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {OUTPUT_DIR / 'day188_results.json'}")

# ----------------------------------------
# Figure: false 'present' answers (actual vs what the model expected) and
# hold-back rate, cross-video, as c_fp grows.
# ----------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
for col, (calib_v, eval_v) in enumerate([TEST_VIDEOS, TEST_VIDEOS[::-1]]):
    rs = [r for r in results["cross_video"] if r["calibrate_on"] == calib_v]
    x = np.arange(len(rs))
    labels = [f"{r['c_false_present']:g}" for r in rs]
    ax = axes[0, col]
    w = 0.2
    for i, (name, color) in enumerate([("cost_rule_raw_p", "tab:gray"),
                                       ("cost_rule_temperature_p", "tab:blue"),
                                       ("conformal_alpha0.1", "tab:orange")]):
        actual = [r["policies"][name]["false_present"] for r in rs]
        ax.bar(x + (i - 1) * w, actual, w, color=color, label=f"{name}: actual")
        if name != "conformal_alpha0.1":
            exp_ = [r["policies"][name]["expected_false_present"] for r in rs]
            ax.scatter(x + (i - 1) * w, exp_, color="black", marker="_", s=300,
                       zorder=3, label="model's own expectation" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("cost of a false 'present' (hold back = 1, false 'absent' = 2)")
    ax.set_ylabel("false 'present' answers")
    ax.set_yscale("symlog")
    ax.set_title(f"{calib_v} -> {eval_v}: false 'present'", fontsize=10)
    if col == 0:
        ax.legend(fontsize=7)
    ax = axes[1, col]
    for i, (name, color) in enumerate([("cost_rule_raw_p", "tab:gray"),
                                       ("cost_rule_temperature_p", "tab:blue"),
                                       ("conformal_alpha0.1", "tab:orange"),
                                       ("cost_rule_oracle_temperature", "tab:green")]):
        ax.plot(labels, [r["policies"][name]["cost_per_pair"] for r in rs],
                marker="o", color=color, label=name)
    ax.plot(labels, [r["baselines"]["always_absent"] for r in rs], "k--",
            label="always say absent")
    ax.set_xlabel("cost of a false 'present'")
    ax.set_ylabel("realized cost per pair")
    ax.set_title(f"{calib_v} -> {eval_v}: total cost", fontsize=10)
    if col == 0:
        ax.legend(fontsize=7)
fig.suptitle("Day188: answer or hold back by the cost of each error "
             "(instrument 'present' stands in for CVS 'achieved')", fontsize=11)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "day188_cost.png", dpi=130)
print(f"Saved {OUTPUT_DIR / 'day188_cost.png'}")
