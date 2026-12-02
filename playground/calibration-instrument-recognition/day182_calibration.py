"""Day182: is our own instrument classifier calibrated?

Day181 read Guo et al. 2017, "On Calibration of Modern Neural Networks"
(ICML 2017, https://arxiv.org/abs/1706.04599). Calibration means that
among predictions made with confidence p, a fraction p are correct.

Today applies that paper's tools to the instrument classifier from Day38
(ResNet18, layer4 + fc fine-tuned on CholecT50, checkpoint
../../day38_finetuned_instrument_verb_conditioning/finetuned_instrument_backbone.pt).
No training of the network happens here -- the checkpoint is only loaded.

Two differences from Guo's setting, both deliberate:
1. Our task is multi-label (several instruments can be present at once),
   so each (frame, instrument) pair is one binary prediction with
   p = sigmoid(logit). This is Guo's binary case (Section 4.1).
2. Day38 trained with a class-weighted loss (pos_weight = negatives /
   positives per instrument). That weighting pushes every logit up by
   roughly log(pos_weight), i.e. it SHIFTS the logits. Temperature
   scaling (logit / T) can only stretch or shrink logits, not shift
   them. Platt scaling (a * logit + b) can shift. So we expect
   temperature scaling to help less here than in Guo's Table 1.

Calibration needs data the network never trained on. Only 10 CholecT50
videos are available locally; 8 were used for training in Day38, and
the remaining 2 are the test videos. So we use a 2-fold swap: fit the
calibration on one test video, evaluate on the other, then swap.
"""

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ----------------------------------------
# Settings (data and split identical to Day38)
# ----------------------------------------

DATASET_ROOT = Path("/Users/katsutoshimakino/Datasets/CholecT50/CholecT50")
VIDEOS_DIR = DATASET_ROOT / "videos"
LABELS_DIR = DATASET_ROOT / "labels"

VIDEO_IDS = [
    "VID01", "VID02", "VID04", "VID05", "VID06",
    "VID08", "VID10", "VID12", "VID13", "VID14",
]
NUM_INSTRUMENTS = 6
TEST_RATIO = 0.2
RANDOM_SEED = 42

NUM_BINS = 15  # same as Guo's Table 1

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
CHECKPOINT = (
    HERE.parent.parent / "day38_finetuned_instrument_verb_conditioning"
    / "finetuned_instrument_backbone.pt"
)
LOGITS_CACHE = OUTPUT_DIR / "test_logits.npz"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ----------------------------------------
# Labels and the Day38 video split
# ----------------------------------------

instrument_names = None
labels = {}
frame_ids = {}

for video_id in VIDEO_IDS:
    with open(LABELS_DIR / f"{video_id}.json") as f:
        data = json.load(f)
    if instrument_names is None:
        instrument_names = [
            data["categories"]["instrument"][str(i)]
            for i in range(NUM_INSTRUMENTS)
        ]
    frame_ids[video_id] = sorted(int(k) for k in data["annotations"].keys())
    for frame in frame_ids[video_id]:
        label = np.zeros(NUM_INSTRUMENTS, dtype=np.float32)
        for triplet in data["annotations"][str(frame)]:
            if triplet[1] != -1:
                label[triplet[1]] = 1.0
        labels[(video_id, frame)] = label

shuffled = VIDEO_IDS[:]
random.shuffle(shuffled)
num_test = max(1, round(len(VIDEO_IDS) * TEST_RATIO))
test_video_ids = sorted(shuffled[:num_test])
print(f"Test videos (never seen in training): {test_video_ids}")

# ----------------------------------------
# Logits of the Day38 checkpoint on the two test videos
# (cached, so re-running the analysis does not need the GPU)
# ----------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class FrameDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        video_id, frame = self.pairs[idx]
        image = Image.open(VIDEOS_DIR / video_id / f"{frame:06d}.png").convert("RGB")
        return transform(image)


def compute_logits(video_id):
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, NUM_INSTRUMENTS)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model = model.to(device).eval()
    pairs = [(video_id, f) for f in frame_ids[video_id]]
    loader = DataLoader(FrameDataset(pairs), batch_size=32, shuffle=False)
    out = []
    with torch.no_grad():
        for images in loader:
            out.append(model(images.to(device)).cpu().numpy())
    return np.concatenate(out)


if LOGITS_CACHE.exists():
    cache = np.load(LOGITS_CACHE)
    logits = {v: cache[f"{v}_logits"] for v in test_video_ids}
    print(f"Loaded cached logits from {LOGITS_CACHE.name}")
else:
    logits = {}
    for v in test_video_ids:
        print(f"Computing logits for {v} ...")
        logits[v] = compute_logits(v)
    np.savez(LOGITS_CACHE, **{f"{v}_logits": logits[v] for v in test_video_ids})

targets = {
    v: np.stack([labels[(v, f)] for f in frame_ids[v]]) for v in test_video_ids
}
for v in test_video_ids:
    print(f"  {v}: {logits[v].shape[0]} frames")

# ----------------------------------------
# Metrics (Guo Section 2, binary version)
# Every (frame, instrument) pair is one prediction p = P(present).
# ----------------------------------------


def sigmoid(z):
    # clip only to avoid an overflow warning for very large |z|;
    # sigmoid(+-50) is already 1 or 0 to double precision
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def reliability_bins(p, y, num_bins=NUM_BINS):
    """Per bin: mean predicted probability, observed frequency, count."""
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    # bin m holds p in (edges[m], edges[m+1]]; p == 0 goes to the first bin
    idx = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, num_bins - 1)
    rows = []
    for m in range(num_bins):
        mask = idx == m
        n = int(mask.sum())
        if n == 0:
            rows.append((None, None, 0))
        else:
            rows.append((float(p[mask].mean()), float(y[mask].mean()), n))
    return rows


def ece(p, y):
    """Expected Calibration Error: count-weighted mean |frequency - mean p|."""
    total = len(p)
    return sum(
        n / total * abs(freq - conf)
        for conf, freq, n in reliability_bins(p, y) if n > 0
    )


def nll(p, y):
    """Mean binary cross-entropy WITHOUT class weights."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def macro_f1(p, y):
    pred = p > 0.5
    f1s = []
    for k in range(y.shape[1]):
        tp = np.sum(pred[:, k] & (y[:, k] == 1))
        fp = np.sum(pred[:, k] & (y[:, k] == 0))
        fn = np.sum(~pred[:, k] & (y[:, k] == 1))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0)
    return float(np.mean(f1s))


def high_confidence(p, y, threshold):
    """Among predictions with p >= threshold: how many, and how often truly present."""
    mask = p >= threshold
    n = int(mask.sum())
    return {"count": n, "fraction_present": float(y[mask].mean()) if n else None}


def summarize(p, y):
    """p, y: (frames, instruments). Pooled over all pairs plus per instrument."""
    flat_p, flat_y = p.ravel(), y.ravel()
    return {
        "ece_pooled": float(ece(flat_p, flat_y)),
        "nll_pooled": nll(flat_p, flat_y),
        "macro_f1_at_0.5": macro_f1(p, y),
        "mean_p": float(flat_p.mean()),
        "fraction_present": float(flat_y.mean()),
        "p>=0.90": high_confidence(flat_p, flat_y, 0.90),
        "p>=0.99": high_confidence(flat_p, flat_y, 0.99),
        "ece_per_instrument": {
            name: float(ece(p[:, k], y[:, k])) for k, name in enumerate(instrument_names)
        },
    }

# ----------------------------------------
# Calibration methods (fitted on the calibration video only)
# ----------------------------------------


def fit_temperature(z, y):
    """One T for all instruments, minimizing NLL. A 1-D grid search is
    enough (Guo: 'even a naive line-search ... is faster than any other
    method')."""
    candidates = np.exp(np.linspace(np.log(0.05), np.log(20.0), 2000))
    losses = [nll(sigmoid(z / t), y) for t in candidates]
    return float(candidates[int(np.argmin(losses))])


def fit_platt_per_instrument(z, y, steps=500):
    """Per instrument: p = sigmoid(a * z + b), a and b minimizing NLL."""
    z_t = torch.tensor(z, dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.float64)
    a = torch.ones(z.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([a, b], max_iter=steps, line_search_fn="strong_wolfe")
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(a * z_t + b, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return a.detach().numpy(), b.detach().numpy()

# ----------------------------------------
# 2-fold swap: calibrate on one test video, evaluate on the other
# ----------------------------------------

results = {"test_videos": test_video_ids, "folds": []}
diagram_data = []

for calib_video, eval_video in [test_video_ids, test_video_ids[::-1]]:
    z_cal, y_cal = logits[calib_video], targets[calib_video]
    z_eval, y_eval = logits[eval_video], targets[eval_video]

    temperature = fit_temperature(z_cal, y_cal)
    a, b = fit_platt_per_instrument(z_cal, y_cal)

    probs = {
        "uncalibrated": sigmoid(z_eval),
        "temperature": sigmoid(z_eval / temperature),
        "platt_per_instrument": sigmoid(a * z_eval + b),
    }
    fold = {
        "calibrate_on": calib_video,
        "evaluate_on": eval_video,
        "temperature": temperature,
        "platt_a": dict(zip(instrument_names, a.round(3).tolist())),
        "platt_b": dict(zip(instrument_names, b.round(3).tolist())),
        "methods": {name: summarize(p, y_eval) for name, p in probs.items()},
    }
    results["folds"].append(fold)
    diagram_data.append((calib_video, eval_video, probs, y_eval))

    print(f"\n=== calibrate on {calib_video}, evaluate on {eval_video} ===")
    print(f"T = {temperature:.3f}")
    print(f"{'method':22s} {'ECE':>7s} {'NLL':>7s} {'F1':>6s} "
          f"{'n(p>=.9)':>9s} {'present':>8s} {'n(p>=.99)':>10s} {'present':>8s}")
    for name, s in fold["methods"].items():
        h9, h99 = s["p>=0.90"], s["p>=0.99"]
        fmt = lambda v: f"{v:.3f}" if v is not None else "  -  "
        print(f"{name:22s} {s['ece_pooled']:7.4f} {s['nll_pooled']:7.4f} "
              f"{s['macro_f1_at_0.5']:6.3f} {h9['count']:9d} "
              f"{fmt(h9['fraction_present']):>8s} {h99['count']:10d} "
              f"{fmt(h99['fraction_present']):>8s}")
    print("per-instrument ECE (uncalibrated -> temperature -> Platt):")
    for name in instrument_names:
        e = [fold["methods"][m]["ece_per_instrument"][name] for m in probs]
        print(f"  {name:10s} {e[0]:.4f} -> {e[1]:.4f} -> {e[2]:.4f}")

with open(OUTPUT_DIR / "day182_results.json", "w") as f:
    json.dump(results, f, indent=2)

# ----------------------------------------
# Reliability diagrams (Guo Fig. 1/4 style), with bin counts added
# because Guo notes the diagram alone hides how many samples each bin has.
# ----------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
for row, (calib_video, eval_video, probs, y_eval) in enumerate(diagram_data):
    for col, (name, p) in enumerate(probs.items()):
        ax = axes[row, col]
        bins = reliability_bins(p.ravel(), y_eval.ravel())
        centers = (np.arange(NUM_BINS) + 0.5) / NUM_BINS
        freqs = [f if f is not None else 0 for _, f, _ in bins]
        ax.bar(centers, freqs, width=1 / NUM_BINS, edgecolor="black",
               color="tab:blue", label="observed frequency")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
        for c, (_, f, n) in zip(centers, bins):
            if n > 0:
                ax.text(c, (f or 0) + 0.02, str(n), ha="center", fontsize=6, rotation=90)
        e = ece(p.ravel(), y_eval.ravel())
        ax.set_title(f"{name}\ncalib {calib_video} -> eval {eval_video}, ECE={e:.3f}",
                     fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("predicted P(instrument present)")
        ax.set_ylabel("fraction actually present")
        if row == 0 and col == 0:
            ax.legend(fontsize=7, loc="upper left")
fig.suptitle("Day182: reliability of the Day38 instrument classifier "
             "(numbers = predictions in each bin)", fontsize=11)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "day182_reliability.png", dpi=130)
print(f"\nSaved {OUTPUT_DIR / 'day182_reliability.png'}")
