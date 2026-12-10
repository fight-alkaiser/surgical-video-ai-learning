"""Day190: one summary figure for the LinkedIn post.

Retrains the seed-0 models exactly as in day190_rectified_flow.py (about one
minute on CPU) and draws 3 methods x 2 rows: the paths (100 steps) and what
one single step produces. "1-RF long" is left out; it is a control and looks
the same as 1-RF.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

import day190_rectified_flow as d

OUT = Path(__file__).parent / "outputs"

models, _ = d.run_seed(0)
columns = [
    ("1-RF", "Random pairs\n(rectified flow)"),
    ("2-RF", "Reflow\n(retrain on its own outputs)"),
    ("OT-CFM", "Optimal transport pairs"),
]

plt.rcParams.update({"font.size": 15})
fig, axes = plt.subplots(2, 3, figsize=(15, 10.5))
x0_paths = d.sample_noise(250, torch.Generator().manual_seed(7))
x0_one = d.sample_noise(2000, torch.Generator().manual_seed(8))
for c, (name, title) in enumerate(columns):
    m = models[name]
    _, path, _ = d.generate(m, x0_paths, 100, keep_path=True)
    ax = axes[0, c]
    for i in range(path.shape[1]):
        ax.plot(path[:, i, 0], path[:, i, 1], lw=0.5, alpha=0.5, color="tab:blue")
    ax.scatter(path[0, :, 0], path[0, :, 1], s=6, color="dimgray", zorder=3)
    ax.scatter(path[-1, :, 0], path[-1, :, 1], s=6, color="tab:red", zorder=3)
    ax.set_title(title, fontsize=17)

    x1, _, _ = d.generate(m, x0_one, 1)
    ax = axes[1, c]
    ax.scatter(d.CENTRES[:, 0], d.CENTRES[:, 1], s=420, facecolors="none", edgecolors="k", lw=1.2)
    ax.scatter(x1[:, 0], x1[:, 1], s=3, alpha=0.4, color="tab:red")

axes[0, 0].set_ylabel("Paths from noise to data\n(100 small steps)", fontsize=16)
axes[1, 0].set_ylabel("Generated in ONE step\n(circles = true data)", fontsize=16)
for ax in axes.flat:
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Day190: straight paths let a generator work in one step (2D toy)", fontsize=20)
fig.tight_layout()
fig.savefig(OUT / "day190_linkedin.png", dpi=120)
print("saved", OUT / "day190_linkedin.png")
