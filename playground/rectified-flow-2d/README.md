# Rectified Flow in 2D: Do Straight Paths Really Allow Few Steps?

Day190 of the "surgeon learning surgical video AI" series.

## In one paragraph

**What is used:** made-up 2D points (no surgical data), a small neural network
(MLP) in PyTorch, CPU only. **What it is for:** to see with my own eyes the
core claim of the rectified flow paper (Liu et al., ICLR 2023): a generative
model that moves noise to data needs few steps only if its paths are
straight, and the paths become straight or curved depending on *which noise
point is paired with which data point* during training. This is a teaching
reproduction, not a new method. 2D is used because every path can be drawn;
in images, the same paths exist but cannot be seen.

## Why this matters for surgery

The same training rule sits under three kinds of surgical AI that this log
has met. In each, generation runs the network many times per output, so the
number of steps decides whether it is fast enough to use.

| Surgical use | What is generated | Why the number of steps matters | Met on |
|---|---|---|---|
| Synthetic CT (NVIDIA MAISI, `nv-generate-ct-rflow`) | 3D CT volumes, e.g. to add rare anatomy to segmentation training data | one 3D volume is huge; hundreds of steps per volume is slow | Day189 |
| Surgical world model / video simulator (Cosmos-H-Surgical-Simulator) | the next endoscopic video frames given a robot action | for training a robot inside the simulator (Dreamer-style), the simulator must be run millions of times | Day58-63, Day78-82, Day189 |
| Robot action generation (π0, GR00T: "flow matching" action heads) | the next robot motion | a robot control loop needs an answer within milliseconds | Day42, Day76-77 (π0) |

Extending today's toy in that direction would mean: replace the 2D points
with endoscopic video features (as in Day78-82) or robot actions, and ask
the same question, "how few steps can we use before the output goes wrong,
and what is lost?"

## Why today

On Day189, NVIDIA's synthetic CT generator and the Cosmos-H surgical video
simulator turned out to be built on the same method, **rectified flow**. I
read the rectified flow paper on Day68-69, but the term no longer meant
anything to me. Today rebuilds it in the smallest possible setting.

This repository already used the same training objective on real robot data
(Conditional Flow Matching, Day78-82,
[`../action-conditioned-video-prediction/`](../action-conditioned-video-prediction/)),
and Day81 varied the number of steps there. Today isolates the idea in 2D.

## Setup

**Task.** Move points from a standard 2D Gaussian ("noise", gray) to a ring of
8 small Gaussian blobs ("data": radius 4, sd 0.3 each). The 8 blobs stand in
for "several quite different correct outputs", like several plausible
images.

**Training rule (shared by all four methods).** Take a pair: one noise point
x0 and one data point x1. Join them with a straight line. At a random time t
between 0 and 1, the point on the line is (1−t)·x0 + t·x1, and the speed along
the line is always x1 − x0. A small network (MLP, 3 hidden layers of 256)
learns to predict that speed from the position and t.

**Generation.** Start from noise and follow the learned speed with Euler
steps (1, 2, 4, 10 or 100 steps). 1 step = one jump along the predicted speed.

**The four methods.** All use the training rule above. They differ only in
how the pairs (x0, x1) are made.

- **1-RF (first rectified flow).** The plain method in the paper, and what
  "rectified flow" or "flow matching" usually means in practice (e.g. Stable
  Diffusion 3, as far as I know). A noise point and a data point are drawn
  independently and paired at random. Simple and cheap, but the straight
  lines of different pairs cross each other.
- **1-RF long.** Exactly 1-RF, trained twice as long (20,000 iterations).
  It is a control, not a method: 2-RF below gets 10,000 extra iterations on
  top of 1-RF, so without this control we could not tell whether 2-RF wins
  by straightening or just by training more.
- **2-RF (reflow).** The paper's proposal. First train 1-RF. Then use it to
  generate: 50,000 noise points are carried to data with 100 small steps,
  and each noise point is paired with *the point it became*. A new flow is
  trained on these pairs (starting from 1-RF's weights). Because these pairs
  came from a flow, their straight lines do not cross, so the new paths can
  be straight. 1-RF acts as a teacher; 2-RF learns to do in one jump what
  1-RF does in 100 steps.
- **OT-CFM (minibatch optimal transport).** From Tong et al. (2024). Draw
  512 noise points and 512 data points, then pair them so that the total
  squared distance is as small as possible (optimal transport, solved
  approximately with Sinkhorn). Nearby points get paired, so lines cross
  less from the start, with no teacher. The extra cost is solving this
  pairing for every batch; here a pool of 102,400 pairs was made once.

| Method | Pairing | Teacher needed | Training |
|---|---|---|---|
| 1-RF | random | no | 10,000 iterations |
| 1-RF long | random | no | 20,000 iterations (control) |
| 2-RF | noise → what 1-RF turned it into | yes (1-RF) | 1-RF + 10,000 iterations |
| OT-CFM | optimal transport within each batch of 512 | no | 10,000 iterations |

**Measures.**

- **Off-target**: fraction of generated points farther than 3 sd from every
  blob centre, i.e. points that landed between blobs. Data itself: 0.010.
- **Sliced Wasserstein**: how far the whole generated distribution is from
  fresh data (lower is closer). Data against data: 0.113.
- **Straightness**: average squared gap between the speed along the 100-step
  path and the straight line from its start to its end. 0 = perfectly straight
  (the paper's S(Z)).

Three seeds; numbers are means, with the range over seeds where it matters.

## Results

![paths and samples](outputs/day190_paths.png)
![quality against steps](outputs/day190_steps.png)

| Method | Straightness | Off-target, 1 step | 4 steps | 100 steps | Sliced W, 1 step | 4 steps | 100 steps |
|---|---|---|---|---|---|---|---|
| 1-RF | 3.03 | 1.00 | 0.20 | 0.033 | 2.70 | 0.40 | 0.27 |
| 1-RF long | 2.97 | 1.00 | 0.17 | 0.021 | 2.72 | 0.35 | 0.17 |
| 2-RF | 0.001 | 0.097 | 0.088 | 0.053 | 0.26 | 0.26 | 0.27 |
| OT-CFM | 0.010 | 0.16 | 0.081 | 0.030 | 0.17 | 0.15 | 0.15 |

1. **With random pairs, one step puts every point at the centre** (1-RF,
   off-target 1.00 in all seeds). At t = 0, a noise point was paired with
   data in every direction, so the best the network can learn is the average
   of those directions, which points roughly from the point to the centre of
   the ring. Training twice as long does not change this (1-RF long, also
   1.00): the network is not undertrained; the average *is* the answer to the
   loss.
2. **Reflow makes the paths straight, and one step then works.** 2-RF's
   straightness is 0.001 (1-RF: 3.03), and its one-step off-target is 0.097
   (range 0.088-0.103) against 1.00.
3. **But 2-RF cannot be better than the 1-RF that taught it.** At 100 steps,
   2-RF (sliced W 0.27, off-target 0.053) is no better than 1-RF's own 100
   steps (0.27, 0.033), and worse than 1-RF long (0.17, 0.021). Its sliced W
   barely changes from 1 to 100 steps: it reproduces its teacher's output in
   one jump, errors included.
4. **OT-CFM reaches nearly straight paths without a teacher.** Straightness
   0.010, and it has the best sliced W at every step count (0.17 at one step,
   0.15 from 4 steps; seed ranges within ±0.01). At one step it leaves more
   points between blobs than 2-RF (0.16 vs 0.097), so neither wins on both
   measures. The price is the pairing computation: training took about
   33 s against 14-18 s for the others, and that cost grows with the batch.

## Interpretation

Discussed with the owner on Day190. Points marked (Claude) were added by
Claude Code.

1. **Fast generation by reflow is only as good as its teacher, so the
   teacher has to be checked, and users need to see the trade-off.**
   (Owner) The teacher should be as accurate as possible, and for the people
   who use a fast generator it is enough to show, at each speed, how much
   error comes with it: a speed-accuracy table rather than a single number.
   (Claude) Two cautions from today's numbers. First, the teacher is not an
   outside reference: it is the same kind of model run slowly (1-RF at 100
   steps), so "an accurate teacher" means the slow model itself must be
   validated against real data. Second, one summary number can hide what is
   lost: at one step, 2-RF puts fewer points between blobs than OT-CFM
   (0.097 vs 0.16) but matches the whole distribution worse (0.26 vs 0.17).
   For synthetic CT, the error that matters (for example, whether thin
   vessels survive) has to be measured directly, at the step count that will
   actually be used.
2. **One-step 1-RF collapsing to the centre and Day61-62's "average future"
   come from the same root, but differ in whether more steps can fix it.**
   (Owner) Similar in nature, if different in detail. (Claude) The common
   root: training with squared error teaches the network the *average* of
   all answers seen in the same situation. The difference: in a flow, the
   average is only the direction for the next small step, and following it
   in many small steps still reaches each blob (1-RF at 100 steps: off-target
   0.033). In Day61-62's model, the average was the final output itself, so
   no number of steps could split it into separate futures. This is why
   Day78 moved that model to flow matching.
3. **Straight paths can be bought in two ways, each with a price** (Claude).
   Reflow needs a trained teacher and inherits its errors; OT-CFM needs no
   teacher but pays for the pairing at every batch, and works less well as
   dimension grows. Neither is free, which is consistent with neither
   replacing the plain method in practice.

## Limits

- 2D toy data with 8 well-separated blobs. In images or video the space has
  millions of dimensions, and pairing by optimal transport inside a batch of
  a few hundred is much less effective (the OT-CFM paper notes this).
- One reflow only, generated with 100 Euler steps. The paper also distils
  2-RF further for one-step generation; not done here.
- OT-CFM pairs come from a fixed pool, not a fresh optimal transport problem
  at every step (Sinkhorn on CPU was too slow), and Sinkhorn is entropic
  (blurred) optimal transport, not exact.
- Off-target uses a 3 sd cut, an arbitrary threshold; data itself scores
  0.010.
- Three seeds, one network size, one learning rate.

## Files

- `day190_rectified_flow.py`: the whole experiment (numpy, torch,
  matplotlib; about 4 minutes on CPU).
- `outputs/day190_results.json`: per-seed and mean results.
- `outputs/day190_paths.png`: paths (seed 0), and samples at 1 and 4 steps.
- `outputs/day190_steps.png`: off-target and sliced Wasserstein against steps.
- `outputs/day190_run_log.txt`: console output.
- `day190_linkedin_figure.py` → `outputs/day190_linkedin.png`: one summary
  figure for the post (seed-0 models retrained identically; 1-RF long left
  out as it looks the same as 1-RF).

## References

- Liu, Gong & Liu. *Flow Straight and Fast: Learning to Generate and Transfer
  Data with Rectified Flow.* ICLR 2023.
  [arXiv:2209.03003](https://arxiv.org/abs/2209.03003) (read on Day68-69).
- Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023.
  [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) (Day66-67).
- Tong et al. *Improving and Generalizing Flow-Based Generative Models with
  Minibatch Optimal Transport* (OT-CFM). TMLR 2024.
  [arXiv:2302.00482](https://arxiv.org/abs/2302.00482).
- NVIDIA MAISI / `nv-generate-ct-rflow` and Cosmos-H surgical simulator:
  see Day189 (rectified flow used for synthetic CT and surgical video).
