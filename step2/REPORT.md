# Step 2 — PPO pre-training and frozen-policy test

**Status:** done. Pilot checkpoint passed (seed 0 frozen at 1M steps: 87% success on 100 held-out
training layouts; bar 60%). Ten seeds trained to 2,002,944 steps each.

## Training

PPO (Stable-Baselines3 2.9.2, PyTorch 2.16.0 on CPU): 2 hidden layers of 128 for policy and value, learning rate 3e-4,
γ 0.99, GAE λ 0.95, 4 environments × 1,024 steps per update, batch 256, 10 epochs. Reward as in Step 1. Training used
random sparse and dense layouts only (layout seeds ≥ 1,000,177; evaluation uses seeds 0–49).
181,571 training episodes were logged. Each seed took 14–31 min of one CPU core for its last
stretch (seeds 0 and 1 resumed from their 1M-step pilot checkpoints).

![PPO learning curve](fig_s2a_learning_curve.png)

PPO learning curve. Share of training episodes that reached the goal, per 100k-step window, for 10 seeds (grey) and
their mean (blue). Actions are sampled (training noise on) on a mix of sparse and dense layouts. The mean is
0.551 in the first window, 0.883 at 1M steps and 0.884 at 2M steps.

## Frozen test on the DWA layouts

Each seed's final policy, with deterministic actions, on the same 50 layouts per family that DWA drove (seeds 0–49).

![Frozen PPO versus DWA](fig_s2b_frozen_vs_dwa.png)

Frozen PPO against DWA by family. (a) Share of 50 layouts where the robot reached the goal; (b) share where it
crashed. Blue points: one PPO seed each; blue bar: mean of 10 seeds; orange diamond: DWA with a Wilson 95% interval.
The dashed line separates the training families from the unseen ones.

| Family | PPO success (mean ± SD, 10 seeds) | DWA success | PPO crash | DWA crash | PPO timeout | DWA timeout | Only PPO / only DWA reached |
|---|---|---|---|---|---|---|---|
| Sparse (training) | 97% ± 1 | 100% | 3% ± 1 | 0% | 0% | 0% | 0% / 3% |
| Dense (training) | 75% ± 4 | 76% | 25% ± 4 | 12% | 0% | 12% | 12% / 14% |
| Clutter | 65% ± 6 | 78% | 35% ± 5 | 10% | 0% | 12% | 8% / 21% |
| Zig-zag corridor | 6% ± 5 | 16% | 91% ± 6 | 0% | 3% | 84% | 4% / 14% |
| Dead-end trap | 32% ± 17 | 30% | 67% ± 18 | 4% | 1% | 66% | 17% / 15% |
| Moving obstacles | 38% ± 5 | 46% | 62% ± 5 | 54% | 0% | 0% | 12% / 20% |
| Slippery floor | 76% ± 6 | 30% | 24% ± 6 | 68% | 0% | 2% | 51% / 5% |
| Low obstacles | 46% ± 4 | 44% | 54% ± 4 | 56% | 0% | 0% | 16% / 13% |

The last column counts (seed, layout) pairs out of 500 per family where one controller reached the goal and the other
did not. Per-episode results, with DWA's outcome on the same layout, are in `step2/frozen_eval.csv`.

Over all eight families the frozen policies reached the goal in 50–57% of layouts
(mean 54%); DWA reached it in 52%.

What this shows, descriptively (formal tests come once all arms exist):
- Frozen PPO almost never times out; where it fails, it crashes. DWA fails more often by timing out.
- PPO matches DWA on dense training layouts in success (75% vs 76%) but crashes twice as often (25% vs 12%).
- On unseen families PPO is better only on the slippery floor (76% vs 30%) and similar on low obstacles and dead ends;
  it is worse in clutter, corridors and among moving obstacles.
- The dead-end family varies most between seeds (SD 17 points).

For the study this is the starting point it needs: a frozen learned policy that crashes often in unknown environments,
so the next step can measure whether learning on the job reduces those crashes, and at what cost.

## Checks

- No training layout used an evaluation seed (smallest training layout seed 1,000,177).
- Resume: seeds 0 and 1 continued from 1,003,520 to 2,002,944 steps; logged episode steps add up to 2.0M per seed.
- No NaN returns. No collapse: each seed's last 200k-step training success is within 5 points of its best 200k window.
- Seeds differ: smallest distance between two seeds' weight vectors 71.44; two seeds agree on
  64–85% of layout outcomes.
- A resumed run continues the same weights and step count, but the environments' random streams restart, so it is
  not bit-identical to an uninterrupted run.

## Limits

- Robot numbers are still placeholders from Step 1.
- One reward and one set of PPO settings; no tuning beyond the pilot.
- The learning curve uses sampled actions on training layouts; the frozen test uses deterministic actions.
