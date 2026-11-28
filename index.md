---
title: Project 3 — Action Chunking and Reward-Guided Flow Matching
description: MSE and conditional flow-matching policies for PushT, plus a controlled reward-weighted fine-tuning study
---

**Name:** Julien Bourgeois

This project trains two action-chunking policies on the PushT task, then asks whether giving better-performing experience greater training weight improves a flow-matching policy. Part 1 is direct MSE regression. Part 2 is conditional flow matching. Part 3 is a controlled A/B/C study of reward-weighted flow-matching regression. Conclusions come from a 30-seed final test set, not from single videos.

The PDF of the same numbers is [report.pdf](report.pdf).

## Setup

CPU. Gymnasium PushT (`gym_pusht/PushT-v0`, `obs_type="state"`). Observation is 5-D (pusher xy, T xy, T angle). Action is a 2-D absolute pusher target in pixels. Action chunk length **K = 8**. Both policies are MLPs with three ReLU hidden layers of width **256** (MSE 137,232 params, flow 141,584). Batch 128, Adam lr 3×10⁻⁴, **100,000** updates each. Split seed 0, training seed 0. Flow sampling uses forward Euler with **N = 10** network steps (sampling steps, not pushes). Normalizer (per-dimension mean/std) is fit on training demonstrations only and frozen for every later part.

Reset-seed groups: validation `0–9`, final test `1000–1029`, Part 3 collection `2000–2024`.

**Credit.** Data and simulator follow the UC Berkeley CS 185/285 (Spring 2026) Assignment 1 setup: the 5-D state PushT demonstrations (Diffusion-Policy `pusht_cchi_v7_replay.zarr`, 206 episodes, 25,650 steps) and `gym_pusht`. The dataset loader, normalizer, MLPs, losses, samplers, training loops, evaluation helper (adapted to take explicit reset-seed and policy-noise-seed lists), and all experiments are my own code in `common.py`, `train.py`, `eval_12.py`, `part3.py`.

The primary simulator score is the mean of per-episode maximum rewards:

`R_e = max_t r_{e,t}`,  `Score = (1/E) Σ R_e`.

Success rate is reported separately from `info["is_success"]`. It is not the same as the score.

## Part 1: Action chunking with direct MSE regression

### Task 1: Prepare and inspect the demonstrations

Episode-level 80/20 split (seed 0): **165** training / **41** validation episodes. Valid chunks (all K=8 actions inside the same episode): **19,246** train, **4,962** validation. Tensor shapes: observations `[19246, 5]`, chunks `[19246, 8, 2]`, model output `[B, 8, 2]` (16 values).

![Demonstration episode: pusher path (blue), T start (gray), T end (dashed), target (green).](figures/demo.png)


One 2-D action is the absolute target `(x, y)` position, in pixels, that the pusher's PD controller is driven toward — not a force or joint command. A chunk `A_t = [a_t, …, a_{t+7}]` is the next 8 such targets. It must not cross an episode boundary because the actions after the last step of one demo belong to a different (reset) scene: they are unrelated to the current observation and would teach the policy actions that never followed it.

### Task 2: Train the MSE policy

`f_θ(o) ∈ R^{8×2}`. Loss is the mean over the 16 entries of `(f − A)²`, which is `(1/(2K))‖f−A‖_F²` on normalized chunks. Checkpoints every 5,000 updates; chosen by 10 validation rollouts (seeds 0–9; ties by validation loss): **step 55,000**. Training took **89 s**.

![MSE loss. Validation loss is lowest at step 5k and then rises (overfitting 165 demos), while validation rollout score fluctuates between 0.27 and 0.77 (best at 55k). Loss and task performance are not aligned, and 10-episode checkpoint selection is noisy.](figures/mse_loss.png)


Why MSE tends toward the conditional mean: the minimizer of `E‖f−A‖²` given `o` is `E[A|o]`. If two chunks are equally valid for similar observations (e.g. push the T around its left vs. its right side), the regressor outputs their average, which may be a chunk that is valid for neither. This is a tendency, not a guarantee: in this data the T state largely determines a good action, and the policy is replanned every 8 steps.

### Task 3: Evaluate

Final test seeds `1000–1029` (30 episodes, 300-step limit, no rendering):

| Policy | Score mean | std | Success | ms / episode |
| --- | --- | --- | --- | --- |
| MSE (Part 1) | 0.488 | 0.408 | 3.3% | 81 |
| Flow N=10 (Part 2) | 0.780 | 0.291 | 0.0% | 98 |


MSE score **0.488 ± 0.408**, success **3.3%** (1/30), ~81 ms/episode. The per-episode distribution is bimodal: 9 episodes have `R_e < 0.05` (the pusher moves to a spot and freezes — a visible failure mode an averaged chunk would produce) and 9 have `R_e > 0.9`; the median is 0.38.

![Rows: MSE best (seed 1013, R=1.0, success), MSE worst (1001, R=0), flow best (1022, R=0.93), flow worst (1028, R=0). Red cross = commanded target.](figures/rollouts_12.png)


Low imitation loss measures how close one-step-ahead chunks are to the demonstrator on demonstration states. Task performance is a closed-loop quantity: small errors push the T into states the demos never visited, they compound over 300 steps, and the score only rewards final coverage. Evidence here: MSE validation loss was lowest at 5k updates but the best rollouts came at 55k updates, and training loss kept falling while rollouts did not improve monotonically.

![MSE rollout on seed 1100.](figures/mse_seed1100.gif)

## Part 2: Conditional flow matching

### Task 1: Construct flow-matching examples

`A_τ = (1−τ)ε + τA`, `u = A − ε`, `v_θ(o, A_τ, τ)` with a 22-value input (5+16+1) and 16-value output. Numerical check:

- `A_τ` equals `ε` at `τ=0`: **True**
- `A_τ` equals `A` at `τ=1`: **True**
- velocity target shape `[64, 8, 2]`
- net input dim **22**, output shape `[64, 8, 2]`

At sampling time the network only receives `o`, the current noisy chunk, and `τ`. The clean chunk is never an input.

### Task 2: Train the velocity model

Per-chunk loss `(1/(2K))‖v − (A−ε)‖_F²`, averaged over the batch with fresh `ε`, `τ` each step. Same architecture, batch, optimizer and 100k updates as Part 1 (**103 s** vs **89 s**; the extra ~15% is the slightly larger input layer and noise generation). Checkpoint chosen by validation rollouts (seeds 0–9, policy noise seed 0): **step 80,000**. Validation loss uses fixed `ε`/`τ` so it is comparable across steps. The raw FM loss (~0.25) is **not** comparable to the MSE loss (~0.1): the targets differ, and FM loss has an irreducible floor because the same `(o, A_τ, τ)` can come from different `(ε, A)`.

![Flow-matching loss (train running mean, fixed-noise validation).](figures/flow_loss.png)


### Task 3: Generate chunks and compare

Fresh `Z_0 ∼ N(0,I)` at every query, forward Euler with N=10 network evaluations, `o` held fixed; the final chunk is denormalized, clipped and executed (K=8 pushes). Then the policy is re-queried.

Flow matching gets a clearly higher simulator score (**0.78 vs 0.49**, difference 0.29 with a std of ~0.3–0.4 per episode, i.e. standard error ~0.09 on 30 episodes, about 3 SE; a single trained model per method, one training seed) with ~20% more runtime. Flow has median `R_e` 0.93 and only 2/30 near-zero episodes (MSE: 9), but **0/30 successes**: it typically brings the T to coverage ~0.9 and then jitters near, but not past, the 0.95 success threshold (seed 1022, R=0.93), because each sampled chunk carries ~16 px of sample-to-sample variability. MSE succeeds more often (1/30) but fails completely more often. So the ranking depends on the metric: flow is better on mean score, MSE has the single best episodes. Conclusions are from the 30-seed set, not from single GIFs — on seed 1100 MSE R=0.93, flow R=0.00; one rollout contradicts the aggregate.

![Eight flow samples (colored) and the MSE chunk (black) from the same observation. Mean per-coordinate sample std 15.6 px. Variability alone does not prove all samples are useful.](figures/samples.png)


![Flow rollout on seed 1100.](figures/flow_seed1100.gif)

Supplementary (validation seeds only, 10 episodes, so very noisy): flow score vs integration steps N.

| N | val score | std | success | seconds |
| --- | --- | --- | --- | --- |
| 1 | 0.550 | 0.332 | 0% | 0.73 |
| 2 | 0.546 | 0.404 | 20% | 0.70 |
| 5 | 0.827 | 0.301 | 10% | 0.83 |
| 10 | 0.711 | 0.374 | 10% | 0.98 |
| 20 | 0.755 | 0.283 | 20% | 1.11 |
| 50 | 0.795 | 0.265 | 10% | 1.75 |


N=1 and 2 are clearly worse; beyond 5 differences are within noise, so **N=10 was kept unchanged for Part 3**.

## Part 3: Reward-weighted fine-tuning — a controlled study

**Research question:** Can a flow-matching policy improve when its better-performing experience receives greater training weight?

| Condition | Additional fine-tuning | Purpose |
| --- | --- | --- |
| A: Original Part 2 | None; weights remain frozen | Measures the starting policy |
| B: Equal-weight control | Collected data + demonstration replay; all collection weights are one | Controls for new experience and extra training |
| C: Reward-weighted | Same collected data, replay, and update budget; positive outcome weights | Tests the additional effect of weighting |

B is not simply the Part 2 result. C vs A includes new data and extra training. C vs B isolates the effect of reward weighting.

### Task 1: Collect rollouts

The frozen Part 2 checkpoint (step 80,000, N=10, K=8) ran 25 reset seeds (`2000–2024`) × 2 policy-noise seeds = **50** episodes, no rendering, 300-step limit.

- **13,721** environment steps, **1,691** retained complete chunks
- **49** incomplete final chunks discarded (300 is not a multiple of 8; their rewards still count in `R_e`)
- Collection time **4.4 s**
- Episode scores: mean **0.828**, std **0.263**, min 0.00, max 1.00
- Quantiles 10/25/50/75/90% = 0.39 / 0.85 / 0.92 / 0.99 / 1.00
- Success rate **24%**

Traceable pair: chunk #0 = episode 0 (reset seed 2000, noise seed 2000000); start observation `[144.0, 280.0, 152.4, 385.4, 3.3]`; executed actions from `[112.1, 292.2]` to `[67.5, 343.0]`; attached episode score **R_e = 0.951**.

Observations and actions were normalized with the frozen Part 2 statistics (not refit). The same collection file is used by both branches.

**Limitations of this feedback.** A high episode score does not prove that every action helped. Repeated initial conditions reduce, but do not eliminate, differences in starting difficulty. Uniform sampling over chunks also gives longer episodes more examples. Failed episodes run the full 300 steps and therefore contribute more chunks.

### Task 2: Fine-tune with positive reward-based weights

`u_j = min{exp(2 R_e), 5}`, `w_j = u_j / mean(u)`, computed once and treated as constants. Because the policy already scores high (median `R_e` 0.92), `exp(2R) ≥ 5` for `R_e ≥ 0.80`, so **76%** of chunks hit the cap. Normalized weights range **0.23–1.13** (mean 1); effective sample size fraction **0.93**. The weights are therefore not all equal (so there is a weighting signal) but weak: chunks from the worst ~24% of episodes get 0.2–0.9× weight and everything else about 1.1×.

Fine-tuning: B (`w=1`) and C (`w_j`) both start from the same Part 2 checkpoint, fresh Adam lr 10⁻⁴, **300** updates, 64 collected + 64 demonstration chunks per step, loss `0.5 L_new + 0.5 L_demo`, per-chunk error computed before weighting (detached weights), identical minibatch order and noise/time draws in B and C (generator seeded by the fine-tune seed). A is the untouched checkpoint. Three fine-tune seeds (0, 1, 2) were run, all reported. Fine-tuning cost ~0.3 s per branch (CPU).

![Left: collection episode scores. Middle: normalized chunk weights. Right: new-data loss while fine-tuning (seed 0).](figures/part3_collect.png)


This is **not** PPO or GRPO. There is no critic, no probability-ratio objective, and no group-relative advantages — only positive episode weights inside the existing flow-matching velocity-prediction loss, with a hard cap.

### Task 3: Compare A, B, and C

Final test seeds `1000–1029`. Nothing was tuned or selected on them. **"30-seed"** = one policy-noise draw per reset seed (the protocol minimum, same noise seeds as Part 2). **"5×30"** = additionally averaging 5 policy-noise replicates per reset seed (150 episodes) to cut sampling variance — the flow policy's score changes by ~0.1 between noise draws.

| Condition | 30-seed mean | std | succ. | 5×30 mean | std | succ. |
| --- | --- | --- | --- | --- | --- | --- |
| A original | 0.780 | 0.291 | 0% | 0.776 | 0.286 | 7.3% |
| B equal (ft seed 0) | 0.663 | 0.355 | 10% | 0.776 | 0.293 | 15.3% |
| B equal (ft seed 1) | 0.706 | 0.328 | 17% | 0.717 | 0.325 | 11.3% |
| B equal (ft seed 2) | 0.736 | 0.295 | 3% | 0.730 | 0.322 | 10.7% |
| C reward (ft seed 0) | 0.689 | 0.354 | 7% | 0.788 | 0.291 | 17.3% |
| C reward (ft seed 1) | 0.744 | 0.311 | 20% | 0.770 | 0.302 | 16.7% |
| C reward (ft seed 2) | 0.719 | 0.297 | 7% | 0.750 | 0.305 | 14.0% |


Pooled over the three fine-tune seeds (5×30 data):

- **A** 0.776 (success 7.3%)
- **B** 0.741 (seed means 0.776, 0.717, 0.730; success 12.4%)
- **C** 0.770 (seed means 0.788, 0.770, 0.750; success 16.0%)

Differences (bootstrap 95% CI over the 30 test reset seeds; captures starting-state difficulty but **not** fine-tune-seed variance):

- **C − B** = +0.028 [+0.001, +0.058]
- **C − A** = -0.007 [-0.044, +0.034]
- **B − A** = -0.035 [-0.073, +0.001]

Per fine-tune seed, C−B = +0.012 [-0.022, +0.044], +0.053 [+0.008, +0.099], +0.020 [-0.036, +0.087]: positive in all three seeds, but the interval excludes 0 in only one of them.

Costs (reported separately): collection **4.4 s** / 13,721 steps; fine-tuning ~0.3 s per branch; training from scratch ~100 s.

![Mean R_e (5×30 episodes) per condition; dots = fine-tune seeds.](figures/part3_compare.png)


![Same reset seed 1100 for A (R=0), B and C (both succeed). Bottom two rows: seed 1028, the seed with the largest C-vs-B gap, where B reaches R≈0.99 and C only ≈0.65.](figures/rollouts_3.png)


![Condition A on seed 1100.](figures/part3_A_seed1100.gif)

![Condition B (equal weight) on seed 1100.](figures/part3_B0_seed1100.gif)

![Condition C (reward-weighted) on seed 1100.](figures/part3_C0_seed1100.gif)

### Analysis and conclusion

1. **Extra data and training did not reliably help.** B is below A by 0.035 and C is statistically indistinguishable from A (−0.007). Success rate rose for both B and C (7% → 12–16%), which fits "push the T into the last few percent of coverage" from training on mostly successful collected rollouts, but this metric rests on 11–26 successes out of 150 per condition.

2. **C beat B on the pooled scores** (+0.028, CI just excludes 0) and in all three fine-tune seeds — the direction the hypothesis predicts — but the effect is small relative to policy-noise variance, comes from one Part 2 training checkpoint, three fine-tuning seeds and 30 reset seeds. I regard this as **weak, suggestive evidence** rather than a demonstrated improvement.

3. **Why the signal is weak.** With β=2 and cap 5 almost every chunk is capped, so reward weighting only down-weights the worst episodes by a modest factor. Weights are episode-level credit assignment, so a chunk in a failed episode may be good (and vice-versa). Both branches share a 50%-weight demonstration replay that anchors the policy. Only 300 updates at lr 10⁻⁴ were run. Held-out validation FM loss was almost unchanged (A 0.255, B/C 0.246–0.250), so none of the models moved far.

4. **Misleading factors.** `R_e` depends strongly on the reset configuration. Longer (failed) episodes contribute more chunks under uniform sampling. Per-seed behavior is highly variable: e.g. seed 1028 was fully solved by B and only partly by C, while seed 1100 flips from fail (A) to success (B, C). I did not tune β, the update budget or the replay mixing against the final test set.

**Conclusion.** The implementation is correct and the comparison controlled, but the evidence only weakly (and not conclusively) supports the hypothesis that reward weighting beats equal-weight fine-tuning, and does **not** show an improvement over the original Part 2 policy. Improvement was not required; a clear negative / inconclusive result is a valid outcome for this study.

## Reproducibility

From `code/`:

```text
python train.py mse 100000
python train.py flow 100000
python eval_12.py
python part3.py
python make_report.py
python ../report/build_site.py   # or: python -c "from pathlib import Path; import build_site; ..."
```

Python 3.14, torch 2.8, gym-pusht 0.1.8. Seeds: split 0, init/training 0, validation noise 123, fine-tune seeds 0–2, collection noise seeds `1000*reset_seed+{0,1}`. Checkpoints with normalizers are in `checkpoints/`. Runtimes are single CPU process, no rendering. Multiprocessing hung in this environment so evaluation is sequential; Part 1/2 checkpoint selection used 10 validation episodes per saved checkpoint.

Part 2 was trained once (one seed). Only Part 3 fine-tuning has three seeds. Disclose when conclusions rely on one trained checkpoint — they do for A, and for the Part 2 baseline that B and C start from.
