# SmolVLA + LIBERO

## Untrained baseline (stock)

### Stock SmolVLA on LIBERO: 0 / 100

**What was run:** the downloaded `smolvla_base`, weights untouched, same eval as the trained model (10 tasks x 10 episodes, seed 1000).

**What had to change first (no structural change):**

- **The prompt's state slot:** config said 6 numbers + 3 cameras (SO-100). LIBERO gives 8 + 2 cameras, so the config was set to 8 + 2. Weights unchanged.
- **Normalization stats:** LIBERO's action mean/std had to be saved with the model. Done with 1 training step at lr 1e-30. All 500 weight tensors checked bit-identical to the download.

**Result: 0%** (95% interval 0-3.7%). In every video the arm lifts and twists above the table and never reaches a bowl.

**Why:** the weights still speak SO-100's action language (6 joint targets). LIBERO reads the first 7 output numbers as Franka hand moves + gripper, so the actions are meaningless here.

**Takeaway:** pretraining alone does not transfer to a new robot. Fine-tuning on LIBERO demos teaches the new action language: **0% -> 72%**.

---

## Training V1

![Training loss](images/train_loss.png)

---

## Eval results

### Overall

- **pc_success**: 72.0
- **pc_success_ci95**: [62.51197129007884, 79.8603147888138]
- **n_episodes**: 100
- **avg_sum_reward**: 0.72
- **eval_s**: 530.9463713169098

### Per task

| group | task_id | success % | n |
|---|---|---|---|
| libero_spatial | 0 | 90.0 | 10 |
| libero_spatial | 1 | 80.0 | 10 |
| libero_spatial | 2 | 90.0 | 10 |
| libero_spatial | 3 | 80.0 | 10 |
| libero_spatial | 4 | 50.0 | 10 |
| libero_spatial | 5 | 50.0 | 10 |
| libero_spatial | 6 | 90.0 | 10 |
| libero_spatial | 7 | 40.0 | 10 |
| libero_spatial | 8 | 80.0 | 10 |
| libero_spatial | 9 | 70.0 | 10 |

---

## Analysis

It looks like the model overall did a good job. It really struggled in tasks 4 5 and 7.

```json
{
  "libero_spatial_0": "pick up the black bowl between the plate and the ramekin and place it on the plate",
  "libero_spatial_1": "pick up the black bowl next to the ramekin and place it on the plate",
  "libero_spatial_2": "pick up the black bowl from table center and place it on the plate",
  "libero_spatial_3": "pick up the black bowl on the cookie box and place it on the plate",
  "libero_spatial_4": "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
  "libero_spatial_5": "pick up the black bowl on the ramekin and place it on the plate",
  "libero_spatial_6": "pick up the black bowl next to the cookie box and place it on the plate",
  "libero_spatial_7": "pick up the black bowl on the stove and place it on the plate",
  "libero_spatial_8": "pick up the black bowl next to the plate and place it on the plate",
  "libero_spatial_9": "pick up the black bowl on the wooden cabinet and place it on the plate"
}
```

It looks like the model struggles when the starting point is at some weird place.

Looking at videos:

1) If the model misses the bowl it **doesn't self correct** but instead acts like it has it finishes the movement then gets lost.

2) For task 4 in almost every single failed attempt the rim of the cabinet caused it to miss.

3) This is also shown a lot in 5 too. A lack of self correcting seems to be the biggest issue.

![Task 4](images/task4_cabinet_rim.png)

### Potential solutions

- See more | Plan less - > reduce planning transformer from 50 to 25 maybe even less. (eval only)
- Have a larger parent model first plan it and give the smaller model subtasks: First pick up bowl -> verify bowl is picked up. -> place on plate -> verify bowl is on plate.

---

## Implementation of solution 1

### Explanation

#### Initial test

I first did a trail run with --policy.n_action_steps=25 and --policy.n_action_steps=10. Both produced 79.

#### The full sweep

**What changes:** `n_action_steps` = how many of the 50 predicted actions the arm runs before it looks again (20 actions = 1 s). The model still predicts 50 every time; the rest are thrown away.

**Why it should help:** in the videos the robot misses the bowl and keeps going, because it is blind for 2.5 s at the default of 50. Looking more often lets it see the miss sooner.

**How it was run:** I told Claude to write a script that goes through every even value from 2 to 50 and then plots the result.

- `scripts/sweep_replan.py` evaluates the 20k checkpoint at each value, same seed 1000, so all 25 runs use the same 100 starting scenes (10 tasks x 10 episodes). Only `n_action_steps` changes.
- It ran as one GPU-queue task (`SmolvlaSweep.sh`), 24 new evals, ~8 min each.
- `scripts/plot_sweep.py` made the graph from the results.

```powershell
.venv\Scripts\python scripts\sweep_replan.py --values 2-50:2
```

### Results

![Success rate vs n_action_steps, 2 to 50](images/replan_sweep.png)

### What the sweep shows

- **Default (50): 72%.** Looking again every **4-30 actions: 75-84%** (average **78.8%**). From **34 up: 71-75%** (average 72.0%).
- **Best single point: 84% at 12**, but each point is +/-8, so 4-24 are all about the same. Picked on the same 100 scenes, so slightly optimistic.
- **Too often hurts: 2 gives 68%.** Likely because each new chunk starts from fresh noise, so back-to-back chunks can disagree and the arm hesitates.
- **Stove (task 7): 40% -> 80-100%** at 24 or less (mostly 100%). **Drawer (task 4): 50% -> 70-100%** at 4-18 (mostly 90%). Seeing the miss sooner fixes these.
- **Ramekin (task 5) stays 10-50% at every value.** Replanning does not fix it: a different failure (the grasp itself), and the demos never show a recovery.
- n = 10 gave 79% again, the same as the hand run: same seed reproduces.

---

Code, logs and videos: https://github.com/Adhityas1820/smolvla-libero

**AI use.** I used Claude (Anthropic) as a coding assistant. It set up the environment, including the Windows fixes for LIBERO and the `vla.py` wrapper around LeRobot's train/eval commands. It also wrote the sweep and plotting scripts, and drafted some of the report's explanatory text. I ran the training and evaluations. I watched the rollout videos and identified the failure mode (no self-correction after a missed grasp, especially at the cabinet rim in task 4). Both improvement ideas were mine: replanning more often (tested here) and a planner model that breaks the task into checked subtasks (future work).
