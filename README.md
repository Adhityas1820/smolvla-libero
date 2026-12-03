# Track 1: SmolVLA on LIBERO-Spatial

This project fine-tunes **SmolVLA** (`lerobot/smolvla_base`, 450M parameters) on the **LIBERO-Spatial** demonstrations. It then evaluates the result in the LIBERO simulator and reports the success rate, with rollout videos.

It runs natively on **Windows** (laptop or desktop) and on **Colab**. Everything lives in this folder and uses relative paths, so the folder can be synced (Syncthing) or copied to Google Drive as-is.

## Layout

```
smolvla-libero/
├── scripts/vla.py             ← the one command you run (check / download / sim / train / eval / smoke)
├── scripts/sim_smoke_test.py  ← requirement 1: steps all 10 Spatial tasks, saves a video
├── scripts/summarize_eval.py  ← eval_info.json → success-rate table
├── setup/setup_windows.ps1    ← one-time setup per Windows PC
├── setup/setup_colab.sh       ← one-time setup on Colab / Linux
├── setup/patch_windows.py     ← Windows fixes (applied by the setup script)
├── notebooks/                 ← Colab notebook
├── models/smolvla_base/       ← pretrained SmolVLA (0.9 GB)
├── models/SmolVLM2-500M-Video-Instruct/  ← its vision-language backbone (1.9 GB)
├── data/libero/               ← lerobot/libero demonstrations, all 4 suites (1.8 GB)
├── data/REVISIONS.json        ← exact Hub commits of the above (for the report)
├── outputs/train/<job>/       ← checkpoints
├── outputs/eval/<run>/        ← success rate, per-task table, rollout videos
├── outputs/logs/              ← full training / eval logs
├── report/report.md           ← the write-up (results, failure mode, replanning sweep)
└── .venv/                     ← Python env: per machine, NOT synced
```

## First time on a new Windows PC (e.g. the desktop)

Wait for Syncthing to finish syncing `models/` and `data/`, then in PowerShell in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup\setup_windows.ps1
```

This needs Python 3.11+ on PATH. The script then:
- creates `.venv` with Python 3.12
- installs PyTorch (CUDA 12.8, which works on RTX 30xx and 50xx) and LeRobot 0.7.0 with SmolVLA
- installs the LIBERO simulator and applies the Windows fixes
- skips downloads that already exist

It takes about 10 minutes. It ends with a `check` report that should list your GPU with `bf16=True`.

## Workflow

Every command below is `.venv\Scripts\python scripts\vla.py <command>`.

| Step | Command | Notes |
|---|---|---|
| Check setup | `check` | Versions, GPU, files |
| **Req 1:** simulator | `sim` | → `outputs/sim_check/` |
| Pipeline test | `smoke` | 20 training steps + 1 eval episode (~10 min). Success will be 0%; this only proves the pipeline runs |
| **Req 2:** train | `train` | Defaults: fine-tune `smolvla_base`, Spatial demos only, 20k steps, batch 32, checkpoint every 5k |
| Resume | `train --resume` | Continues from the newest checkpoint |
| **Req 3:** evaluate | `eval` | Newest checkpoint, 10 episodes × 10 tasks, writes `summary.md` + videos |
| Evaluate one checkpoint | `eval --ckpt outputs/train/smolvla_spatial/checkpoints/010000/pretrained_model` | |

Useful options:
- `train`:
  - `--steps`, `--batch-size`, `--save-freq`, `--job-name`
  - `--all-suites` trains on all 40 LIBERO tasks
  - `--mode vlm` uses the LeRobot docs recipe: the action expert is trained from scratch
  - `--trackio` opens a live loss dashboard
  - `--dry-run` prints the exact `lerobot-train` command
- `eval`: `--episodes N` (per task), `--tasks 0,3`, `--seed`, `--dry-run`
- Any other `--flag=value` is passed straight through to `lerobot-train` or `lerobot-eval`.

### Which machine runs what
- **Laptop (RTX 3050 Ti, 4 GB):** simulator, smoke test, and small evals. It's too small for real training.
- **Desktop (RTX 5070 Ti, 16 GB):** the real `train` run, then `eval`. Batch 32 should fit, but this hasn't been tested on that GPU. If you hit CUDA out-of-memory, use `--batch-size 16`.
- **Colab:** the same commands via `notebooks/colab_smolvla_libero.ipynb`. Pick an L4 or A100.

Results land in `outputs/` and sync back to the laptop.

## Windows fixes (what `setup/patch_windows.py` does)

LeRobot's docs say LIBERO is Linux-only. On Windows it works with three fixes:
1. **MuJoCo DLL.** robosuite loads `mujoco.dll` from its own folder, so the DLL is copied there.
2. **Rendering.** robosuite forces Linux-only EGL rendering. That's turned off, and `MUJOCO_GL=glfw` is used instead.
3. **Checkpoint link.** LeRobot marks the newest checkpoint with a `last` symlink. Windows can't create symlinks without Developer Mode, and Syncthing doesn't sync them, so it falls back to a `LAST.txt` file. `vla.py` finds checkpoints by step number.

The runner also handles two more Windows issues itself:
- Eval runs environments in-process (`--eval.use_async_envs=false`).
- The `datasets` cache stays in `~/.cache/huggingface`, because cache paths inside a deep folder exceed Windows' 260-character limit.

## Troubleshooting
- **CUDA out of memory:** lower `--batch-size` (16, then 8).
- **Video decode errors:** add `--video-backend pyav`. torchcodec needs FFmpeg DLLs on Windows; the runner picks pyav automatically if torchcodec can't load.
- **`check` shows no GPU:** update the NVIDIA driver. RTX 50xx cards need a driver that supports CUDA 12.8+.
