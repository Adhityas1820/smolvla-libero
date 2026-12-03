r"""Replanning sweep: evaluate one checkpoint at several n_action_steps values, then plot.

n_action_steps = how many of the 50 predicted actions the arm executes before it looks again.
Every run uses the same checkpoint, seed and episodes, so only that one setting changes.

    .venv\Scripts\python scripts\sweep_replan.py                    # spaced set (default)
    .venv\Scripts\python scripts\sweep_replan.py --values 1-50      # every value
    .venv\Scripts\python scripts\sweep_replan.py --values 1-50:3    # every 3rd value
    .venv\Scripts\python scripts\sweep_replan.py --values 4,6,12

Resumable: a value whose eval_info.json exists is skipped; a half-finished value is rerun from scratch.
Results: outputs/eval/replan_<N>/   Plot + table: outputs/plots/replan_sweep.png / .csv
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "outputs" / "eval"
CKPT = "outputs/train/smolvla_spatial/checkpoints/020000/pretrained_model"
SPACED = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50]
# Runs made by hand before the sweep existed (same checkpoint, seed 1000, 10 episodes per task).
EARLIER = {50: "smolvla_spatial_020000_n10_seed1000", 25: "replan25"}


def parse_values(text):
    if text is None:
        return SPACED
    out = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            rng, _, stride = part.partition(":")
            lo, hi = (int(x) for x in rng.split("-"))
            out.update(range(lo, hi + 1, int(stride or 1)))
        elif part:
            out.add(int(part))
    bad = [v for v in out if not 1 <= v <= 50]
    if bad:
        sys.exit(f"n_action_steps must be 1-50 (the model predicts 50 actions); got {bad}")
    return sorted(out)


def result_dir(n):
    """The folder holding a finished eval for n, or None."""
    for name in (f"replan_{n}", EARLIER.get(n)):
        if name and (EVAL / name / "eval_info.json").exists():
            return EVAL / name
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--values", help="e.g. 1-50, 1-50:2, 1,2,5,10 (default: %s)" % ",".join(map(str, SPACED)))
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--episodes", type=int, default=10, help="episodes per task")
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    values = parse_values(args.values)
    custom = args.ckpt != CKPT or args.episodes != 10 or args.seed != 1000

    todo = [n for n in values if custom or result_dir(n) is None]
    print(f"Sweep over n_action_steps = {values}")
    print(f"Already done: {[n for n in values if n not in todo]}   To run: {todo}", flush=True)

    for i, n in enumerate(todo, 1):
        name = f"replan_{n}" + (f"_ep{args.episodes}_seed{args.seed}" if custom else "")
        out = EVAL / name
        if out.exists() and not (out / "eval_info.json").exists():
            print(f"Removing half-finished {out}")
            shutil.rmtree(out)
        print(f"\n[{time.strftime('%H:%M:%S')}] ({i}/{len(todo)}) n_action_steps={n}  ->  outputs/eval/{name}",
              flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, "scripts/vla.py", "eval", "--ckpt", args.ckpt, "--name", name,
                              "--episodes", str(args.episodes), "--seed", str(args.seed),
                              f"--policy.n_action_steps={n}"], cwd=ROOT)
        if rc != 0:
            sys.exit(f"eval for n_action_steps={n} failed (exit {rc}); rerun the sweep to retry it")
        print(f"[{time.strftime('%H:%M:%S')}] n_action_steps={n} done in {(time.time() - t0) / 60:.1f} min",
              flush=True)

    if not custom:
        subprocess.check_call([sys.executable, "scripts/plot_sweep.py"], cwd=ROOT)


if __name__ == "__main__":
    main()
