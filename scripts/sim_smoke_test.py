"""Requirement 1: prove the LIBERO simulator runs.

Creates every task in a LIBERO suite, steps it with zero/random actions,
and writes an MP4 of the agentview camera for task 0. No policy involved.

    python scripts/sim_smoke_test.py --suite libero_spatial --out logs/sim_smoke
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--out", default="logs/sim_smoke")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    report = {"suite": args.suite, "mujoco_gl": os.environ.get("MUJOCO_GL"), "tasks": []}
    print(f"{args.suite}: {suite.n_tasks} tasks")

    for tid in range(suite.n_tasks):
        task = suite.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=args.res, camera_widths=args.res)
        env.seed(0)
        env.reset()
        init_states = suite.get_task_init_states(tid)
        obs = env.set_init_state(init_states[0])

        frames, t0 = [], time.time()
        rng = np.random.default_rng(tid)
        for _ in range(args.steps):
            action = np.zeros(7)
            action[:6] = rng.uniform(-0.3, 0.3, 6)
            obs, reward, done, info = env.step(action)
            if tid == 0:
                frames.append(obs["agentview_image"][::-1, ::-1])  # LIBERO images are upside-down
        fps = args.steps / (time.time() - t0)
        env.close()

        print(f"  [{tid}] ok  {fps:6.1f} steps/s  {task.language}")
        report["tasks"].append({"id": tid, "language": task.language, "steps_per_s": round(fps, 1)})

        if tid == 0:
            import imageio
            path = os.path.join(args.out, f"{args.suite}_task0_random.mp4")
            imageio.mimsave(path, frames, fps=20)
            print(f"  wrote {path}")

    with open(os.path.join(args.out, "sim_smoke.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("SIM OK")


if __name__ == "__main__":
    main()
