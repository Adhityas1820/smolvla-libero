"""Turn lerobot-eval's eval_info.json into a Markdown success-rate table and
list the rollout videos (successes vs failures) so you can pick a few for the report.

    python scripts/summarize_eval.py outputs/eval/<run>
"""
import glob
import json
import os
import sys


def find(obj, key):
    """Yield every value stored under `key` anywhere in a nested JSON object."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from find(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from find(v, key)


def main():
    eval_dir = sys.argv[1]
    info_path = os.path.join(eval_dir, "eval_info.json")
    with open(info_path) as f:
        info = json.load(f)

    print(f"# Eval summary: `{eval_dir}`\n")
    overall = info.get("overall") or info.get("aggregated") or {}
    if overall:
        print("## Overall\n")
        for k in ("pc_success", "pc_success_ci95", "n_episodes", "avg_sum_reward", "eval_s"):
            if k in overall:
                print(f"- **{k}**: {overall[k]}")
        print()

    per_task = info.get("per_task") or []
    if per_task:
        print("## Per task\n\n| group | task_id | success % | n |\n|---|---|---|---|")
        for t in per_task:
            m = t.get("metrics", t)
            succ = m.get("successes") or []
            pc = 100 * sum(bool(s) for s in succ) / len(succ) if succ else m.get("pc_success", "?")
            pc = f"{pc:.1f}" if isinstance(pc, (int, float)) else pc
            print(f"| {t.get('task_group', '')} | {t.get('task_id', '')} | {pc} | {len(succ) or ''} |")
        print()

    if not overall and not per_task:
        vals = list(find(info, "pc_success"))
        print(f"pc_success values found: {vals}\n")

    vids = sorted(glob.glob(os.path.join(eval_dir, "**", "*.mp4"), recursive=True))
    print(f"## Rollout videos ({len(vids)})\n")
    for v in vids[:40]:
        print(f"- {os.path.relpath(v, eval_dir)}")


if __name__ == "__main__":
    main()
