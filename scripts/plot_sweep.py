r"""Plot success rate vs n_action_steps from every finished replanning eval.

    .venv\Scripts\python scripts\plot_sweep.py

Reads outputs/eval/replan_<N>/eval_info.json (plus the two earlier hand runs for 25 and 50) and writes
outputs/plots/replan_sweep.png and replan_sweep.csv. Works on a partial sweep too.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_replan import EVAL, result_dir  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "plots"
WEAK = {4: "task 4: in the drawer", 5: "task 5: on the ramekin", 7: "task 7: on the stove"}

rows = []
for n in range(1, 51):
    d = result_dir(n)
    if d is None:
        continue
    info = json.loads((d / "eval_info.json").read_text(encoding="utf-8"))
    ov = info["overall"]
    per = {t["task_id"]: 100.0 * sum(t["metrics"]["successes"]) / len(t["metrics"]["successes"])
           for t in info["per_task"]}
    lo, hi = ov.get("pc_success_ci95", [None, None])
    rows.append({"n_action_steps": n, "success": ov["pc_success"], "ci_lo": lo, "ci_hi": hi,
                 "n_episodes": ov["n_episodes"], "eval_min": round(ov.get("eval_s", 0) / 60, 1),
                 **{f"task{k}": per.get(k) for k in range(10)}, "folder": d.name})
if not rows:
    sys.exit(f"No finished evals found under {EVAL}")

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "replan_sweep.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

x = [r["n_action_steps"] for r in rows]
fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
if all(r["ci_lo"] is not None for r in rows):
    ax.fill_between(x, [r["ci_lo"] for r in rows], [r["ci_hi"] for r in rows], color="#2563eb", alpha=0.12,
                    linewidth=0, label="95% interval (all tasks)")
ax.plot(x, [r["success"] for r in rows], "o-", color="#2563eb", linewidth=2.2, markersize=5,
        label="all 10 tasks", zorder=3)
for (k, label), color in zip(WEAK.items(), ["#d97706", "#db2777", "#7c3aed"]):
    ax.plot(x, [r[f"task{k}"] for r in rows], "o--", color=color, linewidth=1.2, markersize=3.5, alpha=0.85,
            label=label + " (10 episodes each)")
best = max(rows, key=lambda r: r["success"])
ax.annotate(f"{best['success']:.0f}% at {best['n_action_steps']}", (best["n_action_steps"], best["success"]),
            textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color="#1e3a8a")
ax.set_xlabel("n_action_steps (actions executed before the robot looks again; 20 per second)")
ax.set_ylabel("Success rate (%)")
ax.set_title("SmolVLA on LIBERO-Spatial: success vs. how often it replans (checkpoint 20k, 100 episodes per point)",
             fontsize=10)
ax.set_xlim(0, 51)
ax.set_ylim(0, 105)
ax.grid(True, alpha=0.3)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(fontsize=8, loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "replan_sweep.png")
print(f"{len(rows)} values plotted: {x}")
print(f"best {best['success']}% at n_action_steps={best['n_action_steps']}; saved {OUT / 'replan_sweep.png'}")
