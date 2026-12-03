r"""Plot training loss vs. step from a LeRobot train log.

    .venv\Scripts\python scripts\plot_loss.py [log] [out.png] [log_freq]

The log rounds `step:` and `smpl:` (e.g. "5K"), so the n-th loss line is taken as step n * log_freq
(vla.py train logs every 100 steps by default).
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/logs/train_smolvla_spatial.log")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/plots/train_loss.png")
log_freq = int(sys.argv[3]) if len(sys.argv) > 3 else 100

losses = [float(m.group(1)) for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
          if " step:" in line and (m := re.search(r" loss:([\d.]+)", line))]
steps = [(i + 1) * log_freq for i in range(len(losses))]

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.plot(steps, losses, color="#2563eb", linewidth=1.6)
ax.set_xlabel("Training step")
ax.set_ylabel("Loss (flow-matching MSE)")
ax.set_title("SmolVLA fine-tuning on LIBERO-Spatial (batch 32)")
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
for s in (5000, 10000, 15000, 20000):
    ax.axvline(s, color="#9ca3af", linewidth=0.8, linestyle="--")
ax.annotate(f"final {losses[-1]:.3f}", (steps[-1], losses[-1]), textcoords="offset points",
            xytext=(-60, 15), fontsize=9)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print(f"{len(steps)} points, steps {steps[0]}-{steps[-1]}, loss {losses[0]:.3f} -> {losses[-1]:.3f}; saved {out}")
