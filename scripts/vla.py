"""Single entry point for the SmolVLA + LIBERO-Spatial project. Works on Windows, Linux and Colab.

    python scripts/vla.py check                  # environment + files report
    python scripts/vla.py download               # models, dataset, simulator assets -> this folder
    python scripts/vla.py sim                    # Req 1: run the LIBERO simulator, save a video
    python scripts/vla.py train [options]        # Req 2: fine-tune SmolVLA
    python scripts/vla.py eval  [options]        # Req 3: success rate + rollout videos
    python scripts/vla.py smoke                  # tiny train + 1-episode eval to test the pipeline

Everything runs from the project root with relative paths, so the folder can be synced/copied
between machines (laptop, desktop, Google Drive/Colab) as-is. Run `<cmd> --help` for options.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

# ---- Project layout (relative to ROOT) ------------------------------------------------------
BASE_MODEL = "models/smolvla_base"                    # lerobot/smolvla_base
VLM_BACKBONE = "models/SmolVLM2-500M-Video-Instruct"  # HuggingFaceTB/SmolVLM2-500M-Video-Instruct
DATASET_REPO = "lerobot/libero"
DATASET_DIR = "data/libero"
OUT = Path("outputs")
LOGS = OUT / "logs"

DOWNLOADS = [  # (hub repo, repo type, local dir)
    ("lerobot/smolvla_base", "model", BASE_MODEL),
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "model", VLM_BACKBONE),
    (DATASET_REPO, "dataset", DATASET_DIR),
]

# LIBERO camera names -> the camera slots smolvla_base was pretrained with.
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
SPATIAL_TASK = re.compile(r"^pick up the black bowl .* and place it on the plate$")


# ---- Environment ----------------------------------------------------------------------------
def setup_env() -> dict:
    env = os.environ.copy()
    # Models and the dataset live in this folder (models/, data/). Only the `datasets` library's
    # per-machine parquet cache uses the default ~/.cache/huggingface: its lock-file names embed
    # the cache path and exceed Windows' 260-char limit if the cache sits inside a deep folder.
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if sys.platform == "win32":
        env.setdefault("MUJOCO_GL", "glfw")
        # LIBERO's config holds absolute, machine-specific paths: keep it inside the unsynced venv.
        env.setdefault("LIBERO_CONFIG_PATH", str(Path(sys.prefix) / "libero_config"))
    else:
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", env["MUJOCO_GL"])
    os.environ.update(env)
    ensure_libero_config(env)
    return env


def ensure_libero_config(env):
    cfg_dir = Path(env.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    if (cfg_dir / "config.yaml").exists():
        return
    cfg_dir.mkdir(parents=True, exist_ok=True)
    # First import asks an interactive question; answer "N" (use default paths).
    subprocess.run([sys.executable, "-c", "import libero.libero"], input=b"N\n", env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def lerobot_cli(name: str) -> str:
    exe = Path(sys.executable).parent / (name + (".exe" if sys.platform == "win32" else ""))
    return str(exe) if exe.exists() else (shutil.which(name) or name)


def video_backend() -> str:
    try:
        import torchcodec.decoders  # noqa: F401  (needs FFmpeg DLLs on Windows)
        return "torchcodec"
    except Exception:
        return "pyav"


def run_logged(cmd: list[str], log_name: str, env: dict) -> int:
    """Run a command, streaming output to the console and to outputs/logs/<log_name>."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / log_name
    with open(log_path, "a", encoding="utf-8") as log:
        header = f"\n# {datetime.now().isoformat(timespec='seconds')}\n# {subprocess.list2cmdline(cmd)}\n"
        print(header, end="")
        log.write(header)
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = proc.wait()
        log.write(f"# exit code {rc}\n")
    print(f"\n[log] {log_path}")
    return rc


# ---- Commands -------------------------------------------------------------------------------
def cmd_check(args, env):
    import importlib.metadata as md

    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return "MISSING"

    print(f"python      {sys.version.split()[0]}  ({sys.executable})")
    for p in ("torch", "lerobot", "transformers", "hf-libero", "robosuite", "mujoco", "torchcodec", "av"):
        print(f"{p:<11} {ver(p)}")
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU         {p.name}, {p.total_memory / 2**30:.1f} GB, sm_{p.major}{p.minor}, "
                  f"bf16={torch.cuda.is_bf16_supported()}")
        else:
            print("GPU         none visible to PyTorch")
    except Exception as e:
        print(f"torch error {e}")
    print(f"video       {video_backend()}")
    print(f"MUJOCO_GL   {env['MUJOCO_GL']}")
    for _, _, d in DOWNLOADS:
        p = Path(d)
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**30 if p.exists() else 0
        print(f"{'ok' if size else 'MISSING':<11} {d}  ({size:.2f} GB)")
    assets = Path.home() / ".cache" / "libero" / "assets"
    print(f"{'ok' if assets.exists() else 'MISSING':<11} {assets} (LIBERO 3D assets, per machine)")


def cmd_download(args, env):
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    revisions = {}
    for repo, rtype, local in DOWNLOADS:
        print(f"== {repo} -> {local}")
        info = api.repo_info(repo, repo_type=rtype)
        # Skip ONNX/GGUF exports (5+ GB in the SmolVLM2 repo); PyTorch only needs safetensors.
        snapshot_download(repo, repo_type=rtype, local_dir=local, revision=info.sha,
                          ignore_patterns=["onnx/*", "*.onnx", "*.gguf", "*.gif"])
        revisions[repo] = info.sha
    Path("data").mkdir(exist_ok=True)
    Path("data/REVISIONS.json").write_text(json.dumps(revisions, indent=2))
    print("== LIBERO simulator assets")
    subprocess.run([sys.executable, "-c",
                    "from libero.libero import get_libero_path; print(get_libero_path('assets'))"],
                   env=env, check=True)
    print("Downloads complete. Pinned revisions in data/REVISIONS.json")


def cmd_sim(args, env):
    cmd = [sys.executable, "scripts/sim_smoke_test.py", "--suite", "libero_spatial",
           "--out", str(OUT / "sim_check")]
    sys.exit(run_logged(cmd, "sim_check.log", env))


def spatial_episodes() -> list[int]:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    import pyarrow.parquet as pq

    meta = LeRobotDatasetMetadata(DATASET_REPO, root=DATASET_DIR)
    spatial_ids = {int(idx) for task, idx in meta.tasks["task_index"].items()
                   if SPATIAL_TASK.match(task.strip().lower())}
    # Episode -> task lives in the per-frame table (episode_index, task_index columns).
    out = set()
    for f in sorted(Path(DATASET_DIR, "data").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "task_index"]).to_pandas().drop_duplicates()
        out.update(int(e) for e, ti in zip(t.episode_index, t.task_index) if int(ti) in spatial_ids)
    if len(spatial_ids) != 10 or not out:
        sys.exit(f"Expected 10 LIBERO-Spatial tasks, found {len(spatial_ids)} tasks / {len(out)} episodes.")
    return sorted(out)


LIBERO_INPUT_FEATURES = {
    "observation.state": {"type": "STATE", "shape": [8]},
    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
}


def prepare_base_model():
    """smolvla_base declares SO-100 inputs (6-D state, 3 cameras). When fine-tuning, LeRobot keeps
    the pretrained input spec, so the checkpoint would then fail lerobot-eval's shape check on LIBERO
    (8-D state, 2 cameras). Rewrite the spec once; the weights are unaffected (state is zero-padded
    to max_state_dim=32 and cameras are just extra image tokens). Original kept as config.original.json."""
    cfg_path = Path(BASE_MODEL) / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("input_features") == LIBERO_INPUT_FEATURES:
        return
    backup = cfg_path.with_name("config.original.json")
    if not backup.exists():
        shutil.copy2(cfg_path, backup)
    cfg["input_features"] = LIBERO_INPUT_FEATURES
    cfg_path.write_text(json.dumps(cfg, indent=4))
    print(f"Set LIBERO input features in {cfg_path} (original: {backup.name})")


def train_dir(job):
    return OUT / "train" / job


def latest_checkpoint(job) -> Path | None:
    """Newest checkpoint by step number (doesn't rely on LeRobot's `last` symlink)."""
    ck = train_dir(job) / "checkpoints"
    steps = sorted((p for p in ck.glob("*") if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    return steps[-1] / "pretrained_model" if steps else None


def cmd_train(args, env):
    run_dir = train_dir(args.job_name)
    log = f"train_{args.job_name}.log"
    if args.resume:
        last = latest_checkpoint(args.job_name)
        cfg = last / "train_config.json" if last else run_dir / "checkpoints"
        if not cfg.exists() or cfg.is_dir():
            sys.exit(f"No checkpoint to resume: {cfg}")
        sys.exit(run_logged([lerobot_cli("lerobot-train"), f"--config_path={cfg.as_posix()}",
                             "--resume=true"], log, env))
    if run_dir.exists():
        if not args.overwrite:
            sys.exit(f"{run_dir} exists. Use --resume, --overwrite, or a new --job-name.")
        shutil.rmtree(run_dir)

    cmd = [
        lerobot_cli("lerobot-train"),
        f"--dataset.repo_id={DATASET_REPO}",
        f"--dataset.root={DATASET_DIR}",
        f"--dataset.video_backend={args.video_backend or video_backend()}",
        f"--output_dir={run_dir.as_posix()}",
        f"--job_name={args.job_name}",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--save_freq={args.save_freq}",
        f"--log_freq={args.log_freq}",
        f"--num_workers={args.num_workers}",
        f"--seed={args.seed}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--policy.vlm_model_name={VLM_BACKBONE}",
        f"--trackio.enable={'true' if args.trackio else 'false'}",
    ]
    if args.num_workers == 0:
        cmd.append("--persistent_workers=false")
    if args.mode == "base":
        prepare_base_model()
        cmd += [f"--policy.path={BASE_MODEL}", f"--rename_map={json.dumps(RENAME_MAP)}"]
    else:
        cmd += ["--policy.type=smolvla", "--policy.load_vlm_weights=true"]
    if not args.all_suites:
        eps = spatial_episodes()
        print(f"Training on {len(eps)} LIBERO-Spatial episodes")
        cmd.append(f"--dataset.episodes={json.dumps(eps, separators=(',', ':'))}")
    cmd += args.extra
    if args.dry_run:
        print(subprocess.list2cmdline(cmd))
        return
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"{args.job_name}_args.json").write_text(json.dumps(vars(args), indent=2))
    sys.exit(run_logged(cmd, log, env))


def cmd_eval(args, env):
    ckpt = Path(args.ckpt) if args.ckpt else latest_checkpoint(args.job_name)
    if ckpt is None or not ckpt.exists():
        sys.exit(f"Checkpoint not found for job '{args.job_name}': {ckpt}")
    step = ckpt.parent.name if ckpt.name == "pretrained_model" else ckpt.name
    name = args.name or f"{args.job_name}_{step}_n{args.episodes}_seed{args.seed}"
    eval_dir = OUT / "eval" / name
    cmd = [
        lerobot_cli("lerobot-eval"),
        f"--policy.path={ckpt.as_posix()}",
        "--policy.device=cuda",
        "--env.type=libero",
        "--env.task=libero_spatial",
        f"--eval.n_episodes={args.episodes}",
        f"--eval.batch_size={args.batch or args.episodes}",
        "--env.max_parallel_tasks=1",
        f"--seed={args.seed}",
        f"--output_dir={eval_dir.as_posix()}",
        f"--rename_map={json.dumps(RENAME_MAP)}",
        # Subprocess envs + OpenGL contexts are fragile on Windows; run envs in-process there.
        f"--eval.use_async_envs={'false' if sys.platform == 'win32' else 'true'}",
    ]
    if args.tasks:
        cmd.append(f"--env.task_ids=[{args.tasks}]")
    cmd += args.extra
    if args.dry_run:
        print(subprocess.list2cmdline(cmd))
        return
    rc = run_logged(cmd, f"eval_{name}.log", env)
    if rc == 0:
        res = subprocess.run([sys.executable, "scripts/summarize_eval.py", str(eval_dir)],
                             env=env, capture_output=True, text=True)
        print(res.stdout)
        (eval_dir / "summary.md").write_text(res.stdout, encoding="utf-8")
    sys.exit(rc)


def cmd_smoke(args, env):
    py = [sys.executable, "scripts/vla.py"]
    steps = [
        py + ["train", "--job-name", "smoke", "--overwrite", "--steps", str(args.steps),
              "--batch-size", str(args.batch_size), "--save-freq", str(args.steps), "--log-freq", "5",
              "--num-workers", "0"],
        py + ["eval", "--job-name", "smoke", "--episodes", "1", "--tasks", "0", "--name", "smoke"],
    ]
    for c in steps:
        rc = subprocess.run(c, env=env).returncode
        if rc != 0:
            sys.exit(f"smoke step failed ({rc}): {subprocess.list2cmdline(c)}")
    print("SMOKE OK (expect ~0% success after a few steps; this only proves the pipeline runs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("download")
    sub.add_parser("sim")

    t = sub.add_parser("train", help="fine-tune SmolVLA; unknown flags pass through to lerobot-train")
    t.add_argument("--mode", choices=["base", "vlm"], default="base",
                   help="base: fine-tune lerobot/smolvla_base (default). vlm: train action expert from scratch on the SmolVLM2 backbone (LeRobot LIBERO docs recipe)")
    t.add_argument("--job-name", default="smolvla_spatial")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--save-freq", type=int, default=5000)
    t.add_argument("--log-freq", type=int, default=100)
    t.add_argument("--num-workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=1000)
    t.add_argument("--all-suites", action="store_true", help="train on all 40 LIBERO tasks instead of Spatial only")
    t.add_argument("--video-backend", choices=["torchcodec", "pyav"])
    t.add_argument("--trackio", action="store_true", help="live loss dashboard (LeRobot's built-in tracker)")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--overwrite", action="store_true")
    t.add_argument("--dry-run", action="store_true", help="print the lerobot-train command and exit")

    e = sub.add_parser("eval", help="evaluate on LIBERO-Spatial; unknown flags pass through to lerobot-eval")
    e.add_argument("--job-name", default="smolvla_spatial")
    e.add_argument("--ckpt", help="checkpoint dir, e.g. outputs/train/<job>/checkpoints/010000/pretrained_model (default: newest)")
    e.add_argument("--episodes", type=int, default=10, help="episodes per task")
    e.add_argument("--batch", type=int, help="parallel envs (default = episodes)")
    e.add_argument("--tasks", help="comma-separated task ids, e.g. 0,3 (default: all 10)")
    e.add_argument("--seed", type=int, default=1000)
    e.add_argument("--name", help="output folder name under outputs/eval")
    e.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("smoke")
    s.add_argument("--steps", type=int, default=20)
    s.add_argument("--batch-size", type=int, default=2)

    args, extra = ap.parse_known_args()
    if extra and args.cmd not in ("train", "eval"):
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    args.extra = extra
    env = setup_env()
    {"check": cmd_check, "download": cmd_download, "sim": cmd_sim, "train": cmd_train,
     "eval": cmd_eval, "smoke": cmd_smoke}[args.cmd](args, env)


if __name__ == "__main__":
    main()
