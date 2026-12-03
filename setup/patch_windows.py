"""Make the LIBERO simulator (robosuite 1.4 + MuJoCo) run on Windows. Idempotent.

1. robosuite loads mujoco.dll from its own folder -> copy it there from the mujoco package.
2. robosuite forces Linux-only EGL rendering when MUJOCO_GPU_RENDERING is True -> set it False,
   so it uses GLFW/WGL (selected with MUJOCO_GL=glfw, which scripts/vla.py sets).
"""
import importlib.util
import pathlib
import shutil
import sys


def pkg_dir(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        sys.exit(f"{name} is not installed in {sys.executable}")
    return pathlib.Path(spec.submodule_search_locations[0])


if sys.platform != "win32":
    print("Not Windows; nothing to patch.")
    sys.exit(0)

mujoco_dir, robosuite_dir = pkg_dir("mujoco"), pkg_dir("robosuite")

dll_src, dll_dst = mujoco_dir / "mujoco.dll", robosuite_dir / "utils" / "mujoco.dll"
if not dll_dst.exists() or dll_dst.stat().st_size != dll_src.stat().st_size:
    shutil.copy2(dll_src, dll_dst)
    print(f"copied {dll_src.name} -> {dll_dst}")
else:
    print("mujoco.dll already in place")

macros = robosuite_dir / "macros.py"
text = macros.read_text()
if "MUJOCO_GPU_RENDERING = True" in text:
    macros.write_text(text.replace("MUJOCO_GPU_RENDERING = True", "MUJOCO_GPU_RENDERING = False"))
    print(f"set MUJOCO_GPU_RENDERING = False in {macros}")
else:
    print("robosuite GPU-rendering flag already off")

# 3. LeRobot marks the newest checkpoint with a `last` symlink. Windows can't create symlinks
#    without Developer Mode (and Syncthing doesn't sync them), so fall back to a LAST.txt file.
#    scripts/vla.py finds checkpoints by step number and never needs the link.
train_utils = pkg_dir("lerobot") / "common" / "train_utils.py"
text = train_utils.read_text()
old = "    last_checkpoint_dir.symlink_to(relative_target)\n"
new = ("    try:\n"
       "        last_checkpoint_dir.symlink_to(relative_target)\n"
       "    except OSError:  # patched by setup/patch_windows.py\n"
       "        (checkpoint_dir.parent / 'LAST.txt').write_text(str(relative_target))\n")
if old in text:
    train_utils.write_text(text.replace(old, new))
    print(f"patched checkpoint symlink fallback in {train_utils}")
elif "patched by setup/patch_windows.py" in text:
    print("checkpoint symlink fallback already patched")
else:
    print(f"WARNING: could not find symlink code in {train_utils}; checkpoint saving may fail")
