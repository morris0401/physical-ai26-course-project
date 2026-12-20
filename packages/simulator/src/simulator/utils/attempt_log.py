"""Attempt log and failure videos for state-machine collection (``generate.py --failure_dir``).

Failed attempts never enter the dataset. With ``--failure_dir DIR``:

- every attempt, successful or not, appends one JSON line to ``DIR/attempts.jsonl``: the seed,
  attempt number, success, whether an object fell, the state-machine phase it ended in, the task
  text, the light, and every object's start and end position (env-local, and in the storage-box
  frame with the evaluation's success region where the task has one);
- every failed attempt that was recorded becomes ``DIR/seed<S>_attempt<N>_env<E>.mp4``, the front
  and wrist cameras side by side at 30 fps, encoded by ffmpeg in the background.

Only the snapshot reads the simulator (IsaacLab is imported inside it), so the rest is testable on the host.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

EVAL_BOX_RANGES: dict[str, tuple[tuple[float, float], ...]] = {
    # eval/toy_blocks_collection_eval.py: every block root inside these ranges in the box frame (strict).
    "HCIS-ToyBlocksCollection-SingleArm-v0": ((-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11)),
}


def in_ranges(xyz, ranges) -> bool:
    return all(low < float(v) < high for v, (low, high) in zip(xyz, ranges))


def object_snapshot(env, object_names, box_name: str | None = None) -> dict[int, dict]:
    """``{env_id: {name: {"pos": env-local xyz, "box": xyz in the box frame}}}`` read from the scene now."""
    from isaaclab.utils.math import quat_apply_inverse

    origins = env.scene.env_origins
    box = None
    if box_name:
        try:
            box = env.scene[box_name]
        except KeyError:
            box = None
    out: dict[int, dict] = {i: {} for i in range(env.num_envs)}
    for name in object_names:
        try:
            obj = env.scene[name]
        except KeyError:
            continue
        pos_w = obj.data.root_pos_w
        local = (pos_w - origins).tolist()
        in_box = None
        if box is not None and name != box_name:
            in_box = quat_apply_inverse(box.data.root_quat_w, pos_w - box.data.root_pos_w).tolist()
        for i in range(env.num_envs):
            entry = {"pos": [round(v, 4) for v in local[i]]}
            if in_box is not None:
                entry["box"] = [round(v, 4) for v in in_box[i]]
            out[i][name] = entry
    return out


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def encode_failure_video(camera_dirs: list[Path], out_mp4: Path, fps: int, frames_root: Path) -> subprocess.Popen:
    """Encode the PNG frames in ``camera_dirs`` (front first, side by side) to ``out_mp4`` in the background,
    then delete ``frames_root``. ffmpeg errors go to ``<out_mp4>.log``, which is removed when empty."""
    dirs = sorted(camera_dirs, key=lambda p: ("wrist" in p.name, p.name))
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for d in dirs:
        cmd += ["-framerate", str(fps), "-i", str(d / "frame-%06d.png")]
    if len(dirs) > 1:
        cmd += ["-filter_complex", "".join(f"[{i}:v]" for i in range(len(dirs))) + f"hstack=inputs={len(dirs)},fps=30"]
    else:
        cmd += ["-vf", "fps=30"]
    cmd += ["-c:v", "libx264", "-crf", "25", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out_mp4)]
    log = out_mp4.with_suffix(".log")
    script = (
        f"nice -n 10 {shlex.join(cmd)} 2> {shlex.quote(str(log))} && rm -rf {shlex.quote(str(frames_root))}; "
        f"[ -s {shlex.quote(str(log))} ] || rm -f {shlex.quote(str(log))}"
    )
    return subprocess.Popen(["bash", "-c", script], stdout=subprocess.DEVNULL, start_new_session=True)
