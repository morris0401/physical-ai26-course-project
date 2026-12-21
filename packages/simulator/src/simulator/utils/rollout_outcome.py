"""Per-object outcome and episode videos for ``scripts/rollout.py``.

Outcome (always on): every episode line of the rollout log gets an ``outcome`` entry,

    {"steps": 2210, "objects": {"green_block": {"in_box": false, "ever_in_box": false,
                                                "lifted_m": 0.004, "end_box": [x, y, z]}, ...}}

``in_box`` is each object against the task's success region (the ranges of its ``success`` term, in the
frame of the fixed object that term names, such as the storage box). IsaacLab resets an env inside the
step that ends its episode, so the end state is the last one read before that step: for a failed episode
that is one step before the time out; a succeeded episode has every object in the region by definition.
``ever_in_box`` says whether the object was in the region at any read, and ``lifted_m`` how far its root
rose above its start height at most. The comparison (``store.py compare``) ignores ``outcome``.

Videos (``--video_dir``): the front and wrist cameras side by side, one mp4 per counted episode, piped to
ffmpeg while the episode runs and renamed to ``<log stem>_ep<NNN>_<status>.mp4`` when it ends.

Only ``read_object_offsets`` touches the simulator (torch and IsaacLab are imported inside it), so the
rest is testable on the host.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SuccessRegion:
    frame_name: str
    object_names: tuple[str, ...]
    ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


def success_region(env_cfg) -> SuccessRegion | None:
    """The region of a ``success`` term with ``x_range``/``y_range``/``z_range`` params, or None.

    The frame is the ``*_cfg`` param whose entity is one of the task's ``fixed_object_names``; every other
    ``*_cfg`` param is an object that must lie in the region.
    """
    term = getattr(getattr(env_cfg, "terminations", None), "success", None)
    params = getattr(term, "params", None) or {}
    if not all(k in params for k in ("x_range", "y_range", "z_range")):
        return None
    fixed = set(getattr(env_cfg, "fixed_object_names", []) or [])
    frame, objects = None, []
    for key, value in params.items():
        name = getattr(value, "name", None)
        if not key.endswith("_cfg") or not isinstance(name, str):
            continue
        if name in fixed and frame is None:
            frame = name
        else:
            objects.append(name)
    if frame is None or not objects:
        return None
    ranges = tuple((float(lo), float(hi)) for lo, hi in (params["x_range"], params["y_range"], params["z_range"]))
    return SuccessRegion(frame, tuple(objects), ranges)


def in_region(offsets: np.ndarray, ranges) -> np.ndarray:
    """Strictly inside ``ranges`` on every axis, the same test as the eval's success term; shape ``offsets[..., 0]``."""
    lo = np.array([r[0] for r in ranges], dtype=float)
    hi = np.array([r[1] for r in ranges], dtype=float)
    return np.all((offsets > lo) & (offsets < hi), axis=-1)


def read_object_offsets(env, region: SuccessRegion) -> tuple[np.ndarray, np.ndarray]:
    """``(offsets, z)``: every object's root in the region frame, shape (num_envs, n_objects, 3), and its
    world z, shape (num_envs, n_objects)."""
    import torch
    from isaaclab.utils.math import quat_apply_inverse

    frame = env.scene[region.frame_name].data
    offsets, heights = [], []
    for name in region.object_names:
        pos = env.scene[name].data.root_pos_w
        offsets.append(quat_apply_inverse(frame.root_quat_w, pos - frame.root_pos_w))
        heights.append(pos[:, 2])
    return (
        torch.stack(offsets, dim=1).cpu().numpy().astype(float),
        torch.stack(heights, dim=1).cpu().numpy().astype(float),
    )


class OutcomeTracker:
    """Per-env object outcome over one round; feed it a read before every step."""

    def __init__(self, region: SuccessRegion, num_envs: int):
        self.region = region
        self.num_envs = num_envs
        self._started = False

    def start(self, offsets: np.ndarray, z: np.ndarray) -> None:
        self.start_z = z.copy()
        self.max_z = z.copy()
        self.last = offsets.copy()
        self.ever = in_region(offsets, self.region.ranges)
        self.steps = np.zeros(self.num_envs, dtype=int)
        self._started = True

    def update(self, offsets: np.ndarray, z: np.ndarray, active: np.ndarray) -> None:
        """Record a read taken before a step, for the envs in ``active`` (bool, num_envs)."""
        if not self._started:
            self.start(offsets, z)
        a = np.asarray(active, dtype=bool)
        self.last[a] = offsets[a]
        self.max_z[a] = np.maximum(self.max_z[a], z[a])
        self.ever[a] |= in_region(offsets[a], self.region.ranges)
        self.steps[a] += 1

    def summary(self, env_id: int, status: str) -> dict:
        inside = in_region(self.last[env_id], self.region.ranges)
        objects = {}
        for k, name in enumerate(self.region.object_names):
            ok = bool(inside[k]) or status == "succeeded"
            objects[name] = {
                "in_box": ok,
                "ever_in_box": bool(self.ever[env_id, k]) or ok,
                "lifted_m": round(float(self.max_z[env_id, k] - self.start_z[env_id, k]), 4),
                "end_box": [round(float(v), 4) for v in self.last[env_id, k]],
            }
        return {"steps": int(self.steps[env_id]), "objects": objects}


def episode_frame(images: list[np.ndarray]) -> np.ndarray:
    """Camera images (H, W, 3) side by side as one contiguous uint8 frame; heights must match."""
    frames = [np.asarray(img) for img in images]
    frames = [f if f.dtype == np.uint8 else np.clip(f, 0, 255).astype(np.uint8) for f in frames]
    return np.ascontiguousarray(np.concatenate(frames, axis=1))


class EpisodeVideo:
    """An mp4 written by an ffmpeg child that reads raw RGB frames from a pipe."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30):
        self.tmp = Path(path).with_suffix(".part.mp4")
        self.tmp.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        self.frames = 0
        cmd = [
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25",
            "-pix_fmt", "yuv420p", str(self.tmp),
        ]
        self._log = open(self.tmp.with_suffix(".log"), "wb")
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            raise ValueError(f"frame {frame.shape[1]}x{frame.shape[0]} does not match video {self.size[0]}x{self.size[1]}")
        self._proc.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self, final_path: Path | None) -> Path | None:
        """Finish encoding; keep the file as ``final_path``, or delete it when that is None. Returns the kept path."""
        self._proc.stdin.close()
        code = self._proc.wait()
        self._log.close()
        log = self.tmp.with_suffix(".log")
        if code == 0 and log.stat().st_size == 0:
            log.unlink()
        if final_path is None or code != 0 or self.frames == 0:
            self.tmp.unlink(missing_ok=True)
            return None
        final = Path(final_path)
        self.tmp.replace(final)
        return final
