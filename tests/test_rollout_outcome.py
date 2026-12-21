"""Host tests for simulator.utils.rollout_outcome (per-object outcome and episode videos of rollout.py)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "simulator" / "src"))
sys.path.insert(0, str(ROOT / "packages" / "data_verification" / "src"))

from simulator.utils.rollout_outcome import (  # noqa: E402
    EpisodeVideo,
    OutcomeTracker,
    episode_frame,
    in_region,
    success_region,
)
from simulator.utils.rollout_log import RolloutLogWriter  # noqa: E402

RANGES = ((-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11))


def toy_cfg():
    ent = lambda n: SimpleNamespace(name=n)  # noqa: E731
    params = {
        "green_block_cfg": ent("green_block"),
        "blue_block_cfg": ent("blue_block"),
        "red_block_cfg": ent("red_block"),
        "storage_box_cfg": ent("storage_box"),
        "x_range": RANGES[0],
        "y_range": RANGES[1],
        "z_range": RANGES[2],
    }
    return SimpleNamespace(
        terminations=SimpleNamespace(success=SimpleNamespace(params=params)),
        fixed_object_names=["storage_box"],
    )


def test_success_region_reads_the_eval_term():
    region = success_region(toy_cfg())
    assert region.frame_name == "storage_box"
    assert region.object_names == ("green_block", "blue_block", "red_block")
    assert region.ranges == RANGES


def test_success_region_none_without_ranges():
    cfg = SimpleNamespace(terminations=SimpleNamespace(success=SimpleNamespace(params={"a_cfg": SimpleNamespace(name="a")})))
    assert success_region(cfg) is None
    assert success_region(SimpleNamespace()) is None


def test_in_region_is_strict_like_the_eval():
    pts = np.array([[0.0, 0.0, 0.05], [0.1332, 0.0, 0.05], [0.0, 0.0, 0.0], [0.2, 0.0, 0.05]])
    assert in_region(pts, RANGES).tolist() == [True, False, False, False]


def _round(region, num_envs=2):
    tr = OutcomeTracker(region, num_envs)
    out = np.tile(np.array([0.3, 0.0, 0.0]), (num_envs, 3, 1))  # every block outside the box
    z = np.full((num_envs, 3), 0.45)
    tr.update(out, z, np.ones(num_envs, bool))
    return tr, out, z


def test_tracker_failed_episode_uses_last_read():
    region = success_region(toy_cfg())
    tr, out, z = _round(region)
    step = out.copy()
    step[0, 1] = [0.0, 0.0, 0.05]  # env 0: blue in the box
    z2 = z.copy()
    z2[0, 0] = 0.52  # env 0: green lifted 7 cm
    tr.update(step, z2, np.array([True, True]))
    s = tr.summary(0, "failed")
    assert s["steps"] == 2
    assert s["objects"]["blue_block"]["in_box"] is True
    assert s["objects"]["green_block"]["in_box"] is False
    assert s["objects"]["green_block"]["lifted_m"] == pytest.approx(0.07)
    assert s["objects"]["red_block"]["ever_in_box"] is False


def test_tracker_ignores_inactive_envs_and_keeps_ever():
    region = success_region(toy_cfg())
    tr, out, z = _round(region)
    inside = out.copy()
    inside[1, 2] = [0.0, 0.0, 0.05]
    tr.update(inside, z, np.array([True, True]))
    tr.update(out, z, np.array([True, False]))  # env 1 already done: its read is ignored
    s1 = tr.summary(1, "failed")
    assert s1["steps"] == 2
    assert s1["objects"]["red_block"]["in_box"] is True
    tr.update(out, z, np.array([False, True]))  # env 1 moves red out again
    s1 = tr.summary(1, "failed")
    assert s1["objects"]["red_block"]["in_box"] is False
    assert s1["objects"]["red_block"]["ever_in_box"] is True


def test_tracker_success_marks_every_object_in_box():
    region = success_region(toy_cfg())
    tr, _, _ = _round(region)
    objs = tr.summary(0, "succeeded")["objects"]
    assert all(o["in_box"] and o["ever_in_box"] for o in objs.values())


def test_episode_frame_side_by_side():
    a = np.zeros((4, 6, 3), np.uint8)
    b = np.full((4, 5, 3), 200.0)
    f = episode_frame([a, b])
    assert f.shape == (4, 11, 3) and f.dtype == np.uint8 and f[0, 10, 0] == 200


def test_outcome_is_logged_and_the_log_still_reads(tmp_path):
    from data_verification.rollout_log import read_rollout_log

    w = RolloutLogWriter(tmp_path / "r.jsonl", {"seed": 42})
    factors = {"object_position": {"green_block": [3.4, 0.8, 0.45]}}
    w.write_episode(0, "failed", factors, "pick", outcome={"steps": 3, "objects": {}})
    w.write_episode(1, "succeeded", factors, "pick")
    w.close()
    lines = [json.loads(x) for x in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert lines[1]["outcome"] == {"steps": 3, "objects": {}}
    assert "outcome" not in lines[2]
    log = read_rollout_log(tmp_path / "r.jsonl")
    assert log.finished == 2 and log.successes == 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_episode_video_keep_and_drop(tmp_path):
    frame = np.zeros((48, 64, 3), np.uint8)
    v = EpisodeVideo(tmp_path / "a.mp4", 64, 48)
    for i in range(10):
        frame[:] = i * 20
        v.write(frame)
    kept = v.close(tmp_path / "a_failed.mp4")
    assert kept == tmp_path / "a_failed.mp4" and kept.stat().st_size > 0
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(kept)],
        capture_output=True, text=True,
    )
    assert probe.stdout.strip() == "64,48,10"
    v2 = EpisodeVideo(tmp_path / "b.mp4", 64, 48)
    v2.write(frame)
    assert v2.close(None) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a_failed.mp4"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_episode_video_rejects_wrong_size(tmp_path):
    v = EpisodeVideo(tmp_path / "c.mp4", 64, 48)
    with pytest.raises(ValueError):
        v.write(np.zeros((48, 32, 3), np.uint8))
    v.close(None)
