"""Low-data experiment (README R14): L2-T-60 = L1-T-40 + the first k saved episodes of each L2-T batch.

Batches toyblocks-l2t-a1, a2, b were recorded with TOYBLOCKS_TARGET from l2t_batches.json (frozen before
recording); only the green position is targeted, the other axes use the D0 ranges. Each batch keeps its
first k episodes in recording order (top-up batches named <batch>x2, <batch>x3 follow their batch); the
green placement of every kept episode is checked against the target before aggregating.

usage (general env, repo root): uv run python -u experiments/lowdata/make_l2t.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_subsets import ROOT, _match_recording_encoder  # noqa: E402

CENTRE = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}


def check(name, k, target):
    from data_verification.dataset import LIGHTING_KEY_PREFIX, LIGHTING_NAMES, read_first_frame_vectors, read_initial_placements
    root = ROOT / name
    bad = []
    for p in read_initial_placements(root).placements:
        if p.episode_index >= k or p.object_name not in target:
            continue
        pos = getattr(p, "position", None) or (p.x, p.y, p.z)
        cx, cy = CENTRE[p.object_name]
        t = target[p.object_name]
        dx, dy = pos[0] - cx, pos[1] - cy
        if not (t["x"][0] - 1e-4 <= dx <= t["x"][1] + 1e-4 and t["y"][0] - 1e-4 <= dy <= t["y"][1] + 1e-4):
            bad.append(f"ep{p.episode_index} {p.object_name} dx={dx:.4f} dy={dy:.4f}")
    if "light" not in target:
        return bad
    light = read_first_frame_vectors(root, LIGHTING_KEY_PREFIX, len(LIGHTING_NAMES))["rect_light"]
    for ep, (inten, temp) in light.items():
        if ep < k and not (target["light"]["intensity"][0] - 1 <= inten <= target["light"]["intensity"][1] + 1
                           and target["light"]["temperature"][0] - 1 <= temp <= target["light"]["temperature"][1] + 1):
            bad.append(f"ep{ep} light {inten:.0f} {temp:.0f}")
    return bad


if __name__ == "__main__":
    _match_recording_encoder()
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    batches = json.loads((Path(__file__).parent / "l2t_batches.json").read_text())
    out = "toyblocks-l2t-60"
    if (ROOT / out).exists():
        raise SystemExit(f"{ROOT / out} exists")
    parts, problems = ["toyblocks-l1t-40"], []
    for b, spec in batches.items():
        need = spec["k"]
        srcs = [s for s in [f"toyblocks-l2t-{b}"] + [f"toyblocks-l2t-{b}x{i}" for i in range(2, 6)] if (ROOT / s).exists()]
        for src in srcs:
            if need == 0:
                break
            n = json.loads((ROOT / src / "meta/info.json").read_text())["total_episodes"]
            take = min(n, need)
            bad = check(src, take, spec["target"])
            print(f"{src}: saved {n}, keep first {take}, outside target: {bad or 'none'}")
            problems += bad
            keep = src
            if n > take:
                keep = f"{src}-first{take}"
                if not (ROOT / keep).exists():
                    d = LeRobotDataset(f"Morris0401/{src}", root=ROOT / src)
                    delete_episodes(d, list(range(take, n)), output_dir=ROOT / keep, repo_id=f"Morris0401/{keep}")
            parts.append(keep)
            need -= take
        if need:
            raise SystemExit(f"batch {b}: {need} episodes short")
    if problems:
        raise SystemExit(f"placements outside target: {problems}")
    aggregate_datasets([f"Morris0401/{p}" for p in parts], f"Morris0401/{out}",
                       roots=[ROOT / p for p in parts], aggr_root=ROOT / out)
    info = json.loads((ROOT / out / "meta/info.json").read_text())
    print(out, info["total_episodes"], "episodes", info["total_frames"], "frames")
