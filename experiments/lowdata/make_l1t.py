"""Low-data experiment (README R13): L1-T-40 = L0-20 + the first k saved episodes of each targeted batch.

Batches toyblocks-l1t-b1..b9 were recorded with TOYBLOCKS_TARGET from l1t_batches.json (frozen before
recording). Each batch keeps its first k episodes in recording order (rule fixed before recording); the
placements and lighting of the kept episodes are checked against the batch target before aggregating.

usage (general env, repo root): uv run python experiments/lowdata/make_l1t.py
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
        if p.episode_index >= k:
            continue
        pos = getattr(p, "position", None) or (p.x, p.y, p.z)
        cx, cy = CENTRE[p.object_name]
        t = target[p.object_name]
        dx, dy = pos[0] - cx, pos[1] - cy
        if not (t["x"][0] - 1e-4 <= dx <= t["x"][1] + 1e-4 and t["y"][0] - 1e-4 <= dy <= t["y"][1] + 1e-4):
            bad.append(f"ep{p.episode_index} {p.object_name} dx={dx:.4f} dy={dy:.4f}")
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

    batches = json.loads((Path(__file__).parent / "l1t_batches.json").read_text())
    out = "toyblocks-l1t-40"
    if (ROOT / out).exists():
        raise SystemExit(f"{ROOT / out} exists")
    parts, problems = ["toyblocks-l0-20"], []
    for b, spec in batches.items():
        src = f"toyblocks-l1t-{b}"
        n = json.loads((ROOT / src / "meta/info.json").read_text())["total_episodes"]
        if n < spec["k"]:
            raise SystemExit(f"{src}: {n} saved < k={spec['k']}")
        bad = check(src, spec["k"], spec["target"])
        print(f"{b}: saved {n}, keep first {spec['k']}, outside target: {bad or 'none'}")
        problems += bad
        keep = src
        if n > spec["k"]:
            keep = f"{src}-first{spec['k']}"
            if not (ROOT / keep).exists():
                d = LeRobotDataset(f"Morris0401/{src}", root=ROOT / src)
                delete_episodes(d, list(range(spec["k"], n)), output_dir=ROOT / keep, repo_id=f"Morris0401/{keep}")
        parts.append(keep)
    if problems:
        raise SystemExit(f"placements outside target: {problems}")
    aggregate_datasets([f"Morris0401/{p}" for p in parts], f"Morris0401/{out}",
                       roots=[ROOT / p for p in parts], aggr_root=ROOT / out)
    info = json.loads((ROOT / out / "meta/info.json").read_text())
    print(out, info["total_episodes"], "episodes", info["total_frames"], "frames")
