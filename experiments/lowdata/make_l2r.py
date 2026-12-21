"""Low-data control (README R14): L2-R-60 = L1-R-40 + episodes 21-40 of D1-R in recording order (random, no new recording).

usage (general env, repo root): uv run python -u experiments/lowdata/make_l2r.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_subsets import ROOT, _match_recording_encoder  # noqa: E402

if __name__ == "__main__":
    _match_recording_encoder()
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src, part, out = "toyblocks-d1r-first40", "toyblocks-d1r-21to40", "toyblocks-l2r-60"
    if (ROOT / out).exists():
        raise SystemExit(f"{ROOT / out} exists")
    if not (ROOT / part).exists():
        d = LeRobotDataset(f"Morris0401/{src}", root=ROOT / src)
        delete_episodes(d, list(range(0, 20)), output_dir=ROOT / part, repo_id=f"Morris0401/{part}")
    parts = ["toyblocks-l1r-40", part]
    aggregate_datasets([f"Morris0401/{p}" for p in parts], f"Morris0401/{out}",
                       roots=[ROOT / p for p in parts], aggr_root=ROOT / out)
    info = json.loads((ROOT / out / "meta/info.json").read_text())
    print(out, info["total_episodes"], "episodes", info["total_frames"], "frames")
