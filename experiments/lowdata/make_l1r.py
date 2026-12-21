"""Low-data experiment (README G33): L1-R = L0 subset + the first K episodes of D1-R.

D1-R (toyblocks-d1r-add) is in recording order (seed 3001, 3002, 3003); its first K
episodes are the random top-up. Fixed before any low-data result.

usage (general env, repo root): uv run python experiments/lowdata/make_l1r.py --k 40
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_subsets import ROOT, _match_recording_encoder  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--base", default="toyblocks-l0-40")
    a = ap.parse_args()
    _match_recording_encoder()
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = "toyblocks-d1r-add"
    n = json.loads((ROOT / src / "meta/info.json").read_text())["total_episodes"]
    top = f"toyblocks-d1r-first{a.k}"
    if not (ROOT / top).exists():
        d = LeRobotDataset(f"Morris0401/{src}", root=ROOT / src)
        delete_episodes(d, list(range(a.k, n)), output_dir=ROOT / top, repo_id=f"Morris0401/{top}")
    base_n = json.loads((ROOT / a.base / "meta/info.json").read_text())["total_episodes"]
    out = f"toyblocks-l1r-{base_n + a.k}"
    if (ROOT / out).exists():
        raise SystemExit(f"{ROOT / out} exists")
    parts = [a.base, top]
    aggregate_datasets([f"Morris0401/{p}" for p in parts], f"Morris0401/{out}",
                       roots=[ROOT / p for p in parts], aggr_root=ROOT / out)
    info = json.loads((ROOT / out / "meta/info.json").read_text())
    print(out, info["total_episodes"], "episodes", info["total_frames"], "frames")
