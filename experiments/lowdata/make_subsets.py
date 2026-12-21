"""Low-data experiment (README G33): fixed shuffle of D0 and nested subsets.

The shuffle is drawn once from a fixed seed and never redrawn. The first 20, 40
and 60 episodes of it form nested subsets; the main line uses the first 40.

usage (general env, repo root):
  uv run python experiments/lowdata/make_subsets.py --manifest-only
  uv run python experiments/lowdata/make_subsets.py --size 40
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261221
SIZES = (20, 40, 60)
ROOT = Path("datasets/Morris0401")
SRC = "toyblocks-d0"
MANIFEST = Path(__file__).with_name("manifest.json")


def manifest() -> dict:
    info = json.loads((ROOT / SRC / "meta/info.json").read_text())
    n = info["total_episodes"]
    perm = np.random.default_rng(SEED).permutation(n).tolist()
    return {
        "source": f"Morris0401/{SRC}",
        "source_episodes": n,
        "seed": SEED,
        "rng": "numpy.random.default_rng(seed).permutation(n)",
        "permutation": perm,
        "subsets": {str(k): sorted(perm[:k]) for k in SIZES},
        "note": "subset k keeps the D0 episodes listed, in D0 order, re-indexed from 0",
    }


def _match_recording_encoder() -> None:
    """Re-encode kept video segments with the recorder's settings (libsvtav1, g=2, crf=30).

    lerobot's delete_episodes re-encodes every video file that mixes kept and deleted
    episodes, without encoder options (SVT-AV1 defaults: crf 35, long GOP). That would
    give the subset lower image quality than D0 and slower random access.
    """
    import av
    from lerobot.datasets.video_utils import _get_codec_options

    real_open = av.open

    class _Out:
        def __init__(self, c):
            self._c = c

        def add_stream(self, codec, rate=None, **kw):
            kw.setdefault("options", _get_codec_options(codec, 2, 30, None))
            return self._c.add_stream(codec, rate=rate, **kw)

        def __getattr__(self, name):
            return getattr(self._c, name)

    def _open(path, mode="r", *a, **k):
        c = real_open(path, mode, *a, **k)
        return _Out(c) if mode == "w" else c

    av.open = _open


def build(m: dict, k: int) -> Path:
    _match_recording_encoder()
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    keep = set(m["subsets"][str(k)])
    drop = [i for i in range(m["source_episodes"]) if i not in keep]
    name = f"toyblocks-l0-{k}"
    out = ROOT / name
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    src = LeRobotDataset(f"Morris0401/{SRC}", root=ROOT / SRC)
    new = delete_episodes(src, drop, output_dir=out, repo_id=f"Morris0401/{name}")
    print(name, new.meta.total_episodes, "episodes", new.meta.total_frames, "frames")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, choices=SIZES)
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    m = manifest()
    if MANIFEST.exists():
        old = json.loads(MANIFEST.read_text())
        assert old["permutation"] == m["permutation"], "manifest differs from the fixed shuffle"
    else:
        MANIFEST.write_text(json.dumps(m, indent=1) + "\n")
        print("wrote", MANIFEST)
    print("first 40 (D0 indices):", m["subsets"]["40"])
    if a.size and not a.manifest_only:
        build(m, a.size)
