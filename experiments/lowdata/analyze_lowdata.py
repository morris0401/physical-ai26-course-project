"""Low-data experiment analysis (README G33/G34): dataset coverage, dev rollouts, failures by cell.

Run on morris-linux-server from physical-ai26-course-project with .venv/bin/python.
Cells match my_specs/*.ttl: each block's eval area (+-3 cm) as 3x3 cells of 2 cm; lighting
intensity 2500..8000 x temperature 3000..6500 K as 3x3; a cell is covered with >= 3 episodes.
"""
import collections, json, math, sys
from data_verification.dataset import read_initial_placements, read_first_frame_vectors, LIGHTING_KEY_PREFIX, LIGHTING_NAMES

C = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
B = list(C)
T = 3
MODELS = [  # name, dataset, dev rollout logs (seed 42, seed 43)
    ("M0 (151)", "datasets/Morris0401/toyblocks-d0", ["20261221-122448", "20261221-122511"]),
    ("L0-40", "datasets/Morris0401/toyblocks-l0-40", ["20261221-171018", "20261221-171051"]),
    ("L1-R-80", "datasets/Morris0401/toyblocks-l1r-80", ["20261221-175336", "20261221-175408"]),
    ("L0-20", "datasets/Morris0401/toyblocks-l0-20", ["20261221-192601", "20261221-192634"]),
    ("L1-R-40", "datasets/Morris0401/toyblocks-l1r-40", ["20261221-224724", "20261221-224756"]),
    ("L1-T-40", "datasets/Morris0401/toyblocks-l1t-40", ["20261222-000123", "20261222-000156"]),
    ("L2-R-60", "datasets/Morris0401/toyblocks-l2r-60", ["20261222-031932", "20261222-032004"]),
    ("L2-T-60", "datasets/Morris0401/toyblocks-l2t-60", ["20261222-040245", "20261222-040318"]),
]

def pcell(b, xy):
    cx, cy = C[b]; dx, dy = xy[0] - cx, xy[1] - cy
    if not (-0.03 <= dx < 0.03 and -0.03 <= dy < 0.03):
        return None
    return (int((dx + 0.03) // 0.02), int((dy + 0.03) // 0.02))

def lcell(v):
    i, t = v
    if not (2500 <= i <= 8000 and 3000 <= t <= 6500):
        return None
    return (min(2, int((i - 2500) // ((8000 - 2500) / 3))), min(2, int((t - 3000) // ((6500 - 3000) / 3))))

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

def rate(k, n):
    lo, hi = wilson(k, n)
    return "%d/%d (%.0f%%, 95%% CI %.0f-%.0f%%)" % (k, n, 100 * k / n, 100 * lo, 100 * hi) if n else "0/0"

def grid(cnt):
    # rows: j = 2 (top, larger y) to 0; columns i = 0..2 (x increasing)
    return " | ".join(" ".join("%2d" % cnt[(i, j)] for i in range(3)) for j in (2, 1, 0))

def dataset_counts(root):
    d = read_initial_placements(root)
    pos = collections.defaultdict(dict)
    for p in d.placements:
        xyz = getattr(p, "position", None) or (p.x, p.y, p.z)
        pos[p.episode_index][p.object_name] = xyz[:2]
    light = read_first_frame_vectors(root, LIGHTING_KEY_PREFIX, len(LIGHTING_NAMES)).get("rect_light", {})
    cnt = {b: collections.Counter(pcell(b, pos[e][b]) for e in pos if b in pos[e]) for b in B}
    cnt["light"] = collections.Counter(lcell(v) for v in light.values())
    return len(pos), cnt

def episodes(log):
    out = []
    seed = None
    for line in open("outputs/rollout/%s.jsonl" % log):
        r = json.loads(line)
        if r.get("type") == "header":
            seed = r.get("seed")
        elif r.get("type") == "episode":
            r["seed"] = seed
            out.append(r)
    return out

def main():
    allfail = {}
    for name, root, logs in MODELS:
        n, cnt = dataset_counts(root)
        eps = [e for log in logs for e in episodes(log)]
        print("=" * 100)
        print("%s  dataset %s: %d episodes" % (name, root.split("/")[-1], n))
        print("  dataset cell counts (rows top y -> bottom y, columns left x -> right x; '|' separates rows)")
        for k in B + ["light"]:
            cov = sum(1 for i in range(3) for j in range(3) if cnt[k][(i, j)] >= T)
            print("    %-11s %s   covered %d/9" % (k, grid(cnt[k]), cov))
        if not eps:
            print("  no rollouts yet"); continue
        ok = [e["status"] == "succeeded" for e in eps]
        by_seed = collections.Counter((e["seed"], e["status"] == "succeeded") for e in eps)
        print("  dev rollouts: %s   (seed 42: %d/%d, seed 43: %d/%d)" % (rate(sum(ok), len(ok)),
              by_seed[(42, True)], by_seed[(42, True)] + by_seed[(42, False)], by_seed[(43, True)], by_seed[(43, True)] + by_seed[(43, False)]))
        rows = []
        for e in eps:
            f = e["factors"]
            cells = {b: pcell(b, f["object_position"][b][:2]) for b in B}
            cells["light"] = lcell(f["lighting"]["rect_light"])
            counts = {k: cnt[k][cells[k]] for k in cells}
            rows.append((e, cells, counts))
        print("  per axis, success when the rollout cell is covered (>= 3) vs not covered:")
        for k in B + ["light"]:
            cin = [r for r in rows if r[2][k] >= T]; cout = [r for r in rows if r[2][k] < T]
            s = lambda rs: sum(r[0]["status"] == "succeeded" for r in rs)
            print("    %-11s covered %-34s not covered %s" % (k, rate(s(cin), len(cin)), rate(s(cout), len(cout))))
        cin = [r for r in rows if all(r[2][k] >= T for k in r[2])]; cout = [r for r in rows if not all(r[2][k] >= T for k in r[2])]
        s = lambda rs: sum(r[0]["status"] == "succeeded" for r in rs)
        print("    %-11s covered %-34s not covered %s" % ("ALL AXES", rate(s(cin), len(cin)), rate(s(cout), len(cout))))
        print("  green block by row (top row = y 0.83-0.85):")
        for j in (2, 1, 0):
            rs = [r for r in rows if r[1]["green_block"] and r[1]["green_block"][1] == j]
            print("    row j=%d  %s" % (j, rate(s(rs), len(rs))))
        print("  failures (cell (i,j) and how many training episodes that cell has):")
        for e, cells, counts in rows:
            if e["status"] == "succeeded":
                continue
            allfail.setdefault((e["seed"], e["episode"]), []).append(name)
            o = e.get("outcome", {}).get("objects", {})
            mode = ["%s lift %.3f%s" % (b.split("_")[0], o.get(b, {}).get("lifted_m", float("nan")), " IN" if o.get(b, {}).get("ever_in_box") else "") for b in B]
            print("    seed %d ep %2d  " % (e["seed"], e["episode"]) +
                  "  ".join("%s %s:%d" % (k.split("_")[0], cells[k], counts[k]) for k in B + ["light"]) + "   [" + ", ".join(mode) + "]")
    print("=" * 100)
    print("scenes that failed, and which models failed them:")
    for k in sorted(allfail):
        print("  seed %d ep %2d: %s" % (k[0], k[1], ", ".join(allfail[k])))

if __name__ == "__main__":
    main()
