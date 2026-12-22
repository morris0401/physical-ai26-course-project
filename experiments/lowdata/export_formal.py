"""Export formal episodes and training-demo placements as CSV, plus joint statistics (README R15).

usage (repo root, general env): .venv/bin/python experiments/lowdata/export_formal.py MANIFEST OUTDIR
"""
import collections, csv, json, math, os, sys
from data_verification.dataset import read_initial_placements, read_first_frame_vectors, LIGHTING_KEY_PREFIX, LIGHTING_NAMES
C = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
B = list(C)
DS = {"M0": "toyblocks-d0", "L0-20": "toyblocks-l0-20", "L0-40": "toyblocks-l0-40", "L1-R-40": "toyblocks-l1r-40", "L1-R-80": "toyblocks-l1r-80",
      "L1-T-40": "toyblocks-l1t-40", "L2-R-60": "toyblocks-l2r-60", "L2-T-60": "toyblocks-l2t-60"}
man, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
cols = [b[0] + a for b in ("green", "blue", "red") for a in ("_dx", "_dy")] + ["light_int", "light_temp"]
def off(pos): return [round(pos[b][i] - C[b][i], 4) for b in B for i in (0, 1)]
eps = []
with open(out + "/episodes.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "seed", "episode", "ok"] + cols + ["green_lift", "blue_lift", "red_lift", "steps"])
    for l in open(man):
        m, s, p = l.split()
        for x in open(p):
            r = json.loads(x)
            if r["type"] != "episode": continue
            o = r["outcome"]["objects"]; F = r["factors"]
            row = [m, s, r["episode"], int(r["status"] == "succeeded")] + off(F["object_position"]) + [round(v) for v in F["lighting"]["rect_light"]]
            w.writerow(row + [o[b]["lifted_m"] for b in B] + [r["outcome"]["steps"]]); eps.append(row)
demos = {}
with open(out + "/demos.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dataset_of_model", "demo"] + cols)
    for m, d in DS.items():
        root = "datasets/Morris0401/" + d
        pos = collections.defaultdict(dict)
        for p in read_initial_placements(root).placements:
            pos[p.episode_index][p.object_name] = (getattr(p, "position", None) or (p.x, p.y, p.z))[:2]
        li = read_first_frame_vectors(root, LIGHTING_KEY_PREFIX, len(LIGHTING_NAMES)).get("rect_light", {})
        demos[m] = [off(pos[e]) + [round(float(v)) for v in li[e][:2]] for e in sorted(pos)]
        for e, r in enumerate(demos[m]): w.writerow([m, e] + r)
def corr(a, b):
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    d = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / d if d else float("nan")
print("== correlation of green dy with the other factors, over the training demos")
print("  %-8s %4s " % ("", "n") + " ".join("%10s" % c for c in cols))
for m, D in demos.items():
    print("  %-8s %4d " % (m, len(D)) + " ".join("%+10.2f" % corr([r[1] for r in D], [r[i] for r in D]) for i in range(8)))
print("== far-green (dy>=0.01) demos: how many, dx tercile left/mid/right, blue row near/mid/far, red row near/mid/far; and dy>0.02, dy>0.03")
f3 = lambda v: 0 if v < -0.01 else (1 if v < 0.01 else 2)
for m, D in demos.items():
    X = [r for r in D if r[1] >= 0.01]
    h = lambda i: "/".join(str(collections.Counter(f3(r[i]) for r in X)[k]) for k in (0, 1, 2))
    print("  %-8s %3d  dx %-8s blue %-8s red %-8s  dy>0.02: %d  dy>0.03: %d" % (m, len(X), h(0), h(3), h(5), sum(r[1] > .02 for r in X), sum(r[1] > .03 for r in X)))
print("== formal episodes with green dy>=0.01: success by blue row near/mid/far, red row near/mid/far, green dx left/mid/right")
E = collections.defaultdict(list)
for r in eps: E[r[0]].append(r)
for m, R in E.items():
    X = [r for r in R if r[5] >= 0.01]
    h = lambda i: " ".join("%d/%d" % (sum(r[3] for r in X if f3(r[i]) == k), sum(f3(r[i]) == k for r in X)) for k in (0, 1, 2))
    print("  %-8s %d/%d  blue %-18s red %-18s dx %s" % (m, sum(r[3] for r in X), len(X), h(7), h(9), h(4)))
print("== outside eval area (|offset|>0.03 on any block axis) demos per dataset")
for m, D in demos.items(): print("  %-8s %d/%d" % (m, sum(any(abs(v) > .03 for v in r[:6]) for r in D), len(D)))
