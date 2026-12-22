"""Formal evaluation analysis (README G33/R14): seeds 101 and 202 x 50 episodes, eval file unchanged.

usage (repo root, general env): .venv/bin/python experiments/lowdata/analyze_formal.py MANIFEST
MANIFEST lines: MODEL SEED JSONL_PATH   (one rollout log per model per seed; '#' starts a comment)
Prints per-model success with Wilson 95% CIs, exact paired McNemar tests (per seed and pooled),
failure types and failure locations (green block row / dy band, every block's 2 cm cell).
"""
import collections, json, math, sys

C = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
B = list(C)
ORDER = ["M0", "L0-20", "L1-R-40", "L1-T-40", "L2-R-60", "L2-T-60"]
PAIRS = [("L1-R-40", "L0-20"), ("L1-T-40", "L0-20"), ("L1-T-40", "L1-R-40"),
         ("L2-T-60", "L2-R-60"), ("L2-T-60", "L1-T-40"), ("L2-R-60", "L1-R-40"),
         ("L2-T-60", "L1-R-40"), ("L2-T-60", "M0"), ("L2-R-60", "M0"), ("L1-R-40", "M0")]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rate(k, n):
    lo, hi = wilson(k, n)
    return "%d/%d (%.0f%%, CI %.0f-%.0f%%)" % (k, n, 100 * k / n if n else 0, 100 * lo, 100 * hi)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(path):
    seed, out = None, {}
    for line in open(path):
        r = json.loads(line)
        if r.get("type") == "header":
            seed = r.get("seed")
        elif r.get("type") == "episode":
            r["seed"] = seed
            out[(seed, r["episode"])] = r
    return out


def cell(b, xy):
    dx, dy = xy[0] - C[b][0], xy[1] - C[b][1]
    f = lambda v: 0 if v < -0.01 else (1 if v < 0.01 else 2)
    return f(dx), f(dy)


def ftype(e):
    """First block (in order green, blue, red) that did not end in the box, and how it failed."""
    o = e["outcome"]["objects"]
    for b in B:
        r = o[b]
        if r["in_box"]:
            continue
        name = b.split("_")[0]
        if r["lifted_m"] < 0.02:
            return name + " never lifted"
        if r["ever_in_box"]:
            return name + " left the box"
        return name + " lifted, not in box"
    return "all in box but failed"


def main():
    runs = collections.defaultdict(dict)
    for line in open(sys.argv[1]):
        line = line.split("#")[0].strip()
        if line:
            m, s, p = line.split()
            runs[m][int(s)] = load(p)
    models = [m for m in ORDER if m in runs] + [m for m in runs if m not in ORDER]
    seeds = sorted({s for m in runs for s in runs[m]})
    ok = {m: {k: e["status"] == "succeeded" for s in runs[m] for k, e in runs[m][s].items()} for m in models}

    print("== success rate (Wilson 95% CI)")
    for m in models:
        parts = []
        for s in seeds:
            d = {k: v for k, v in ok[m].items() if k[0] == s}
            parts.append("seed %d %s" % (s, rate(sum(d.values()), len(d)) if d else "-"))
        print("  %-8s pooled %-28s %s" % (m, rate(sum(ok[m].values()), len(ok[m])), "   ".join(parts)))

    print("\n== paired McNemar (exact, two-sided); 'a only' = scenes only the first model solved")
    for a, b in PAIRS:
        if a not in ok or b not in ok:
            continue
        cols = []
        for s in seeds + ["pooled"]:
            ks = [k for k in ok[a] if k in ok[b] and (s == "pooled" or k[0] == s)]
            if not ks:
                cols.append("%s: -" % s); continue
            x = sum(ok[a][k] and not ok[b][k] for k in ks); y = sum(ok[b][k] and not ok[a][k] for k in ks)
            cols.append("%s: %d vs %d p=%.4f (n=%d)" % (s, x, y, mcnemar(x, y), len(ks)))
        print("  %-8s vs %-8s  %s" % (a, b, "   ".join(cols)))

    print("\n== failure types (first block in green, blue, red order not in the box)")
    for m in models:
        c = collections.Counter(ftype(e) for s in runs[m] for e in runs[m][s].values() if e["status"] != "succeeded")
        steps = [e["outcome"]["steps"] for s in runs[m] for e in runs[m][s].values() if e["status"] == "succeeded"]
        print("  %-8s %s   median steps when successful %s" % (m, dict(c.most_common()), sorted(steps)[len(steps) // 2] if steps else "-"))

    print("\n== success by green block dy band (offset from its eval centre, metres)")
    bands = [(-1, -0.01, "dy<-0.01"), (-0.01, 0.01, "-0.01..0.01"), (0.01, 0.02, "0.01..0.02"), (0.02, 1, "dy>=0.02")]
    print("  %-8s " % "" + "".join("%-22s" % b[2] for b in bands))
    for m in models:
        row = []
        for lo, hi, _ in bands:
            es = [e for s in runs[m] for e in runs[m][s].values()
                  if lo <= e["factors"]["object_position"]["green_block"][1] - C["green_block"][1] < hi]
            k = sum(e["status"] == "succeeded" for e in es)
            row.append("%d/%d" % (k, len(es)))
        print("  %-8s " % m + "".join("%-22s" % r for r in row))

    print("\n== success by each block's far/mid/near row (j=2 far: dy>=0.01) and lighting tercile")
    for m in models:
        es = [e for s in runs[m] for e in runs[m][s].values()]
        parts = []
        for b in B:
            r = []
            for j in (2, 1, 0):
                sub = [e for e in es if cell(b, e["factors"]["object_position"][b][:2])[1] == j]
                r.append("%d/%d" % (sum(e["status"] == "succeeded" for e in sub), len(sub)))
            parts.append("%s %s" % (b.split("_")[0], " ".join(r)))
        li = []
        for lo, hi in ((0, 4333), (4333, 6167), (6167, 1e9)):
            sub = [e for e in es if lo <= e["factors"]["lighting"]["rect_light"][0] < hi]
            li.append("%d/%d" % (sum(e["status"] == "succeeded" for e in sub), len(sub)))
        print("  %-8s %s   light-intensity low/mid/high %s" % (m, "   ".join(parts), " ".join(li)))

    print("\n== scenes failed, and by which models")
    fails = collections.defaultdict(list)
    for m in models:
        for k, v in ok[m].items():
            if not v:
                fails[k].append(m)
    for k in sorted(fails):
        e = next(runs[m][k[0]][k] for m in models if k[0] in runs[m] and k in runs[m][k[0]])
        g = e["factors"]["object_position"]["green_block"]
        print("  seed %d ep %2d  green dx %+.3f dy %+.3f  %s" % (k[0], k[1], g[0] - C["green_block"][0], g[1] - C["green_block"][1], ", ".join(fails[k])))


if __name__ == "__main__":
    main()
