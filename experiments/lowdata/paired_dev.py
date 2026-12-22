import json, math, sys, itertools
R = {"M0": ["20261221-122448", "20261221-122511"], "L0-40": ["20261221-171018", "20261221-171051"],
     "L1-R-80": ["20261221-175336", "20261221-175408"], "L0-20": ["20261221-192601", "20261221-192634"],
     "L1-R-40": ["20261221-224724", "20261221-224756"], "L1-T-40": ["20261222-000123", "20261222-000156"],
     "L2-R-60": ["20261222-031932", "20261222-032004"], "L2-T-60": ["20261222-040245", "20261222-040318"]}
def load(runs):
    out = {}
    for r in runs:
        seed = None
        for line in open("outputs/rollout/%s.jsonl" % r):
            d = json.loads(line)
            if d.get("type") == "header": seed = d.get("seed")
            elif d.get("type") == "episode": out[(seed, d["episode"])] = d["status"] == "succeeded"
    return out
def mcn(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)
D = {m: load(r) for m, r in R.items()}
for m in D: print("%-8s %d/%d" % (m, sum(D[m].values()), len(D[m])))
pairs = [("L2-T-60","L2-R-60"),("L2-T-60","L1-T-40"),("L2-T-60","L1-R-40"),("L2-R-60","L1-R-40"),("L2-R-60","L1-R-80"),("L2-T-60","M0"),("L2-T-60","L0-40"),("L2-R-60","L0-40"),("L2-R-60","L1-T-40")]
for a, b in pairs:
    ks = sorted(set(D[a]) & set(D[b]))
    x = sum(D[a][k] and not D[b][k] for k in ks); y = sum(D[b][k] and not D[a][k] for k in ks)
    print("%-8s vs %-8s  only-%s %2d  only-%s %2d  p=%.4f" % (a, b, a, x, b, y, mcn(x, y)))
