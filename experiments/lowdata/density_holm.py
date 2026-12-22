import csv,math,collections,sys
R=sys.argv[1]
E=list(csv.DictReader(open(R+'/episodes.csv'))); D=list(csv.DictReader(open(R+'/demos.csv')))
M=["M0","L0-20","L1-R-40","L1-T-40","L2-R-60","L2-T-60"]
dem=collections.defaultdict(list)
for d in D: dem[d['dataset_of_model']].append((float(d['g_dx']),float(d['g_dy'])))
print("far-row (green dy>=.01) formal scenes: success by number of training demos whose green is within 1.5 cm")
for m in M:
    c=collections.defaultdict(lambda:[0,0]); tot=[]
    for e in E:
        x,y=float(e['g_dx']),float(e['g_dy'])
        if e['model']!=m or y<.01: continue
        n=sum(math.hypot(x-a,y-b)<.015 for a,b in dem[m]); tot.append(n)
        k='0-3' if n<=3 else '4-7' if n<=7 else '8+'
        c[k][0]+=int(e['ok']); c[k][1]+=1
    print(f"  {m:8s} mean n {sum(tot)/len(tot):.1f}  ", {k:f"{v[0]}/{v[1]}" for k,v in sorted(c.items())})
def mc(b,c):
    n=b+c; return min(1,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
ok={(e['model'],e['seed'],e['episode']):int(e['ok']) for e in E}
P=[("L1-R-40","L0-20"),("L1-T-40","L0-20"),("L1-T-40","L1-R-40"),("L2-T-60","L2-R-60"),("L2-T-60","L1-T-40"),("L2-R-60","L1-R-40"),("L2-T-60","L1-R-40"),("L2-T-60","M0"),("L2-R-60","M0"),("L1-R-40","M0")]
res=[]
for a,b in P:
    k=[(s,e) for (m,s,e) in ok if m==a]; x=sum(ok[a,s,e]>ok[b,s,e] for s,e in k); y=sum(ok[a,s,e]<ok[b,s,e] for s,e in k)
    d=(x-y)/100; se=math.sqrt((x+y)/100-d*d)/10
    res.append((mc(x,y),a,b,x,y,d,d-1.96*se,d+1.96*se))
res.sort(); run=0
print("paired differences, pooled 100 scenes, exact McNemar, Holm over the 10 comparisons")
for i,(p,a,b,x,y,d,l,h) in enumerate(res):
    run=max(run,min(1,p*(len(res)-i))); print(f"  {a:8s} vs {b:8s} {x:2d} vs {y:2d}  diff {100*d:+.0f} pp (approx 95% CI {100*l:+.0f}..{100*h:+.0f})  p={p:.2g}  Holm p={run:.2g}")
