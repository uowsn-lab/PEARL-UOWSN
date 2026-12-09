"""Paired synthetic study of prefix evidence on the same directed link opportunities."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np

from .relay_prefix import NO_ALERT, UNKNOWN, conjunction, direct, execute, layout, samples, two_visit_floor, verdict


COHORTS = (("pilot","standard",71000000,384),("holdout","standard",72000000,3072),
           ("lossy","lossy",73000000,640),("missing","missing",74000000,640),
           ("blackout","blackout",75000000,640),("confirmation","standard",76000000,3072),
           ("chain","chain",77000000,640))
PREDICTIONS = 6
LABELS = ("B","C","X","Y")
RATE_KEYS = ("alert","overall","no_alert","capped_time","wire","visits","auv_energy","peak_node_energy")


def plans(k):
    for h in ("X","Y"):
        yield h,"direct",0
        for k0 in sorted({min(k,4),min(k,8),k}):
            for m in ("exact","exactfit","filter","filterfit"):
                yield h,m,k0
            if h=="X":
                yield h,"pull",k0
        for m in ("raw16","raw64"):
            yield h,m,k


def score(row,positive,g):
    ok = row["output"] is not None
    return (ok*(1+2*positive),ok,-(row["time"] if ok else g.deadline),-row["wire"])


def select_plans(g,candidates,forecast):
    def best(pool):
        return max(pool,key=forecast.get)
    exact = [a for a in candidates if a[1] in ("exact","exactfit","pull")]
    joint = [a for a in candidates if a[1]!="direct" and not a[1].startswith("raw")]
    raw = [a for a in candidates if a[1].startswith("raw")]
    chosen = dict(raw=best(raw),direct=best(a for a in candidates if a[1]=="direct"),
                  exact_mobile=best(exact),joint=best(joint),joint_or_direct=best(
                      joint+[a for a in candidates if a[1]=="direct"]))
    chosen["compact_mobile"] = best(a for a in joint if a[1]!="filterfit")
    chosen["compact_or_direct"] = best([a for a in joint if a[1]!="filterfit"]+
                                       [a for a in candidates if a[1]=="direct"])
    for label in LABELS:
        h = {"B":g.nominal_b,"C":"Y" if g.nominal_b=="X" else "X"}.get(label,label)
        for name,pool in (("exact",exact),("joint",joint)):
            chosen[name+"_"+label] = best(a for a in pool if a[0]==h)
    return chosen,exact,joint


def trial(args):
    seed,condition = args
    g = layout(seed,condition)
    candidates = list(plans(len(g.ids)))
    forecast = {plan:[0]*4 for plan in candidates}
    def run(plan,obs,noise):
        h,m,k = plan
        return direct(g,obs,noise,h) if m=="direct" else execute(g,obs,noise,h,m,k)
    for i in range(PREDICTIONS):
        truth,obs,noise = samples(g,seed*100+10+i,condition)
        pos = any(truth["X"][j] and truth["Y"][j] for j in g.ids)
        for plan in candidates:
            vals = score(run(plan,obs,noise),pos,g)
            for index,v in enumerate(vals):
                forecast[plan][index]+=v
    chosen,exact,joint = select_plans(g,candidates,forecast)
    truth,obs,noise = samples(g,seed*100+91,condition)
    actual = {a:run(a,obs,noise) for a in candidates}
    state = [conjunction(obs["X"][j],obs["Y"][j]) for j in g.ids]
    target = verdict([truth["X"][j]*truth["Y"][j] for j in g.ids])
    for row in actual.values():
        assert 0<=row["time"]<=g.deadline and 0<=row["energy4"]<=g.energy4 and row["node_energy"]<=g.battery
        if row["output"] is not None:
            assert row["output"]==target==verdict(state)
            proof = list(map(int,row["proof"]))
            assert len(proof)==len(state) and verdict(proof)==target
            assert all(v==UNKNOWN or v==s for v,s in zip(proof,state))
    return dict(seed=seed,condition=condition,ids=g.ids,d=g.deadline,e=g.energy4,budget=g.battery,
                truth=target,state=state,floor_possible=two_visit_floor(g),b=g.nominal_b,
                plans={a:list(p) for a,p in chosen.items()},
                rows={a:actual[p] for a,p in chosen.items()},
                oracle={name:any(actual[p]["output"] is not None for p in pool)
                        for name,pool in (("exact",exact),("joint",joint))})


def rates(x):
    n,p,ok,pok,t,w,v,e,b = x.T
    return np.stack((pok/p,ok/n,(ok-pok)/(n-p),t/n,w/n,v/n,e/n,b/n),axis=-1)


def analyze(data,fixed=None):
    matrices = {}
    for arm in data[0]["rows"]:
        vals = []
        for r in data:
            v = r["rows"][arm]
            pos = r["truth"]!=NO_ALERT
            ok = v["output"] is not None
            vals.append((1,pos,ok,ok*pos,v["time"] if ok else r["d"],v["wire"],v["visits"],
                         v["energy4"]/4,v["node_energy"]))
        matrices[arm]=np.array(vals)
    averages = {a:dict(zip(RATE_KEYS,rates(v.sum(axis=0)))) for a,v in matrices.items()}
    if fixed is None:
        fixed = max(LABELS,key=lambda h:(averages["exact_"+h]["alert"],averages["exact_"+h]["overall"]))
    primary = matrices["joint"]
    diff = {}
    rng = np.random.default_rng(31301)
    for base in ("exact_"+fixed,"exact_mobile","compact_mobile","joint_"+fixed,"direct","raw"):
        alt = matrices[base]
        # Resample whole paired tasks; batch to avoid materializing the full bootstrap tensor.
        blocks=[]
        for _ in range(30):
            idx = rng.integers(len(data),size=(100,len(data)))
            a,b = primary[idx].sum(axis=1),alt[idx].sum(axis=1)
            valid = (a[:,1]>0)&(a[:,1]<a[:,0])
            blocks.append(rates(a[valid])-rates(b[valid]))
        low,high = np.quantile(np.concatenate(blocks),[.025,.975],axis=0)
        dif = primary[:,3]-alt[:,3]
        diff[base]=dict(intervals=dict(zip(RATE_KEYS,zip(low,high))),
                        alert_wins=int((dif==1).sum()),alert_losses=int((dif==-1).sum()))
    pos = [r for r in data if r["truth"]!=NO_ALERT]
    floor = [r for r in pos if not r["floor_possible"]]
    assert all(r["rows"]["direct"]["output"] is None for r in floor)
    def counts(rows):
        return {a:sum(r["rows"][a]["output"] is not None for r in rows)
                for a in ("joint","exact_mobile","exact_"+fixed,"direct","raw")}
    return dict(n=len(data),positive=len(pos),fixed=fixed,averages=averages,paired=diff,
                resolved_if_all_data=sum(verdict(r["state"]) is not None for r in pos),
                oracle_alert={a:sum(r["oracle"][a] for r in pos) for a in ("exact","joint")},
                two_visit_infeasible=dict(total=len(floor),certified=counts(floor)),
                late_alerts=dict(total=sum(r["truth"]>0 for r in pos),certified=counts([r for r in pos if r["truth"]>0])),
                joint_plan_counts={m:sum(r["plans"]["joint"][1]==m for r in data)
                                   for m in ("exact","exactfit","pull","filter","filterfit")})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("output/relay-prefix"))
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--audit-only",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    results = {}
    for name,condition,start,count in COHORTS:
        path = args.out/(name+".jsonl.gz")
        if not args.audit_only:
            tasks = ((s,condition) for s in range(start,start+count))
            with gzip.open(path,"wt",encoding="utf-8") as out, ProcessPoolExecutor(args.jobs) as pool:
                for row in pool.map(trial,tasks,chunksize=8):
                    out.write(json.dumps(row,separators=(",",":"))+"\n")
        with gzip.open(path,"rt",encoding="utf-8") as f:
            rows = list(map(json.loads,f))
        assert [r["seed"] for r in rows]==list(range(start,start+count))
        for r in rows:
            if args.audit_only:
                g=layout(r["seed"],condition)
                truth,obs,noise=samples(g,r["seed"]*100+91,condition)
                assert list(g.ids)==r["ids"] and two_visit_floor(g)==r["floor_possible"]
                assert r["truth"]==verdict([truth["X"][j]*truth["Y"][j] for j in g.ids])
                assert r["state"]==[conjunction(obs["X"][j],obs["Y"][j]) for j in g.ids]
                replay={}
            for arm,v in r["rows"].items():
                if args.audit_only:
                    h,m,k=key=tuple(r["plans"][arm])
                    if key not in replay:
                        replay[key]=direct(g,obs,noise,h) if m=="direct" else execute(g,obs,noise,h,m,k)
                    assert replay[key]==v
                assert v["time"]<=r["d"] and v["energy4"]<=r["e"] and v["node_energy"]<=r["budget"]
                if v["output"] is not None:
                    proof = tuple(map(int,v["proof"]))
                    assert r["truth"]==v["output"]==verdict(proof)
                    assert all(a==UNKNOWN or a==b for a,b in zip(proof,r["state"],strict=True))
        results[name]=analyze(rows,results["pilot"]["fixed"] if results else None)
        print(name,count,results[name]["fixed"],flush=True)
    result_path=args.out/"results.json"
    if args.audit_only:
        assert json.loads(result_path.read_text(encoding="utf-8"))==json.loads(json.dumps(results))
    else:
        result_path.write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
