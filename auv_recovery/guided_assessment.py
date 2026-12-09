"""Aggregate paired mission outcomes, resampling shared weather blocks as units."""
from collections import defaultdict
import gzip
import json
import numpy as np

from .guided_study import DIR, KEYS


def metrics(rows, mode, reference):
    pairs = [(r["target"], r["arms"][mode], r["arms"][reference]) for r in rows]
    out = {"n":len(rows)}
    for label,predicate in (("positive",lambda y:y is not None and y>=0),
                            ("negative",lambda y:y==-1)):
        certs = [(x[0]==y,b[0]==y) for y,x,b in pairs if predicate(y)]
        out[label] = dict(n=len(certs),hits=sum(a for a,_ in certs),
                          gains=sum(a and not b for a,b in certs),losses=sum(b and not a for a,b in certs))
    out["wrong"] = sum(x[0] is not None and x[0]!=y for y,x,_ in pairs)
    out["unresolved_truth"] = sum(y is None for y,_,_ in pairs)
    out["means"] = {k:sum(x[i] for _,x,_ in pairs)/len(rows)
                    for i,k in enumerate(KEYS) if k in ("time","post_bytes","auv_energy4")}
    out["queries"] = sum(r["counters"].get(mode,{}).get("query",0) for r in rows)
    out["accepted"] = sum(r["counters"].get(mode,{}).get("accepted",0) for r in rows)
    return out


def assess(stage):
    with gzip.open(DIR/(stage+".jsonl.gz"),"rt") as stream:
        rows = list(map(json.loads,stream))
    by_block,by_condition = defaultdict(list),defaultdict(list)
    for r in rows:
        by_block[r["year"],r["block"]].append(r)
        by_condition[r["topology"]+"/"+r["scenario"]].append(r)
        assert len({(a[1],a[2],a[8]) for a in r["arms"].values()}) == 1
    def effect(reference):
        totals = [metrics(group,"gated",reference)["positive"] for group in by_block.values()]
        n = np.array([v["n"] for v in totals])
        d = np.array([v["gains"]-v["losses"] for v in totals])
        draw = np.random.default_rng(26871).integers(len(d),size=(10000,len(d)))
        denom = n[draw].sum(axis=1)
        diff = d[draw].sum(axis=1)[denom>0]/denom[denom>0]
        return dict(delta_pp=100*d.sum()/n.sum(),ci95_pp=list(np.quantile(diff*100,[.025,.975])),
                    weather_blocks=len(d),net_positive_blocks=int((d>0).sum()),
                    net_negative_blocks=int((d<0).sum()))
    modes = rows[0]["arms"]
    return dict(overall={m:metrics(rows,m,"none") for m in modes},
                effect={m:effect(m) for m in ("none","simple","gated_blind","gated_immediate")},
                conditions={k:{m:metrics(group,m,"none") for m in ("none","simple","gated")}
                            for k,group in by_condition.items()})


if __name__ == "__main__":
    for stage in ("dev","validation"):
        if (DIR/(stage+".jsonl.gz")).exists():
            result = assess(stage)
            (DIR/(stage+"-summary.json")).write_text(json.dumps(result,indent=2))
            print(stage,result["overall"]["gated"],result["effect"]["none"])
