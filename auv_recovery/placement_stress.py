"""Frozen policy, independent stationary two-state erasures at one-second resolution."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json

import numpy as np

from .placement import PlacementReplay
from .placement_study import ARMS, OUT, atlantic, codehash, features
from .salvage import JointReplay
from .salvage_study import future_worlds
from .shore_checkpoint import SCENARIOS, schedule, variate


def blocked_slots(seed,g,mean_length):
    # A stationary Markov chain observed only at times replay can use. Exact
    # gap transition avoids iterating over the hours between wakes.
    slots=set(range(g.deadline))
    for t,_ in schedule(g.ids,g.n,SCENARIOS["burst"].since_checkpoint):
        slots.update(range(t,min(t+30,0)))
    pi=.25
    rho=1-1/mean_length-pi/((1-pi)*mean_length)
    last=None
    state=False
    blocked=set()
    for t in sorted(slots):
        prob=pi if last is None else pi+(state-pi)*rho**(t-last)
        state=variate(seed,t,141)<prob
        if state:
            blocked.add(t)
        last=t
    return blocked


class MarkovChannel:
    def relay_slot(self,t,edge,sample,routine=False):
        return super().relay_slot(t,edge,-1 if t in self.blocked else sample,routine)


class StressPlacement(MarkovChannel,PlacementReplay):
    pass


class StressBaseline(MarkovChannel,JointReplay):
    pass


def evaluate(w,weights):
    seed,year,block,g,inputs,target=w
    choice=list(ARMS)[int(np.argmax(np.array(features(g,384))@weights))]
    rows=[]
    for length in (4,10,25):
        missing=blocked_slots(seed,g,length)
        condition=replace(SCENARIOS["burst"],outage=0.)
        obs,noise,losses,calendar=inputs
        channel=(obs,[(-1 if t in missing else s) for t,s in enumerate(noise)],losses,calendar)
        args=(g,channel,seed,condition,384)
        arms={}
        for arm in dict.fromkeys(("old_x","query","spaced_only","spaced_query",choice)):
            if arm=="old_x":
                e=StressBaseline(*args,"post_only",.01,32)
            else:
                params=(0,False,0,0) if arm=="priority" else ARMS[arm]
                e=StressPlacement(*args,*params)
            e.blocked=missing
            e.before_failure()
            r=e.finish()
            assert r["final"] is None or r["final"]==target
            arms[arm]=[r["final"],r["shore"],r["pre_bytes"],r["post_bytes"],r["storage"]]
        rows.append(dict(seed=seed,year=year,block=block,target=target,length=length,
                         choice=choice,arms={a:arms.get(a,arms[choice]) for a in
                             ("old_x","query","spaced_only","spaced_query","selected")}))
    return rows


def main():
    import gzip
    model=json.loads((OUT/"selection.json").read_text())
    assert model["code"]==codehash()
    path=OUT/"markov-missions.jsonl.gz"
    result={}
    with ProcessPoolExecutor(6) as pool, gzip.open(path,"wt") as f:
        for tag,data in (("gulf",future_worlds("standard",True)),("atlantic",atlantic("standard"))):
            groups={l:[] for l in (4,10,25)}
            for batch in pool.map(partial(evaluate,weights=model["weights"]),data,chunksize=8):
                for r in batch:
                    groups[r["length"]].append(r)
                    f.write(json.dumps(dict(cohort=tag,**r),separators=(",",":"))+"\n")
            for length,rs in groups.items():
                pos=[r for r in rs if r["target"] is not None and r["target"]>=0]
                stats={}
                for arm in rs[0]["arms"]:
                    counts=np.zeros((26,2))
                    for r in pos:
                        d=int(r["arms"][arm][0]==r["target"])-int(r["arms"]["old_x"][0]==r["target"])
                        counts[r["block"]]+=(d,1)
                    idx=np.random.default_rng(3417).integers(26,size=(2000,26))
                    draw=counts[idx].sum(axis=1)
                    stats[arm]=dict(hit=sum(r["arms"][arm][0]==r["target"] for r in pos),
                        ci=np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist())
                result[f"{tag}/{length}"]=dict(positive=len(pos),arms=stats)
    (OUT/"markov-results.json").write_text(json.dumps(result,indent=2))
    print("Verified Markov replay",len(result),"cells.")


if __name__=="__main__":
    main()
