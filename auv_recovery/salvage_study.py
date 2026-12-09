"""Compare local witness caching under the frozen shore-checkpoint mission model."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from .observed_relay import BLOCK, jitter, loss_table
from .relay_prefix import UNKNOWN, layout, pack
from .prepared_study import pose_choice
from .relay_turn_study import target_of
from .salvage import JointReplay
from .shore_checkpoint import Replay, SCENARIOS, run
from .shore_worlds import laboratory_ber, station_bits, worlds

OUT=Path("output/salvage")
TOPOLOGIES=("standard","chain","branch")
GRID=((.01,16),(.01,32),(.06,16),(.06,32))


def joint(w,scenario,budget,mode,setting):
    seed,_,_,g,inputs,target=w
    e=JointReplay(g,inputs,seed,SCENARIOS[scenario],budget,mode,*setting)
    e.before_failure()
    r=e.finish()
    assert r["final"] is None or r["final"]==target
    return dict(final=r["final"],shore=r["shore"],bytes=r["pre_bytes"],after=r["post_bytes"],
                triggered=e.net.activated,queued=e.net.replays)


def diagnose(w,topology):
    seed,_,_,g,inputs,target=w
    if target is None or target<0:
        return None
    e=Replay(g,inputs,seed,SCENARIOS["nominal"],384,"prepared")
    e.before_failure()
    orig=deepcopy(e).finish()
    if orig["final"]==target:
        return None
    gaps=[] if 3 in e.net.ready else [
        i for i in range(e.net.front,target+1) if e.net.prefix.get(i,UNKNOWN)==UNKNOWN]

    def stage(ranks):
        probe=deepcopy(e)
        for i in ranks:
            j=g.ids[i]
            peer=4 if g.branch and (i//probe.net.batch)%2 else 2
            probe.net.enqueue(peer,3,bytes((32+i,j))+pack([inputs[0]["X"][j]],2))
        out=probe.finish()
        return dict(rescued=out["final"]==target,additional_post_bytes=out["post_bytes"]-orig["post_bytes"],
                    elapsed=out["time"],peak_node_energy=out["energy"])

    relaxed={}
    for kind in ("loss","battery","time"):
        probe=deepcopy(e)
        if kind=="loss":
            probe.losses=[0.]*len(e.losses)
        elif kind=="battery":
            probe.g=probe.net.g=replace(g,battery=1000)
        else:
            probe.g=probe.net.g=replace(g,deadline=g.deadline+20)
            rng=Random(seed+76543)
            # Jitter entire extended frame for any partial final superframe.
            new=jitter(g.deadline+20,rng)
            probe.calendar=list(e.calendar)+new[g.deadline:]
            probe.noise=list(e.noise)+[rng.random() for _ in range(20)]
        relaxed[kind]=probe.finish()["final"]==target
    return dict(seed=seed,topology=topology,target=target,gaps=gaps,
                remaining_node_energy=[g.battery-v for v in e.net.spent],deadline=g.deadline,
                individual=[dict(rank=i,window=g.ids[i],**stage([i])) for i in gaps],
                all_staged=stage(gaps),relaxed=relaxed)


def score(w,topology,stage,setting=None):
    seed,year,block,g,inputs,target=w
    base=dict(seed=seed,year=year,block=block,topology=topology,target=target)
    if stage=="fit":
        return [dict(**base,setting=p,**joint(w,"nominal",384,"joint",p)) for p in GRID]
    if stage=="diagnose":
        return diagnose(w,topology)
    rows=[]
    for scenario,budget in (("nominal",96),("nominal",192),("nominal",384),("nominal",768),
                            ("heavy_load",384),("burst",384),("combined",384)):
        arms={}
        for mode in ("periodic","priority","prepared"):
            r=run(g,inputs,seed,scenario,budget,mode)
            arms[mode]=dict(final=r["final"],shore=r["shore"],bytes=r["pre_bytes"],after=r["post_bytes"])
        for mode in ("fixed","pre_only","post_only","joint"):
            arms[mode]=joint(w,scenario,budget,mode,setting)
        rows.append(dict(**base,scenario=scenario,budget=budget,arms=arms))
    return rows


def summary(rows):
    by={}
    for r in rows:
        by.setdefault((r["topology"],r["scenario"],r["budget"]),[]).append(r)
    cells=[]
    for (topo,scenario,budget),missions in by.items():
        pos=[r for r in missions if r["target"] is not None and r["target"]>=0]
        paired=[r for r in pos if r["arms"]["periodic"]["shore"] is None]
        data={}
        for arm in missions[0]["arms"]:
            missed=[r for r in pos if r["arms"][arm]["shore"] is None]
            hits=lambda rs:sum(r["arms"][arm]["final"]==r["target"] for r in rs)
            data[arm]=dict(final=hits(pos),positive=len(pos),rescued=hits(missed),miss=len(missed),
                           common_final=hits(paired),common=len(paired),
                           pre_bytes=sum(r["arms"][arm]["bytes"] for r in missions)/len(missions))
            years=sorted({r["year"] for r in missions})
            counts=np.zeros((len(years),26,2))
            wins=losses=0
            for r in pos:
                delta=int(r["arms"]["joint"]["final"]==r["target"])-int(r["arms"][arm]["final"]==r["target"])
                counts[years.index(r["year"]),r["block"]]+=(delta,1)
                wins+=delta==1
                losses+=delta==-1
            idx=np.random.default_rng(3417).integers(26,size=(2000,len(years),26))
            draws=counts[np.arange(len(years))[None,:,None],idx].sum(axis=(1,2))
            d=draws[draws[:,1]>0]
            data[arm].update(joint_wins=wins,joint_losses=losses,
                             delta_ci=np.quantile(d[:,0]/d[:,1],[.025,.975]).tolist() if len(d) else None)
        cells.append(dict(topology=topo,scenario=scenario,budget=budget,arms=data))
    return cells


def future_worlds(topology,transfer=False):
    stations=(42019,42020) if transfer else (42002,42040)
    series=[station_bits(OUT/"sources"/f"{s}h2025.txt.gz",2025) for s in stations]
    for block in range(26):
        for rep in range(16):
            seed=106000000+block*1024+rep
            g=max((layout(seed,topology,y_read_fraction=v) for v in (0,.25,.5)),key=pose_choice)
            rng=Random(seed*100+92)
            start=BLOCK*block+rng.randrange(6,BLOCK-g.n+1)
            obs={h:v[start:start+g.n].tolist() for h,v in zip("XY",series)}
            losses=loss_table(rng.choice(laboratory_ber()))
            cal=jitter(g.deadline,rng)
            inputs=(obs,[rng.random() for _ in range(g.deadline)],losses,cal)
            yield seed,2025,block,g,inputs,target_of(g,obs)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","test","audit","diagnose","future","audit-future","transfer","audit-transfer","trigger"))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    code=sha256(Path(__file__).with_name("salvage.py").read_bytes()).hexdigest()
    spec=OUT/"selection.json"
    setting=None
    if stage not in ("fit","diagnose"):
        saved=json.loads(spec.read_text())
        assert code==saved["sha256"]
        setting=saved["setting"]
    if stage=="trigger":
        effects={}
        for topo in TOPOLOGIES:
            for scenario in ("nominal","burst","combined"):
                counts=Counter()
                for seed,_,_,g,inputs,target in future_worlds(topo,True):
                    if target is None or target<0:
                        continue
                    e=JointReplay(g,inputs,seed,SCENARIOS[scenario],384,"post_only",*setting)
                    e.before_failure()
                    silent=deepcopy(e)
                    silent.net.mode="pre_only"  # identical fault snapshot, suppress activation
                    active=e.finish()["final"]==target
                    inert=silent.finish()["final"]==target
                    counts.update(positive=1,active=int(active),silent=int(inert),
                                  wins=int(active and not inert),losses=int(inert and not active))
                effects[topo+"_"+scenario]=counts
        (OUT/"trigger.json").write_text(json.dumps(effects,indent=2))
        return
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPOLOGIES:
            data=(future_worlds(topo,"transfer" in stage) if "future" in stage or "transfer" in stage else
                  worlds("development" if stage=="fit" else "test",topo,repeats=8))
            worker=partial(score,topology=topo,stage=stage,setting=setting)
            for batch in pool.map(worker,data,chunksize=8):
                if stage=="diagnose":
                    if batch:
                        rows.append(batch)
                else:
                    rows.extend(batch)
    if stage=="diagnose":
        (OUT/"failure-costs.json").write_text(json.dumps(rows,indent=2))
    elif stage=="fit":
        scores=[]
        for p in GRID:
            subset=[r for r in rows if tuple(r["setting"])==p]
            good=[r for r in subset if r["target"] is not None and r["target"]>=0 and r["final"]==r["target"]]
            counts=Counter(r["topology"] for r in good)
            scores.append((min(counts.values()),len(good),-sum(r["bytes"] for r in subset),p))
        spec.write_text(json.dumps(dict(sha256=code,setting=max(scores)[-1],development=scores),indent=2))
    else:
        tag=next((s+"-" for s in ("future","transfer") if s in stage),"")
        path=OUT/(tag+"missions.jsonl.gz")
        result=OUT/(tag+"results.json")
        if stage in ("test","future","transfer"):
            with gzip.open(path,"wt") as f:
                for r in rows:
                    f.write(json.dumps(r,separators=(",",":"))+"\n")
            result.write_text(json.dumps(summary(rows),indent=2))
        else:
            with gzip.open(path,"rt") as f:
                assert rows==[json.loads(line) for line in f]
            assert summary(rows)==json.loads(result.read_text())
    print(stage,len(rows),"verified",flush=True)


if __name__=="__main__":
    main()
