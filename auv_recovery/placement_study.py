"""Paired placement, identifier-carrying repair and temporal-diversity study."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np

from .observed_relay import BLOCK, jitter, loss_table
from .placement import PlacementReplay
from .prepared_recovery import geometry
from .prepared_study import pose_choice
from .relay_prefix import UNKNOWN, layout
from .relay_turn_study import target_of
from .salvage import JointReplay
from .salvage_study import future_worlds, TOPOLOGIES
from .shore_checkpoint import Replay, SCENARIOS
from .shore_worlds import laboratory_ber, station_bits, worlds

OUT=Path("output/placement")
# (X witness bytes, identifiers carried, total witness bytes, retry spacing)
ARMS=dict(old_x=None,priority=None,query=(0,True,0,0),x=(32,False,32,0),
          relay=(0,False,32,0),split=(16,False,32,0),x_query=(32,True,32,0),
          relay_query=(0,True,32,0),split_query=(16,True,32,0),
          spaced_only=(0,False,0,10),spaced_query=(0,True,0,10),
          spaced_x=(32,True,32,10),spaced_split=(16,True,32,10))
STRESS=("nominal","burst","combined")


def atlantic(topology):
    year=2020
    hist=[station_bits(Path("output/observed-relay/sources")/f"{s}h{year}.txt.gz",year)
          for s in (44009,44025)]
    for block in range(26):
        for rep in range(16):
            seed=117000000+1024*block+rep
            g=max((layout(seed,topology,y_read_fraction=f) for f in (0,.25,.5)),key=pose_choice)
            rng=Random(seed*100+92)
            start=block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
            obs={h:v[start:start+g.n].tolist() for h,v in zip("XY",hist)}
            losses=loss_table(rng.choice(laboratory_ber()))
            cal=jitter(g.deadline,rng)
            inputs=(obs,[rng.random() for _ in range(g.deadline)],losses,cal)
            yield seed,year,block,g,inputs,target_of(g,obs)


def features(g,budget):
    arrival,last=geometry(g,"Y")
    return [1.,float(g.branch),float(g.return_edge),len(g.ids)/24,
            min(g.capacities[:3])/32,g.battery/100,(last-arrival)/30,budget/384]


def snapshot(e,target):
    net=e.net
    gaps=[] if 3 in net.ready else [i for i in range(net.front,target+1)
                                    if net.prefix.get(i,UNKNOWN)==UNKNOWN]
    retained=set()
    for _,p in net.saved.values():
        n=next(n for n in range(1,net.batch+1) if 1+n+(n+3)//4==len(p))
        retained.update(range(p[0],p[0]+n))
    return dict(gaps=gaps,in_x_cache=sorted(retained.intersection(gaps)),
                y_ready_at_fault=3 in net.ready)


def score(w,topology,stage):
    seed,year,block,g,inputs,target=w
    cells=[(s,384) for s in STRESS]
    if stage!="fit":
        cells.extend((("burst",192),("burst",768)))
    rows=[]
    for scenario,budget in cells:
        arms={}
        detail=None
        for name,params in ARMS.items():
            args=(g,inputs,seed,SCENARIOS[scenario],budget)
            if name=="old_x":
                e=JointReplay(*args,"post_only",.01,32)
            elif name=="priority":
                e=Replay(*args,"priority")
            else:
                e=PlacementReplay(*args,*params)
            e.before_failure()
            diagnostic=(name=="old_x" and stage=="gulf" and topology=="standard"
                        and scenario=="burst" and budget==384 and target is not None and target>=0)
            if diagnostic:
                initial=snapshot(e,target)
                optimistic=deepcopy(e)
            r=e.finish()
            assert r["final"] is None or r["final"]==target
            arms[name]=[r["final"],r["shore"],r["pre_bytes"],r["post_bytes"],r["storage"]]
            if diagnostic and r["final"] is None:
                # Supply the truthful terminal proof at Y at failure. All post
                # grants, pointing, battery and return-to-shore costs still run.
                optimistic.net.ready[3]=target
                detail=dict(**initial,y_ready_at_end=3 in e.net.ready,
                            free_y=optimistic.finish()["final"]==target)
        rows.append(dict(seed=seed,year=year,block=block,topology=topology,
                         target=target,scenario=scenario,budget=budget,features=features(g,budget),
                         arms=arms,diagnostic=detail))
    return rows


def codehash():
    h=hashlib.sha256()
    for name in ("placement","placement_study","salvage","shore_checkpoint","prepared_recovery","shore_worlds","salvage_study"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def fit(rows):
    # Paired improvement over old X, on development positives only. The
    # deployment decision never sees target, weather outcomes or fault type.
    pos=[r for r in rows if r["target"] is not None and r["target"]>=0]
    x=np.array([r["features"] for r in pos])
    y=np.array([[int(v[0]==r["target"])-int(r["arms"]["old_x"][0]==r["target"])
                 for v in r["arms"].values()] for r in pos])
    weights=np.linalg.solve(x.T@x+16*np.eye(x.shape[1]),x.T@y)
    return dict(code=codehash(),arms=list(ARMS),weights=weights.tolist(),development_rows=len(pos))


def summarize(rows,model):
    cells={}
    for r in rows:
        choice=model["arms"][int(np.argmax(np.array(r["features"])@model["weights"]))]
        arms=r["arms"]
        r["choice"]=choice
        arms["selected"]=arms[choice]
        key=f'{r["topology"]}/{r["scenario"]}/{r["budget"]}'
        cells.setdefault(key,[]).append(r)
    result={}
    for key,rs in cells.items():
        pos=[r for r in rs if r["target"] is not None and r["target"]>=0]
        oldmiss=[r for r in pos if r["arms"]["old_x"][0] is None]
        common=[r for r in pos if r["arms"]["old_x"][1] is None]
        def hit(r,arm):
            return int(r["arms"][arm][0]==r["target"])
        data={}
        for arm in rs[0]["arms"]:
            blocks=np.zeros((26,2))
            for r in pos:
                blocks[r["block"]]+=(hit(r,arm)-hit(r,"old_x"),1)
            idx=np.random.default_rng(3417).integers(26,size=(2000,26))
            d=blocks[idx].sum(axis=1)
            d=d[d[:,1]>0]
            data[arm]=dict(hit=sum(hit(r,arm) for r in pos),
                wins=sum(hit(r,arm) for r in oldmiss),
                losses=sum(hit(r,"old_x") and not hit(r,arm) for r in pos),
                common=sum(hit(r,arm) for r in common),
                pre=float(np.mean([r["arms"][arm][2] for r in rs])),
                post=float(np.mean([r["arms"][arm][3] for r in rs])),
                ci=np.quantile(d[:,0]/d[:,1],[.025,.975]).tolist() if len(d) else None)
        result[key]=dict(missions=len(rs),positive=len(pos),common=len(common),arms=data,
            choices=Counter(r["choice"] for r in rs),
            menu=sum(any(hit(r,a) for a in ARMS) for r in pos))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","gulf","atlantic"))
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    spec=OUT/"selection.json"
    if args.stage!="fit":
        model=json.loads(spec.read_text())
        assert model["code"]==codehash()
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPOLOGIES:
            stream=(worlds("development",topo,repeats=4) if args.stage=="fit" else
                    future_worlds(topo,True) if args.stage=="gulf" else atlantic(topo))
            for batch in pool.map(partial(score,topology=topo,stage=args.stage),stream,chunksize=8):
                rows.extend(batch)
    if args.stage=="fit":
        result=fit(rows)
        if args.audit:
            assert result==json.loads(spec.read_text())
        else:
            spec.write_text(json.dumps(result,indent=2))
    else:
        result=summarize(rows,model)
        path=OUT/(args.stage+"-missions.jsonl.gz")
        summary=OUT/(args.stage+"-results.json")
        if args.audit:
            with gzip.open(path,"rt") as f:
                assert rows==[json.loads(line) for line in f]
            assert result==json.loads(summary.read_text())
        else:
            with gzip.open(path,"wt") as f:
                for r in rows:
                    f.write(json.dumps(r,separators=(",",":"))+"\n")
            summary.write_text(json.dumps(result,indent=2))
    print(args.stage,len(rows),"audit" if args.audit else "saved",flush=True)


if __name__=="__main__":
    main()
