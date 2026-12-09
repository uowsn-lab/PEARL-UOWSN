"""Development-only selection and paired 95% endpoint audit on the original graph."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .placement import PlacementReplay
from .placement_study import atlantic
from .pipeline_schedule import prepare
from .positive_checkpoint import PositiveWake
from .rank_checkpoint import RankReplay
from .salvage_study import TOPOLOGIES,future_worlds
from .sealed_archive import SealedReplay
from .shore_checkpoint import SCENARIOS
from .shore_worlds import worlds
from .split_checkpoint import SplitReplay
from .time_archive import ArchiveReplay
from .wake_checkpoint import WakeReplay

OUT=Path("output/checkpoint95")
ARMS=dict(baseline=(PlacementReplay,(0,True,0,10)),pages=(ArchiveReplay,(3,48)),
          ranked=(RankReplay,(3,3)),sealed=(SealedReplay,(3,True)),
          split=(SplitReplay,(True,)),wake=(WakeReplay,(4,True)),
          pulse=(PositiveWake,(5,True)),pulse_plain=(PositiveWake,(5,False)))


def digest():
    h=sha256()
    for name in ("checkpoint95_study","pipeline_schedule","positive_checkpoint","rank_checkpoint",
                 "range_archive","sealed_archive","split_checkpoint","time_archive","wake_checkpoint",
                 "fused_wake","shore_checkpoint","prepared_recovery"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def one(w,topo,arms):
    seed,year,block,g,inputs,target=w
    rows=[]
    for scene in ("nominal","burst","combined"):
        values={}
        for name in arms:
            cls,params=ARMS[name]
            e=cls(g,inputs,seed,SCENARIOS[scene],384,*params)
            if isinstance(e,PositiveWake):
                prepare(e,False)
            else:
                e.before_failure()
            if isinstance(e,WakeReplay):
                assert e.hours[0]==e.hours[1]==e.hours[3]
            r=e.finish()
            assert r["final"] is None or r["final"]==target
            values[name]=[r[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time")]
        rows.append(dict(seed=seed,year=year,block=block,topology=topo,scenario=scene,
                         target=target,arms=values))
    return rows


def summarize(rows):
    output={}
    for topo in TOPOLOGIES:
        for scene in ("nominal","burst","combined"):
            group=[r for r in rows if r["topology"]==topo and r["scenario"]==scene]
            pos=[r for r in group if r["target"] is not None and r["target"]>=0]
            neg=[r for r in group if r["target"]==-1]
            stats={}
            for name in group[0]["arms"]:
                blocks=np.zeros((26,3))
                for r in pos:
                    ok=int(r["arms"][name][0]==r["target"])
                    base=int(r["arms"]["baseline"][0]==r["target"])
                    blocks[r["block"]]+=(ok,ok-base,1)
                idx=np.random.default_rng(193).integers(26,size=(2000,26))
                draw=blocks[idx].sum(axis=1)
                draw=draw[draw[:,2]>0]
                early=sum(r["arms"][name][1]==r["target"] for r in pos)
                hits=int(blocks[:,0].sum())
                stats[name]=dict(hit=hits,early=early,post=hits-early,pending=len(pos)-early,
                    negative=sum(r["arms"][name][0]==-1 for r in neg),
                    mean_pre=float(np.mean([r["arms"][name][2] for r in group])),
                    mean_post=float(np.mean([r["arms"][name][3] for r in group])),
                    rate_ci=np.quantile(draw[:,0]/draw[:,2],[.025,.975]).tolist(),
                    delta_ci=np.quantile(draw[:,1]/draw[:,2],[.025,.975]).tolist())
            output[topo+"/"+scene]=dict(positive=len(pos),negative=len(neg),total=len(group),
                menu=sum(any(v[0]==r["target"] for v in r["arms"].values()) for r in pos),
                arms=stats)
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("fit","gulf","atlantic"))
    ap.add_argument("--audit",action="store_true")
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    freeze=OUT/"freeze.json"
    if args.stage!="fit":
        config=json.loads(freeze.read_text())
        assert config["hash"]==digest()
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPOLOGIES:
            data=(worlds("development",topo,repeats=4) if args.stage=="fit" else
                  atlantic(topo) if args.stage=="atlantic" else future_worlds(topo,True))
            for batch in pool.map(partial(one,topo=topo,arms=tuple(ARMS)),data,chunksize=6):
                rows.extend(batch)
    results=summarize(rows)
    if args.stage=="fit":
        # One fixed policy for all topologies and stress levels. Maximize the
        # worst cell on development, break ties with total positives certified.
        scores={a:[min(v["arms"][a]["hit"]/v["positive"] for v in results.values()),
                   sum(v["arms"][a]["hit"] for v in results.values())] for a in ARMS}
        config=dict(hash=digest(),policy=max(scores,key=scores.get),scores=scores)
        if args.audit:
            assert config==json.loads(freeze.read_text())
        else:
            freeze.write_text(json.dumps(config,indent=2))
    path=OUT/(args.stage+"-results.json")
    detail=OUT/(args.stage+"-missions.jsonl.gz")
    if args.audit:
        assert results==json.loads(path.read_text())
        with gzip.open(detail,"rt") as f:
            assert rows==[json.loads(line) for line in f]
    else:
        path.write_text(json.dumps(results,indent=2))
        with gzip.open(detail,"wt") as f:
            for r in rows:
                f.write(json.dumps(r,separators=(",",":"))+"\n")
    print(args.stage,config["policy"],[(k,v["arms"][config["policy"]]["hit"],v["positive"])
                                       for k,v in results.items()])


if __name__=="__main__":
    main()
