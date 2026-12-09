"""Freeze recovery improvements on development, validate on paired task logs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .checkpoint95_study import summarize
from .compact_witness import CompactWake
from .complement_checkpoint import ComplementReplay
from .mask_checkpoint import MaskCheckpoint
from .mobile_checkpoint import MobileCheckpoint
from .observed_relay import BLOCK,jitter,loss_table
from .pipeline_schedule import prepare
from .placement import PlacementReplay
from .placement_stress import blocked_slots
from .placement_study import atlantic
from .positive_checkpoint import PositiveWake
from .prepared_study import pose_choice
from .relay_prefix import layout,verdict
from .relay_turn_study import target_of
from .role_checkpoint import RoleReplay
from .salvage_study import future_worlds,TOPOLOGIES
from .shore_checkpoint import SCENARIOS
from .shore_worlds import worlds,station_bits,laboratory_ber
from .witness_words import WordReplay

OUT=Path("output/checkpoint95/validation")
FIXED=dict(baseline=(PlacementReplay,(0,True,0,10)),direct=(PositiveWake,(5,True)),
    pickup=(MobileCheckpoint,(5,0.,2)),paced=(MobileCheckpoint,(5,.75,2)),
    compact=(CompactWake,(4,True)),words=(WordReplay,(.8,6)),
    dual=(ComplementReplay,(.65,"both")),selector=(MaskCheckpoint,(.7,)))
SETTINGS=((3,3,8,.65,(1,2)),(5,3,8,.7,(1,2)),(8,4,8,.7,(2,2)),
          (8,3,12,.85,(1,2)),(4,6,10,.85,(2,2)),(6,4,12,.60,(2,2)),
          (6,4,10,.75,(1,1)),(8,6,12,.8,(2,1)))
ARMS={**FIXED,**{f"role{i}":(RoleReplay,(s,)) for i,s in enumerate(SETTINGS)}}


def model_hash():
    h=sha256()
    for name in ("checkpoint95_validation","role_checkpoint","mobile_checkpoint","witness_words",
                 "compact_witness","complement_checkpoint","mask_checkpoint","positive_checkpoint",
                 "wake_checkpoint","fused_wake","pipeline_schedule","shore_checkpoint","prepared_recovery",
                 "placement","placement_stress"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def pacific(topo):
    sources=Path("output/observed-relay/sources")
    history=[station_bits(sources/f"{s}h2019.txt.gz",2019) for s in (46013,46026)]
    for block in range(26):
        for rep in range(16):
            seed=127000000+block*1024+rep
            g=max((layout(seed,topo,y_read_fraction=f) for f in (0,.25,.5)),key=pose_choice)
            rng=Random(seed*100+92)
            lo=block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
            obs={n:h[lo:lo+g.n].tolist() for n,h in zip("XY",history)}
            losses=loss_table(rng.choice(laboratory_ber()))
            cal=jitter(g.deadline,rng)
            yield seed,2019,block,g,(obs,[rng.random() for _ in cal],losses,cal),target_of(g,obs)


def run_world(w,topo,arms,markov=False):
    seed,year,block,g,inputs,target=w
    rows=[]
    for scene in ("nominal","burst","combined"):
        values={}
        details={}
        for name in arms:
            cls,args=ARMS[name]
            s=SCENARIOS[scene]
            run_inputs=inputs
            if markov:
                length={"nominal":4,"burst":10,"combined":25}[scene]
                lost=blocked_slots(seed,g,length)
                s=replace(SCENARIOS["burst"],outage=0)
                obs,noise,loss,cal=inputs
                run_inputs=(obs,[(-1 if t in lost else v) for t,v in enumerate(noise)],loss,cal)
            e=cls(g,run_inputs,seed,s,384,*args)
            if markov:
                original=e.relay_slot
                def grant(t,edge,sample,routine=False):
                    return original(t,edge,-1 if t in lost else sample,routine)
                e.relay_slot=grant
            if name=="baseline":
                e.before_failure()
            else:
                prepare(e,False)
                assert e.hours[0]==e.hours[1]==e.hours[3]
            # Diagnostic only. This is computed after all preparation, never
            # provided to the policy or used to authorize a release at shore.
            pref=None
            if hasattr(e,"delivered"):
                pref=verdict([e.delivered[i] for i,j in enumerate(e.hours[0]) if j in e.announced])
            r=e.finish()
            assert r["final"] is None or r["final"]==target
            values[name]=[r[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time")]
            details[name]=dict(mask_alone=pref,storage=r["storage"],auv=r["auv_energy4"],
                               battery=g.battery,limit=g.deadline,auv_limit=g.energy4)
        rows.append(dict(seed=seed,year=year,block=block,topology=topo,scenario=scene,
                         target=target,arms=values,details=details))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("fit","gulf","atlantic","pacific","markov"))
    ap.add_argument("--audit",action="store_true")
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    spec=OUT/"freeze.json"
    fit=args.stage=="fit"
    arms=list(ARMS)
    if not fit:
        config=json.loads(spec.read_text())
        assert config["hash"]==model_hash()
        arms=list(dict.fromkeys(("baseline","direct","pickup","paced",config["policy"])))
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPOLOGIES:
            stream=(worlds("development",topo,repeats=4) if fit else
                    atlantic(topo) if args.stage=="atlantic" else
                    pacific(topo) if args.stage=="pacific" else future_worlds(topo,True))
            for batch in pool.map(partial(run_world,topo=topo,arms=arms,markov=args.stage=="markov"),
                                  stream,chunksize=6):
                rows.extend(batch)
    result=summarize(rows)
    if fit:
        scores={a:[min(c["arms"][a]["hit"]/c["positive"] for c in result.values()),
                   sum(c["arms"][a]["hit"] for c in result.values())] for a in arms}
        config=dict(hash=model_hash(),policy=max(scores,key=scores.get),scores=scores)
        if args.audit:
            assert config==json.loads(spec.read_text())
        else:
            spec.write_text(json.dumps(config,indent=2))
    path=OUT/(args.stage+"-missions.jsonl.gz")
    summary=OUT/(args.stage+"-results.json")
    if args.audit:
        assert result==json.loads(summary.read_text())
        with gzip.open(path,"rt") as f:
            assert rows==[json.loads(line) for line in f]
    else:
        summary.write_text(json.dumps(result,indent=2))
        with gzip.open(path,"wt") as f:
            for r in rows:
                f.write(json.dumps(r,separators=(",",":"))+"\n")
    print(args.stage,config["policy"],[(k,c["arms"][config["policy"]]["hit"],c["positive"]) for k,c in result.items()])


if __name__=="__main__":
    main()
