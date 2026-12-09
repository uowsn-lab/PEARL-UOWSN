"""Freeze a route before deployment; assess all three stress levels separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .anchor_checkpoint import AnchorReplay
from .anchor_pose import PoseAnchor
from .checkpoint95_study import summarize
from .checkpoint95_validation import pacific
from .duty_checkpoint import DutyReplay
from .epoch_checkpoint import EpochCheckpoint
from .mobile_checkpoint import MobileCheckpoint
from .pipeline_schedule import prepare
from .placement import PlacementReplay
from .placement_study import atlantic
from .salvage_study import TOPOLOGIES,future_worlds
from .shore_checkpoint import SCENARIOS
from .shore_worlds import worlds
from .relay_pickup import RelayPickup
from .window_checkpoint import WindowReplay


OUT=Path("output/checkpoint95/anchor")
MODES=dict(baseline=(PlacementReplay,(0,True,0,10)),pickup=(MobileCheckpoint,(5,0.,2)),
           anchor=(AnchorReplay,(0,4,2,3,0.)),pose=(PoseAnchor,(3,3,.5)),
           duty=(DutyReplay,(2.5,"negative")),epoch=(EpochCheckpoint,(5,2)),
           relay_pose=(RelayPickup,(.8,True)),window=(WindowReplay,(1,15,True)))


def source_hash():
    h=sha256()
    files=("anchor_study","anchor_pose","anchor_checkpoint","duty_checkpoint","epoch_checkpoint",
           "mobile_checkpoint","positive_checkpoint","wake_checkpoint","fused_wake","pipeline_schedule",
           "shore_checkpoint","prepared_recovery","cumulative_checkpoint","compact_witness",
           "rank_checkpoint","witness_words","relay_prefix","relay_pickup","window_checkpoint")
    for name in files:
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def simulate(w,topo):
    seed,year,block,g,inputs,target=w
    rows=[]
    for scenario in ("nominal","burst","combined"):
        arms={}
        for name,(cls,par) in MODES.items():
            e=cls(g,inputs,seed,SCENARIOS[scenario],384,*par)
            if name=="baseline":
                e.before_failure()
            else:
                prepare(e,False)
                assert e.hours[0]==e.hours[1]==e.hours[3]
            result=e.finish()
            assert result["final"] is None or result["final"]==target
            arms[name]=[result[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time")]
        rows.append(dict(seed=seed,year=year,block=block,topology=topo,scenario=scenario,
                         target=target,arms=arms))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","gulf","atlantic","pacific"))
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    freeze=OUT/"freeze.json"
    if args.stage!="fit":
        config=json.loads(freeze.read_text())
        assert config["hash"]==source_hash()
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPOLOGIES:
            source=(worlds("development",topo,repeats=4) if args.stage=="fit" else
                    atlantic(topo) if args.stage=="atlantic" else pacific(topo) if args.stage=="pacific"
                    else future_worlds(topo,True))
            for batch in pool.map(partial(simulate,topo=topo),source,chunksize=6):
                rows.extend(batch)
    result=summarize(rows)
    if args.stage=="fit":
        scores={a:[min(v["arms"][a]["hit"]/v["positive"] for v in result.values()),
                   sum(v["arms"][a]["hit"] for v in result.values())] for a in MODES}
        config=dict(hash=source_hash(),policy=max(scores,key=scores.get),scores=scores)
        if args.audit:
            assert config==json.loads(freeze.read_text())
        else:
            freeze.write_text(json.dumps(config,indent=2))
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
    print(args.stage,config["policy"],[(k,v["arms"][config["policy"]]["hit"],v["positive"]) for k,v in result.items()])


if __name__=="__main__":
    main()
