"""Independent layout seeds and a different archived year; evaluate the frozen policy."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
from random import Random

from .anchor_study import OUT,MODES,source_hash
from .checkpoint95_study import summarize
from .observed_relay import BLOCK,jitter,loss_table
from .pipeline_schedule import prepare
from .prepared_study import pose_choice
from .relay_prefix import layout
from .relay_turn_study import target_of
from .shore_checkpoint import SCENARIOS
from .shore_worlds import station_bits,laboratory_ber


def trace(topo):
    root=Path("output/observed-relay/sources")
    histories=[station_bits(root/f"{s}h2021.txt.gz",2021) for s in (44009,44025)]
    for block in range(26):
        for rep in range(16):
            seed=137000000+block*1024+rep
            g=max((layout(seed,topo,y_read_fraction=f) for f in (0,.25,.5)),key=pose_choice)
            rng=Random(seed*100+92)
            start=block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
            obs={n:h[start:start+g.n].tolist() for n,h in zip("XY",histories)}
            losses=loss_table(rng.choice(laboratory_ber()))
            cal=jitter(g.deadline,rng)
            yield seed,block,g,(obs,[rng.random() for _ in cal],losses,cal),target_of(g,obs)


def evaluate(w,topo,selected):
    s,block,g,inputs,target=w
    rows=[]
    for scene in ("nominal","burst","combined"):
        arms={}
        for name in ("baseline",selected):
            cls,params=MODES[name]
            e=cls(g,inputs,s,SCENARIOS[scene],384,*params)
            if name=="baseline":
                e.before_failure()
            else:
                prepare(e,False)
                assert e.hours[0]==e.hours[1]==e.hours[3]
            r=e.finish()
            assert r["final"] is None or r["final"]==target
            arms[name]=[r[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time")]
        rows.append(dict(seed=s,year=2021,block=block,topology=topo,scenario=scene,target=target,arms=arms))
    return rows


def main():
    config=json.loads((OUT/"freeze.json").read_text())
    assert config["hash"]==source_hash()
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for topo in ("standard","chain","branch"):
            for chunk in pool.map(partial(evaluate,topo=topo,selected=config["policy"]),trace(topo),chunksize=8):
                rows.extend(chunk)
    result=summarize(rows)
    (OUT/"atlantic2021-results.json").write_text(json.dumps(result,indent=2))
    with gzip.open(OUT/"atlantic2021-missions.jsonl.gz","wt") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    print([(k,v["arms"][config["policy"]]["hit"],v["positive"]) for k,v in result.items()])


if __name__=="__main__":
    main()
