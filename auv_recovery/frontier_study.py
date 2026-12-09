"""Compare causal prefix policies, exact paid-slot capacities, and new station data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from math import ceil

from .anchor_replication import trace
from .anchor_study import atlantic, future_worlds, pacific, source_hash
from .checkpoint95_study import summarize
from .duty_checkpoint import DutyReplay
from .frontier_evidence import FrontierReplay, CommitReplay, PairedReserve, WakeCommit
from .frontier_oracle import audit
from .observed_relay import BLOCK,jitter,loss_table
from .pipeline_schedule import prepare
from .prepared_study import pose_choice
from .relay_prefix import layout
from .relay_turn_study import target_of
from .shore_checkpoint import SCENARIOS
from .shore_worlds import worlds, station_bits, laboratory_ber


OUT = Path("output/evidence-frontier")
ARCHIVES = {"46011":"bd677f6055f24bfd9108acb556a1d4798dec805efbbfb115730066eab40d9598",
            "46054":"89f3bc948a6baf7f870ea3329cf3414234e2ab20cc94754c71d06e7ffd0f3e35"}
POLICIES = {"baseline":(DutyReplay,(2.5,"negative")),
            "chronological":(FrontierReplay,("chronological",5)),
            **{f"prefix{b}":(FrontierReplay,("prefix",b)) for b in (3,5,7)},
            **{f"commit{b}{u}{r}":(CommitReplay,(b,u,r)) for b,u,r in
               ((2,1,0),(3,1,0),(5,1,0),(5,0,0),(7,1,1),(9,1,0))},
            **{f"reserve{s}_{l}_{b}":(PairedReserve,(s,l,b)) for s,l,b in
               ((2,0,2),(3,0,2),(4,0,2),(5,0,2),(3,1,2),(4,1,3))},
            **{f"wake{m}_{s}":(WakeCommit,(m,s,2)) for m,s in
               ((2,0),(3,0),(5,0),(5,2),(3,3),(5,4),(7,0))}}
TOPO = ("standard","chain","branch")
SCENES = ("nominal","burst","combined")


def california(topo):
    series = []
    for s,fingerprint in ARCHIVES.items():
        path = OUT/"sources"/f"{s}h2024.txt.gz"
        assert sha256(path.read_bytes()).hexdigest() == fingerprint
        series.append(station_bits(path,2024))
    for block in range(26):
        for rep in range(16):
            seed = 159000000 + 1024*block+rep
            g = max((layout(seed,topo,y_read_fraction=p) for p in (0,.25,.5)),key=pose_choice)
            rng = Random(seed*100+92)
            start = block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
            obs = {node:h[start:start+g.n].tolist() for node,h in zip("XY",series)}
            losses = loss_table(rng.choice(laboratory_ber()))
            cal = jitter(g.deadline,rng)
            yield seed,block,g,(obs,[rng.random() for _ in cal],losses,cal),target_of(g,obs)


def evaluate(world,names,topo):
    seed,block,g,inputs,target = world[0],*world[-4:]
    rows = []
    for scene in SCENES:
        arms = {}
        for name in names:
            cls, params = POLICIES[name]
            e = cls(g,inputs,seed,SCENARIOS[scene],384,*params)
            prepare(e,False)
            assert e.hours[0] == e.hours[1] == e.hours[3]
            r = e.finish()
            assert r["final"] is None or r["final"] == target
            arms[name] = [r[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time",
                                          "storage","auv_energy4","normal_bytes")]
        row = dict(seed=seed,block=block,target=target,scenario=scene,topology=topo,arms=arms)
        if target is not None and target >= 0:
            if arms["baseline"][0] == target:
                row["oracle"] = [True]*4
            else:
                *row["oracle"], row["witness"] = audit(g,inputs,seed,SCENARIOS[scene],target)
                assert not row["oracle"][0]
        rows.append(row)
    return rows


def fingerprint():
    h = sha256(source_hash().encode())
    for name in ("frontier_study","frontier_evidence","frontier_oracle"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit","gulf","atlantic","pacific","atlantic2021","california"))
    stage = ap.parse_args().stage
    freeze = OUT/"freeze.json"
    if stage == "fit":
        names = list(POLICIES)
    else:
        config = json.loads(freeze.read_text())
        assert config["code"] == fingerprint()
        names = list(dict.fromkeys(("baseline","chronological",config["policy"],config["best_prefix"])))
    streams = dict(fit=partial(worlds,"development",repeats=4),gulf=partial(future_worlds,transfer=True),
                   atlantic=atlantic,pacific=pacific,atlantic2021=trace,california=california)
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPO:
            for result in pool.map(partial(evaluate,names=names,topo=topo),streams[stage](topo),chunksize=4):
                rows.extend(result)
    summary = summarize(rows)
    if stage == "fit":
        scores = {n:[min(v["arms"][n]["hit"]/v["positive"] for v in summary.values()),
                     sum(v["arms"][n]["hit"] for v in summary.values())] for n in names}
        config = dict(code=fingerprint(),scores=scores,policy=max(scores,key=scores.get),
                      best_prefix=max((n for n in names if n.startswith("prefix")),key=scores.get),
                      holdout=dict(stations=list(ARCHIVES),year=2024,seed_base=159000000))
        freeze.write_text(json.dumps(config,indent=2))
    for key,v in summary.items():
        topo,scene = key.split("/")
        pos = [r for r in rows if (r["topology"],r["scenario"]) == (topo,scene) and "oracle" in r]
        v["paid_oracle"] = sum(r["oracle"][1] for r in pos)
        v["relaxed_y"] = sum(r["oracle"][2] for r in pos)
        v["rescheduled_witness"] = sum(r["oracle"][3] for r in pos)
        v["threshold"] = ceil(.95*v["positive"])
    (OUT/(stage+".json")).write_text(json.dumps(summary,indent=2))
    with gzip.open(OUT/(stage+"-missions.jsonl.gz"),"wt") as f:
        for r in rows:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    print(stage,config["policy"],[(k,v["arms"][config["policy"]]["hit"],v["paid_oracle"],
                                   v["relaxed_y"],v["positive"]) for k,v in summary.items()],flush=True)


if __name__ == "__main__":
    main()
