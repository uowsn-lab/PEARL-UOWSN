"""Prospectively lock a single surplus rule and assess a second independent station pair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .frontier_study import (OUT, POLICIES, TOPO, SCENES, SCENARIOS, BLOCK, california, trace,
                             atlantic, pacific, future_worlds, fingerprint, worlds, prepare,
                             pose_choice, layout, station_bits, jitter, loss_table, laboratory_ber,
                             target_of, summarize)
from .surplus_checkpoint import SurplusCheckpoint


DIR = OUT/"surplus"
ARCHIVES = {"46025":"5f25c9bce35186aa0ee4544db11c4ffc1b7feea88af1fe87926bdc664842ad86",
            "46069":"1dd0c3fb052d6c5b0b3c6a43d658c2fed35177ea9f55fdb429420e4734a1f006"}


def fresh(topo):
    histories = []
    for station,digest in ARCHIVES.items():
        path = OUT/"sources"/f"{station}h2023.txt.gz"
        assert sha256(path.read_bytes()).hexdigest()==digest
        histories.append(station_bits(path,2023))
    for block in range(26):
        for rep in range(16):
            seed = 179000000+block*1024+rep
            g = max((layout(seed,topo,y_read_fraction=f) for f in (0,.25,.5)),key=pose_choice)
            rng = Random(seed*100+92)
            start = block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
            obs = {node:h[start:start+g.n].tolist() for node,h in zip("XY",histories)}
            losses = loss_table(rng.choice(laboratory_ber()))
            calendar = jitter(g.deadline,rng)
            yield seed,block,g,(obs,[rng.random() for _ in calendar],losses,calendar),target_of(g,obs)


def run_world(world,topo):
    seed,block,g,inputs,target = world[0],*world[-4:]
    rows = []
    for scene in SCENES:
        arms, traffic = {}, {}
        for name,(cls,param) in (("baseline",POLICIES["baseline"]),("wake",POLICIES["wake7_0"]),
                                 ("surplus",(SurplusCheckpoint,()))):
            engine = cls(g,inputs,seed,SCENARIOS[scene],384,*param)
            accepted = []
            def track(t,original=engine.piggyback):
                accepted.append(t)
                return original(t)
            engine.piggyback = track
            prepare(engine,False)
            assert engine.hours[0]==engine.hours[1]==engine.hours[3]
            r = engine.finish()
            assert r["final"] is None or r["final"]==target
            arms[name] = [r[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time",
                                          "storage","auv_energy4","normal_bytes")]
            traffic[name] = set(accepted)
        loses = len(traffic["baseline"]-traffic["surplus"])
        gains = len(traffic["surplus"]-traffic["baseline"])
        rows.append(dict(seed=seed,block=block,topology=topo,scenario=scene,target=target,
                         arms=arms,background_lost=loses,background_gained=gains))
    return rows


def lock():
    h = sha256()
    for name in ("surplus_checkpoint","surplus_study"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return dict(policy="surplus",parent=fingerprint(),code=h.hexdigest(),station_sha256=ARCHIVES,
                holdout_year=2023,seed_base=179000000,layouts_per_block=16,blocks=26)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("lock","fit","gulf","atlantic","atlantic2021","pacific","california","fresh"))
    ap.add_argument("--audit",action="store_true")
    args = ap.parse_args()
    DIR.mkdir(exist_ok=True)
    fp = DIR/"freeze.json"
    if args.stage=="lock":
        if fp.exists():
            assert lock()==json.loads(fp.read_text())
        else:
            fp.write_text(json.dumps(lock(),indent=2))
        return
    assert json.loads(fp.read_text())==lock()
    sources = dict(fit=partial(worlds,"development",repeats=4),gulf=partial(future_worlds,transfer=True),
                   atlantic=atlantic,atlantic2021=trace,pacific=pacific,california=california,fresh=fresh)
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPO:
            for batch in pool.map(partial(run_world,topo=topo),sources[args.stage](topo),chunksize=8):
                rows.extend(batch)
    stats = summarize(rows)
    if args.stage!="fresh":
        with gzip.open(OUT/(args.stage+"-missions.jsonl.gz"),"rt") as f:
            for r,prior in zip(rows,map(json.loads,f),strict=True):
                assert (r["seed"],r["topology"],r["scenario"],r["target"])==tuple(
                    prior[k] for k in ("seed","topology","scenario","target"))
                assert r["arms"]["wake"]==prior["arms"]["wake7_0"]
                assert r["arms"]["baseline"]==prior["arms"]["baseline"]
    path = DIR/(args.stage+"-missions.jsonl.gz")
    summary = DIR/(args.stage+".json")
    if args.audit:
        assert stats==json.loads(summary.read_text())
        with gzip.open(path,"rt") as stream:
            assert rows==list(map(json.loads,stream))
    else:
        summary.write_text(json.dumps(stats,indent=2))
        with gzip.open(path,"wt") as stream:
            for row in rows:
                stream.write(json.dumps(row,separators=(",",":"))+"\n")
    print(args.stage,[(k,v["arms"]["surplus"]["hit"],v["positive"]) for k,v in stats.items()],flush=True)


if __name__=="__main__":
    main()
