"""Paired replay with identical pre-fault state and environment across arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .guided_pickup import GuidedPickup
from .surplus_study import (BLOCK, DIR as PARENT, SCENARIOS, SCENES, TOPO, jitter,
                            laboratory_ber, layout, lock, loss_table, pose_choice,
                            prepare, station_bits, target_of, worlds)
from .surplus_checkpoint import SurplusCheckpoint

DIR = PARENT.parent / "guided-pickup"
KEYS = ("final","shore","pre_bytes","post_bytes","energy","time","storage","auv_energy4","normal_bytes")
MODES = ("simple","guided","selective","paced","compact","paced_only","reserve","spread","short","tail",
         "blind","coverage","adaptive","gated","gated_blind","gated_immediate")
STATIONS = ("46028","46042")
YEAR = 2022
BASE = 214_000_000


def holdout(topo):
    series = [station_bits(source(s), YEAR) for s in STATIONS]
    for block in range(26):
        for rep in range(12):
            seed = BASE + 1024*block + rep
            g = max((layout(seed, topo, y_read_fraction=f) for f in (0,.25,.5)),key=pose_choice)
            rng = Random(seed*100+92)
            i = block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
            obs = {node:h[i:i+g.n].tolist() for node,h in zip("XY",series)}
            losses = loss_table(rng.choice(laboratory_ber()))
            cal = jitter(g.deadline,rng)
            yield seed,YEAR,block,g,(obs,[rng.random() for _ in cal],losses,cal),target_of(g,obs)


def source(s):
    return DIR / f"{s}h{YEAR}.txt.gz"


def freeze(mode):
    files = [p for p in Path(__file__).parent.glob("*.py")]
    return dict(selected=mode, base=BASE, year=YEAR, reps=12, blocks=26,
                primary="paired correct first positive alert by deadline",
                validation_arms=["none","simple","short","gated_blind","gated_immediate","coverage",mode],
                decision="Promote an efficacy claim only if the 95% paired 14-day block bootstrap lower bound vs none exceeds zero and no wrong certificates occur. Report traffic and timing separately.",
                bootstrap=dict(samples=10000,seed=26871),
                development_sha256=sha256(gzip.decompress((DIR/"dev.jsonl.gz").read_bytes())).hexdigest(),
                secondary=["certified negatives","post_bytes","time","auv_energy4"],
                stations={s:sha256(source(s).read_bytes()).hexdigest() for s in STATIONS},
                code={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
                parent=lock())


def trial(world, topo, modes):
    seed,year,block,g,inputs,target = world
    rows = []
    for scene in SCENES:
        parent = SurplusCheckpoint(g,inputs,seed,SCENARIOS[scene],384)
        prepare(parent,False)
        assert parent.hours[0] == parent.hours[1] == parent.hours[3]
        arms, counters = {}, {}
        for mode in (*modes,"none"):
            if mode == "none":
                engine = parent
            else:
                engine = GuidedPickup(g,inputs,seed,SCENARIOS[scene],384,mode=mode)
                # Clone the complete common history. The announce callback is
                # used only during prepare(), before this branch point.
                engine.__dict__.update(deepcopy(parent.__dict__))
            r = engine.finish()
            assert r["final"] is None or r["final"] == target
            arms[mode] = [r[k] for k in KEYS]
            if mode != "none":
                counters[mode] = engine.audit
        rows.append(dict(seed=seed,year=year,block=block,topology=topo,scenario=scene,
                         target=target,arms=arms,counters=counters))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("dev","lock","validation"))
    parser.add_argument("--select",choices=MODES,default="gated")
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    frozen = DIR/"freeze.json"
    assert lock() == json.loads((PARENT/"freeze.json").read_text())
    if args.stage == "lock":
        spec = freeze(args.select)
        if frozen.exists():
            assert json.loads(frozen.read_text()) == spec
        else:
            frozen.write_text(json.dumps(spec,indent=2))
        return
    if args.stage == "validation":
        spec = json.loads(frozen.read_text())
        assert spec == freeze(spec["selected"])
        modes = tuple(dict.fromkeys(m for m in spec["validation_arms"] if m != "none"))
    else:
        modes = MODES
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for topo in TOPO:
            stream = holdout(topo) if args.stage == "validation" else worlds("development",topo)
            for batch in pool.map(partial(trial,topo=topo,modes=modes),stream,chunksize=5):
                rows.extend(batch)
            print(topo,len(rows),flush=True)
    if args.stage == "dev":
        with gzip.open(PARENT/"fit-missions.jsonl.gz","rt") as stream:
            for r,old in zip(rows,map(json.loads,stream),strict=True):
                assert (r["seed"],r["topology"],r["scenario"]) == tuple(old[k] for k in ("seed","topology","scenario"))
                assert r["arms"]["none"] == old["arms"]["surplus"]
    path = DIR/(args.stage+".jsonl.gz")
    if path.exists() and (args.stage == "validation" or frozen.exists()):
        with gzip.open(path,"rt") as stream:
            assert rows == list(map(json.loads,stream))
    else:
        with gzip.open(path,"wt") as stream:
            for row in rows:
                stream.write(json.dumps(row,separators=(",",":"))+"\n")
    for name in modes:
        p = [r for r in rows if r["target"] is not None and r["target"] >= 0]
        print(name,len(p),sum(r["arms"][name][0] is not None for r in p),
              sum(r["arms"]["none"][0] is not None for r in p),flush=True)


if __name__ == "__main__":
    main()
