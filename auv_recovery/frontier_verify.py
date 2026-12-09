"""Audit archived missions, independently replay selected policies and incumbent telemetry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .frontier_study import (OUT, POLICIES, SCENES, TOPO, atlantic, california, fingerprint,
                             future_worlds, pacific, prepare, SCENARIOS, trace)


def replay(world,name,topo):
    seed,block,g,inputs,target = world[0],*world[-4:]
    rows = []
    for scene in SCENES:
        arms,traffic = {},{}
        for policy in ("baseline",name):
            cls,params = POLICIES[policy]
            e = cls(g,inputs,seed,SCENARIOS[scene],384,*params)
            accepted = set()
            def track(t, original=e.piggyback):
                accepted.add(t)
                return original(t)
            e.piggyback = track
            prepare(e,False)
            r = e.finish()
            assert r["final"] is None or r["final"]==target
            arms[policy] = [r[k] for k in ("final","shore","pre_bytes","post_bytes","energy","time",
                                            "storage","auv_energy4","normal_bytes")]
            traffic[policy] = accepted
        rows.append((seed,topo,scene,target,arms,len(traffic["baseline"]-traffic[name]),
                     len(traffic[name]-traffic["baseline"])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("gulf","atlantic","pacific","atlantic2021","california"))
    stage = ap.parse_args().stage
    cfg = json.loads((OUT/"freeze.json").read_text())
    assert cfg["code"] == fingerprint()
    name = cfg["policy"]
    path = OUT/(stage+"-missions.jsonl.gz")
    data = gzip.decompress(path.read_bytes())
    rows = [json.loads(line) for line in data.splitlines()]
    archived = {(r["seed"],r["topology"],r["scenario"]):r for r in rows}
    assert len(archived)==len(rows)==26*16*len(TOPO)*len(SCENES)
    if stage != "california":
        oldpath = Path("output/checkpoint95/anchor")/(stage+"-missions.jsonl.gz")
        with gzip.open(oldpath,"rt") as f:
            for old in map(json.loads,f):
                r = archived[old["seed"],old["topology"],old["scenario"]]
                assert old["target"]==r["target"] and old["arms"]["duty"]==r["arms"]["baseline"][:6]
    source = dict(gulf=partial(future_worlds,transfer=True),atlantic=atlantic,pacific=pacific,
                  atlantic2021=trace,california=california)[stage]
    result = dict(rows=len(rows),sha256=sha256(data).hexdigest(),wrong=0,
                  lost_background_grants=0,extra_background_grants=0,oracle_interval_open=0,
                  negative_certified=0,negative_tasks=0,unknown_tasks=0)
    with ProcessPoolExecutor(6) as pool:
        for topo in TOPO:
            for batch in pool.map(partial(replay,name=name,topo=topo),source(topo),chunksize=8):
                for seed,top,scene,target,arms,lost,gained in batch:
                    r = archived.pop((seed,top,scene))
                    assert r["target"]==target and all(r["arms"][k]==a for k,a in arms.items())
                    result["lost_background_grants"] += lost
                    result["extra_background_grants"] += gained
                    result["unknown_tasks"] += target is None
                    if target == -1:
                        result["negative_tasks"] += 1
                        result["negative_certified"] += arms[name][0] == -1
                    if target is not None and target >= 0:
                        old,fixed,upper,constructive = r["oracle"]
                        assert old <= fixed <= constructive <= upper
                        assert old == (arms["baseline"][0]==target)
                        result["oracle_interval_open"] += upper and not constructive
    assert not archived
    (OUT/(stage+"-verification.json")).write_text(json.dumps(result,indent=2))
    print(stage,result,flush=True)


if __name__=="__main__":
    main()
