"""Certify the oracle interval for the second independent cohort on incumbent traffic."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

from . import frontier_oracle
from .frontier_deadline import pruned_search
from .surplus_study import DIR, TOPO, SCENARIOS, fresh


def solve(item):
    frontier_oracle.movable_witness = pruned_search
    world,topo,scene = item
    seed,block,g,inputs,target = world
    old,fixed,upper,feasible,witness = frontier_oracle.audit(g,inputs,seed,SCENARIOS[scene],target)
    assert not old and fixed<=feasible<=upper
    return (seed,topo,scene),[old,fixed,upper,feasible,witness]


def main():
    with gzip.open(DIR/"fresh-missions.jsonl.gz","rt") as f:
        positive = {(r["seed"],r["topology"],r["scenario"]):r for r in map(json.loads,f)
                    if r["target"] is not None and r["target"]>=0}
    counts = {}
    cases = []
    for topo in TOPO:
        for world in fresh(topo):
            for scene in ("nominal","burst","combined"):
                key = (world[0],topo,scene)
                if key in positive:
                    row = positive.pop(key)
                    c = counts.setdefault(topo+"/"+scene,[0]*4)
                    c[0] += 1
                    if row["arms"]["baseline"][0]==row["target"]:
                        for j in range(1,4):
                            c[j] += 1
                    else:
                        cases.append((world,topo,scene))
    assert not positive
    with ProcessPoolExecutor(6) as pool, gzip.open(DIR/"fresh-oracle-misses.jsonl.gz","wt") as log:
        for key,(old,fixed,upper,feasible,witness) in pool.map(solve,cases,chunksize=3):
            c = counts["/".join(key[1:])]
            c[1] += fixed
            c[2] += feasible
            c[3] += upper
            log.write(json.dumps([key,[fixed,feasible,upper],witness])+"\n")
    (DIR/"fresh-oracle.json").write_text(json.dumps(counts,indent=2))
    print(counts)


if __name__ == "__main__":
    main()
