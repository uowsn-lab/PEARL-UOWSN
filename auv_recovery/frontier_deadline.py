"""Independent last-grant infeasibility check for the frozen reference search."""
import gzip
import json
import sys
from bisect import bisect_right

from . import frontier_oracle
from .frontier_study import OUT, future_worlds, SCENARIOS
from .relay_prefix import conjunction, UNKNOWN


def uncovered(engine, needed, raw, wanted):
    """An assigned item must be available at some Y slot before a live RF tick."""
    missing = set(needed)
    for t,_,_,values in engine.offers:
        if bisect_right(engine.radio_ticks,t) == len(engine.radio_ticks):
            break
        for i in tuple(missing):
            if i < len(values):
                v = values[i]
                actual = v if v<2 else conjunction(raw[i],1 if v==2 else UNKNOWN)
                if actual == wanted[i]:
                    missing.remove(i)
        if not missing:
            break
    return sorted(missing)


reference_search = frontier_oracle.movable_witness


def pruned_search(engine, needed, raw, wanted):
    if uncovered(engine,needed,raw,wanted):
        return None
    return reference_search(engine,needed,raw,wanted)


# Install only a logically necessary feasibility test. The old frozen solver,
# its scores and the deployed policy remain independently reproducible. Windows
# workers import this entry point, so they also avoid dead-end enumerations.
if __name__ in ("__main__","__mp_main__"):
    frontier_oracle.movable_witness = pruned_search


def certify():
    with gzip.open(OUT/"gulf-missions.jsonl.gz","rt") as f:
        pending = {(r["seed"],r["topology"],r["scenario"]):r for r in map(json.loads,f)
                   if r.get("oracle") and r["oracle"][2] and not r["oracle"][3]}
    cuts = []
    def record(engine,needed,raw,wanted):
        missing = uncovered(engine,needed,raw,wanted)
        reason = "no later RF opportunity"
        if not missing:
            # This certificate requires only a lower bound on Y's own
            # energy, even with free forwarding on all downstream links.
            energy = engine.g.battery-engine.net.spent[3]+engine.y_spend
            from .relay_prefix import frame_cost
            for i in needed:
                costs = []
                for t,bg,_,vs in engine.offers:
                    if i>=len(vs) or bisect_right(engine.radio_ticks,t)==len(engine.radio_ticks):
                        continue
                    v = vs[i]
                    if (v if v<2 else conjunction(raw[i],1 if v==2 else UNKNOWN))==wanted[i]:
                        costs.append(0 if bg else frame_cost(9))
                if costs and min(costs)>energy:
                    missing.append(i)
            reason = "minimum additional Y energy exceeds residual"
        assert missing
        cuts.append(dict(seed=engine.seed,topology=topo,scenario=scene,unreachable_indices=missing,
                         required=needed,y_grants=len(engine.offers),reason=reason))
        return None
    frontier_oracle.movable_witness = record
    try:
        for topo in ("standard","chain","branch"):
            for seed,_,_,g,inputs,target in future_worlds(topo,True):
                for scene in ("nominal","burst","combined"):
                    if pending.pop((seed,topo,scene),None) is not None:
                        result = frontier_oracle.audit(g,inputs,seed,SCENARIOS[scene],target)
                        assert not result[3]
    finally:
        frontier_oracle.movable_witness = pruned_search
    assert not pending
    (OUT/"gulf-deadline-cuts.json").write_text(json.dumps(cuts,indent=2))
    print("individually verified last-grant cuts",len(cuts))


if __name__ == "__main__":
    if sys.argv[1:] == ["certify"]:
        certify()
    else:
        from .frontier_study import main
        main()
