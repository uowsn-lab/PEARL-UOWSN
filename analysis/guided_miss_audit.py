"""Post-freeze explanatory oracle for residual positive misses, never used by a policy.

Run from the repository root: python -m analysis.guided_miss_audit
"""
import gzip
import json

from auv_recovery.anchor_checkpoint import joint_read, joint_return
from auv_recovery.guided_study import DIR, SCENARIOS, TOPO, GuidedPickup, freeze, holdout, prepare
from auv_recovery.relay_prefix import UNKNOWN, conjunction, verdict
from auv_recovery.shore_checkpoint import variate


def audit():
    assert freeze("gated") == json.loads((DIR/"freeze.json").read_text())
    with gzip.open(DIR/"validation.jsonl.gz","rt") as stream:
        misses = {(r["topology"],r["seed"],r["scenario"]):r for r in map(json.loads,stream)
                  if r["target"] is not None and r["target"]>=0 and r["arms"]["gated"][0] is None}
    records = []
    for topo in TOPO:
        for seed,year,block,g,inputs,target in holdout(topo):
            for scene,conditions in SCENARIOS.items():
                key = topo,seed,scene
                if key not in misses:
                    continue
                engine = GuidedPickup(g,inputs,seed,conditions,384)
                prepare(engine,False)
                start_times = []
                original = engine.sortie
                def track(start=0):
                    start_times.append(start)
                    return original(start)
                engine.sortie = track
                actual = engine.finish()
                assert actual["final"] is None and len(start_times)==1
                ranks = [j for j,h in enumerate(engine.hours[0]) if h in engine.announced]
                x = [engine.obs["X"][engine.hours[0][j]] for j in ranks]
                def merge(values):
                    states = [engine.durable[j] if engine.durable[j]<2 else
                              conjunction(v,1 if engine.durable[j]==2 else UNKNOWN)
                              for j,v in zip(ranks,values,strict=True)]
                    return verdict(states)
                full = merge(x)
                packet = joint_return(ranks,engine.max_slots,x)
                read_ranks,read_x = joint_read(packet,engine.max_slots,len(ranks))
                assert read_ranks == ranks
                coded = merge(read_x)
                assert full in (target,None) and coded in (target,None)
                start = start_times[0]+g.bootstrap
                arrival = start+g.origin["X"][0]
                last = min(g.deadline-g.recovery["X"][0]-4,
                           arrival+g.energy4-g.bootstrap-g.origin["X"][1]-g.recovery["X"][1]-2)
                viable = []
                for t in range(arrival,last+1):
                    if engine.calendar[t]!=4:
                        continue
                    outage = variate(seed,t//10,1)<conditions.outage
                    angle = conditions.angular_span*abs(2*variate(seed,t//5,3)-1)
                    if not outage and angle<=25 and engine.noise[t]>=engine.losses[9]:
                        viable.append(t)
                records.append(dict(topology=topo,seed=seed,scenario=scene,year=year,
                                    block=block,target=target,ideal_x=full==target,
                                    carried_x=coded==target,optimistic_contact_slots=viable))
    assert len(records)==len(misses)
    counts = dict(misses=len(records),ideal_x=sum(r["ideal_x"] for r in records),
                  coded_x=sum(r["carried_x"] for r in records),
                  coded_and_contact=sum(r["carried_x"] and bool(r["optimistic_contact_slots"]) for r in records))
    (DIR/"validation-miss-audit.json").write_text(json.dumps(dict(counts=counts,records=records),indent=2))
    return counts


if __name__ == "__main__":
    print(audit())
