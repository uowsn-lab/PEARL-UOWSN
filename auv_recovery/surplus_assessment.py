"""Publish all cells, without pooling related weather blocks or topologies."""
from collections import Counter
import csv
import gzip
import json

from .surplus_study import DIR, OUT, lock


def main():
    assert json.loads((DIR/"freeze.json").read_text())==lock()
    cuts = json.loads((OUT/"gulf-deadline-cuts.json").read_text())
    cut_keys = {(r["seed"],r["topology"],r["scenario"]) for r in cuts}
    totals = Counter()
    cells = []
    for stage in ("gulf","atlantic","pacific","atlantic2021","california","fresh"):
        stats = json.loads((DIR/(stage+".json")).read_text())
        with gzip.open(DIR/(stage+"-missions.jsonl.gz"),"rt") as f:
            rows = list(map(json.loads,f))
        assert len(rows)==3744
        if stage=="fresh":
            bounds = json.loads((DIR/"fresh-oracle.json").read_text())
            assert all(v[2]==v[3] for v in bounds.values())
        else:
            prior = json.loads((OUT/(stage+".json")).read_text())
            bounds = {k:[v["positive"],v["paid_oracle"],v["rescheduled_witness"],v["relaxed_y"]]
                      for k,v in prior.items()}
            with gzip.open(OUT/(stage+"-missions.jsonl.gz"),"rt") as f:
                unresolved = {(r["seed"],r["topology"],r["scenario"]) for r in map(json.loads,f)
                              if r.get("oracle") and r["oracle"][2] and not r["oracle"][3]}
            assert unresolved==(cut_keys if stage=="gulf" else set())
        for key,st in stats.items():
            topology,scenario = key.split("/")
            matched = [r for r in rows if r["topology"]==topology and r["scenario"]==scenario]
            pos = [r for r in matched if r["target"] is not None and r["target"]>=0]
            neg = [r for r in matched if r["target"]==-1]
            def hit(r,arm):
                return r["arms"][arm][0]==r["target"]
            gained = sum(hit(r,"surplus") and not hit(r,"baseline") for r in pos)
            lost = sum(hit(r,"baseline") and not hit(r,"surplus") for r in pos)
            hits = sum(hit(r,"surplus") for r in pos)
            old = sum(hit(r,"baseline") for r in pos)
            arm = st["arms"]["surplus"]
            assert hits==arm["hit"]==old+gained-lost and len(pos)==st["positive"]==bounds[key][0]
            wrong = sum(r["arms"]["surplus"][0] is not None and not hit(r,"surplus") for r in matched)
            negative = sum(hit(r,"surplus") for r in neg)
            bg_lost = sum(r["background_lost"] for r in matched)
            bg_new = sum(r["background_gained"] for r in matched)
            lo,hi = arm["rate_ci"]
            totals.update(rows=len(matched),positive=len(pos),negative=len(neg),unknown=len(matched)-len(pos)-len(neg),
                          positive_hits=hits,negative_hits=negative,wrong=wrong,gains=gained,losses=lost,
                          background_lost=bg_lost,background_gained=bg_new,
                          cells=1,point_pass=int(100*hits>=95*len(pos)),ci_pass=int(lo>=.95))
            cells.append(dict(cohort=stage,topology=topology,condition=scenario,positive=len(pos),
                              incumbent=old,first_freeze=st["arms"]["wake"]["hit"],final=hits,
                              percent=round(100*hits/len(pos),3),ci_low=round(100*lo,3),ci_high=round(100*hi,3),
                              paired_gain=gained,paired_loss=lost,paired_ci_low_pp=round(100*arm["delta_ci"][0],3),
                              paired_ci_high_pp=round(100*arm["delta_ci"][1],3),
                              paid_frame_optimum=bounds[key][1],reallocated_optimum=bounds[key][2],
                              negative_tasks=len(neg),negative_certified=negative,wrong=wrong,
                              background_lost=bg_lost,background_gained=bg_new))
    assert totals["wrong"]==0 and totals["rows"]==22464 and len(cells)==54
    with (DIR/"conditions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    (DIR/"assessment.json").write_text(json.dumps(totals,indent=2))
    print(totals)


if __name__=="__main__":
    main()
