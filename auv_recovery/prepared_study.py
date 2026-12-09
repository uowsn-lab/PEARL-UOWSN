"""Frozen pre-failure evidence sweep on the earlier paired recovery tasks."""
from collections import Counter
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import argparse
from random import Random

import numpy as np

from .prepared_recovery import Config, geometry, ideal, paid, release
from .relay_prefix import layout
from .relay_turn_study import ROOT, field, target_of
from .observed_relay import archive, jitter, loss_table, read_station, warming


OUT=Path("output/prepared-recovery")
PREFIXES=(0,1,2,4,8,16,24)


def rows(group):
    with gzip.open(ROOT/(group+".jsonl.gz"),"rt",encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            g=layout(row["seed"],row["topology"])
            inputs=field(row["seed"],g)
            target=target_of(g,inputs[0])
            assert target==row["target"]
            yield row,g,inputs,target


def ideal_group(group):
    results={}
    for row,g,inputs,target in rows(group):
        if target is None or target<0:
            continue
        obs,noise,losses,_=inputs
        for percent in (25,50,75,100):
            cut=g.n*percent//100
            cells=results.setdefault(percent,Counter())
            cells["positive"]+=1
            cells["target_released"]+=release(g.ids[target],cut)<=0
            for hubs in ("X","Y","XY"):
                out=ideal(g,obs,noise,losses,cut,hubs)
                assert out is None or out==target
                cells[hubs]+=out==target
    return results


def experiment(group,configs,trace=None,cut_percent=100):
    scores={key:Counter() for key in configs}
    blocks={key:[] for key in configs}
    for i,(row,g,inputs,target) in enumerate(rows(group)):
        pos=target is not None and target>=0
        for key,config in configs.items():
            out=paid(g,inputs,row["seed"],g.n*cut_percent//100,config)
            result=out["output"]
            assert result is None or result==target
            assert out["storage"]<=config.storage
            c=scores[key]
            old=row["arms"]["feedback"]["output"]
            if i%32==0:
                blocks[key].append([0,0])
            blocks[key][-1][0]+=pos
            blocks[key][-1][1]+=pos and result==target
            c.update(missions=1,positive=int(pos),certified=int(pos and result==target),
                     any_cert=int(result is not None),before=out["before"],after=out["after"],
                     positives_origin=int(pos and out["origin"]),known_positive_wins=int(pos and old is None and result==target),
                     known_positive_losses=int(pos and old==target and result is None))
            c["max_storage"]=max(c["max_storage"],out["storage"])
            if trace is not None:
                trace.write(json.dumps(dict(group=group,seed=row["seed"],strategy=key,target=target,**out))+"\n")
    for key,values in blocks.items():
        arr=np.array(values).reshape(-1,26,2)
        index=np.random.default_rng(41263).integers(26,size=(3000,len(arr),26))
        totals=arr[np.arange(len(arr))[None,:,None],index].sum(axis=(1,2))
        scores[key]["rate_ci"]=np.quantile(totals[:,1]/totals[:,0],[.025,.975]).tolist()
    return scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--diagnose",action="store_true")
    parser.add_argument("--poses",action="store_true")
    parser.add_argument("--gulf",action="store_true")
    args=parser.parse_args()
    if args.audit:
        audit()
        return
    if args.diagnose:
        diagnose()
        return
    if args.poses:
        pose_study()
        return
    if args.gulf:
        pose_study(gulf=True)
        return
    OUT.mkdir(exist_ok=True,parents=True)
    names=("fresh_ring","fresh_chain","fresh_branch")
    benchmark={name:ideal_group(name) for name in names}
    (OUT/"ideal.json").write_text(json.dumps(benchmark,indent=2))
    print("ideal",benchmark["fresh_chain"],flush=True)
    configs={f"k{k}_r{r}_b{b}":Config(k,r,use_origin=True,batch=b)
             for k in (4,8,16,24) for r in (1,2,3) for b in (1,8)}
    dev={}
    for topology in ("ring","chain","branch"):
        dev[topology]=experiment("new_"+topology,configs)
        print("development",topology,flush=True)
    # One setting across all topologies; deterministic tie break on pre-failure bytes.
    def key(name):
        counts=[v[name]["certified"] for v in dev.values()]
        return min(counts),sum(counts),-sum(v[name]["before"] for v in dev.values())
    chosen=max(configs,key=key)
    (OUT/"development.json").write_text(json.dumps(dict(chosen=chosen,results=dev),indent=2))
    config=configs[chosen]
    sweep={"k"+str(k):Config(k,config.copies,use_origin=True,batch=config.batch) for k in PREFIXES}
    sweep["y_only"]=Config(config.prefix,config.copies,batch=config.batch)
    sweep["single"]=Config(config.prefix,config.copies,use_origin=True)
    sweep["small_store"]=Config(config.prefix,config.copies,32,True,config.batch)
    scores={}
    mixed={}
    with gzip.open(OUT/"frozen-missions.jsonl.gz","wt",encoding="utf-8") as f:
        for name in names:
            scores[name]=experiment(name,sweep,f)
            mixed[name]=experiment(name,{"frozen":config},cut_percent=50)
            print(name,chosen,scores[name]["k"+str(config.prefix)],flush=True)
    coasts={name:experiment(name,{"frozen":config}) for name in ("west","east")}
    (OUT/"results.json").write_text(json.dumps(dict(selected=chosen,scores=scores,midpoint=mixed,
             transfer=coasts,configs={key:vars(c) for key,c in sweep.items()}),indent=2))


def audit():
    results=json.loads((OUT/"results.json").read_text())
    configs={key:Config(**c) for key,c in results["configs"].items()}
    with gzip.open(OUT/"frozen-missions.jsonl.gz","rt",encoding="utf-8") as f:
        for group,expected in results["scores"].items():
            assert experiment(group,configs)==expected
            for row,g,inputs,target in rows(group):
                for key,c in configs.items():
                    actual=paid(g,inputs,row["seed"],g.n,c)
                    assert json.loads(next(f))==dict(group=group,seed=row["seed"],strategy=key,target=target,**actual)
        assert f.readline()==""
    for group in results["scores"]:
        actual=ideal_group(group)
        assert json.loads(json.dumps(actual))==json.loads((OUT/"ideal.json").read_text())[group]
    print("All three topologies, certificates, resource traces and ideal groups verified.")


def diagnose():
    results=json.loads((OUT/"results.json").read_text())
    key=results["selected"].split("_")[0]
    c=Config(**results["configs"][key])
    counts=Counter()
    needed=Counter()
    for row,g,inputs,target in rows("fresh_chain"):
        if target is None or target<0:
            continue
        seed=row["seed"]
        obs,noise,losses,cal=inputs
        # How much of the history has to exist for the already-resolved ideal?
        if ideal(g,obs,noise,losses,g.n)==target:
            threshold=(100*(g.ids[target]+1)+g.n-1)//g.n
            needed[threshold]+=1
        r=paid(g,inputs,seed,g.n,c,diagnostics=True)
        if r["output"]==target:
            counts["success"]+=1
            continue
        if not r["feasible_y"]:
            counts["no_budgeted_Y_contact"]+=1
        elif r["y_at_deadline"]!=target:
            counts["no_complete_proof_at_Y"]+=1
            no_loss=paid(g,(obs,noise,[0.]*41,cal),seed,g.n,c)["output"]==target
            extra_power=paid(replace(g,battery=1000),inputs,seed,g.n,c)["output"]==target
            counts["loss_only_counterfactual_recovers"]+=no_loss
            counts["node_battery_only_counterfactual_recovers"]+=extra_power
            counts["either_recovers"]+=no_loss or extra_power
        elif r["attempts"]==0:
            counts["no_funded_attempt_before_return"]+=1
        else:
            counts["all_terminal_attempts_lost"]+=1
    assert sum(counts[k] for k in ("success","no_budgeted_Y_contact","no_complete_proof_at_Y",
                                   "no_funded_attempt_before_return","all_terminal_attempts_lost"))==1094
    cumulative={p:sum(n for q,n in needed.items() if q<=p) for p in range(101)}
    (OUT/"diagnostic.json").write_text(json.dumps(dict(chain=counts,ideal_by_percent=cumulative),indent=2))
    print(counts,"first ideal 90% cutoff",min(p for p,n in cumulative.items() if n>=985))


def pose_choice(g):
    arrival,last=geometry(g,"Y")
    first=arrival+(4-arrival)%5
    return (max(0,(last-first)//5+1),-first,-g.y_standoff)


def gulf_rows(topology):
    for yi,year in enumerate((2022,2023,2024)):
        history=[warming(read_station(OUT/"sources"/f"{station}h{year}.txt.gz",year))
                 for station in (42019,42020)]
        for rep in range(26*32):
            seed=96000000+yi*26*32+rep
            rng=Random(seed*100+92)
            g=layout(seed,topology)
            start=336*(rep//32)+rng.randrange(6,336-g.n+1)
            obs={h:series[start:start+g.n].tolist() for h,series in zip("XY",history,strict=True)}
            losses=loss_table(rng.choice(archive()[1])[3])
            cal=jitter(g.deadline,rng)
            inputs=(obs,[rng.random() for _ in range(g.deadline)],losses,cal)
            yield dict(seed=seed,topology=topology),g,inputs,target_of(g,obs)


def pose_study(gulf=False):
    results=json.loads((OUT/"results.json").read_text())
    c=Config(**results["configs"][results["selected"].split("_")[0]])
    record={}
    groups=("standard","chain","branch") if gulf else ("fresh_ring","fresh_chain","fresh_branch","east","west")
    for group in groups:
        outcomes=[]
        distances=Counter()
        for row,original,inputs,target in (gulf_rows(group) if gulf else rows(group)):
            seed=row["seed"]
            # Transfer the new chain policy to the original two station pairs.
            topology="chain" if group in ("west","east") else row["topology"]
            fixed=original if original.return_edge==(topology!="chain") else layout(seed,topology)
            poses=[fixed]+[layout(seed,topology,y_read_fraction=p) for p in (.25,.5)]
            g=max(poses,key=pose_choice)
            distances[g.y_standoff]+=1
            positive=target is not None and target>=0
            scores=[]
            for candidate,k,factor in ((fixed,24,1),(g,8,1),(g,16,1),(g,24,1),(g,24,2),(g,24,4)):
                r=paid(candidate,inputs,seed,candidate.n,replace(c,prefix=k),
                       mobile_loss_factor=factor if candidate.y_standoff>1 else 1)
                assert r["output"] is None or r["output"]==target
                scores.append(int(positive and r["output"]==target))
            outcomes.append([int(positive)]+scores)
        a=np.array(outcomes)
        blocks=a.reshape(-1,26,32,7).sum(axis=2)
        indices=np.random.default_rng(41263).integers(26,size=(3000,len(blocks),26))
        sums=blocks[np.arange(len(blocks))[None,:,None],indices].sum(axis=(1,2))
        cells={}
        for i,name in enumerate(("fixed","k8","k16","k24","double_loss","quad_loss"),1):
            rate=sums[:,i]/sums[:,0]
            delta=a[:,i]-a[:,1]
            cells[name]=dict(positive=int(a[:,0].sum()),certified=int(a[:,i].sum()),
                             ci=np.quantile(rate,[.025,.975]).tolist(),wins=int(sum(delta>0)),losses=int(sum(delta<0)))
        record[group]=dict(results=cells,chosen_distance=distances)
        if group in results["scores"]:
            assert cells["fixed"]["certified"]==results["scores"][group]["k24"]["certified"]
        print(group,cells["k24"],flush=True)
    if gulf:
        record["sources"]={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted((OUT/"sources").glob("*.gz"))}
    (OUT/("gulf.json" if gulf else "poses.json")).write_text(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
