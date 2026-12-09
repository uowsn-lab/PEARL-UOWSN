"""Paired predeparture versus paid in-sortie progress decisions on fixed optical grants."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from .observed_relay import (EAST_START, START, TRAIN, archive, jitter, loss_table, plan_task,
                             read_station, run_plan, slice_pair, warming, worlds)
from .relay_prefix import UNKNOWN, conjunction, execute, layout, samples, two_visit_floor, verdict
from .relay_prefix_study import PREDICTIONS, score
from .turn_service import TurnContact


ROOT=Path("output/relay-turn")
NEW=91000000
FRESH=93000000
NTRAIN=6000
ARMS=("relay","direct","hybrid","screened","timer","blind","feedback")
DELAYS=(0,1)


def simulate(g,plan,inputs,control=None,delay=0):
    obs,noise,losses,cal=inputs
    if control is None:
        return run_plan(g,plan,obs,noise,losses,cal),None
    ctl=TurnContact(delay,control)
    out=execute(g,obs,noise,*plan,frame_losses=losses,calendar=cal,turn=ctl)
    return out,ctl


def target_of(g,obs):
    return verdict([conjunction(obs["X"][j],obs["Y"][j]) for j in g.ids])


def payoff(row,target):
    return (row["output"] is not None)*(1+2*(target is not None and target>=0))


def training(seed):
    rng=Random(seed)
    topology=rng.choice(("standard","chain","branch"))
    g=layout(seed,topology)
    year=rng.choice(TRAIN)
    obs=slice_pair(year,rng.randrange(365*24-g.n+1),g.n)
    target=target_of(g,obs)
    inputs=(obs,[rng.random() for _ in range(g.deadline)],
            loss_table(rng.choice(archive()[1])[3]),jitter(g.deadline,rng))
    rows=[]
    for h in ("X","Y"):
        plan=(h,rng.choice(("filter","filterfit","exact","pull")),rng.choice((4,8,len(g.ids))))
        for delay in DELAYS:
            switched,c=simulate(g,plan,inputs,lambda _:True,delay)
            if c.features is None:
                continue
            stayed,s=simulate(g,plan,inputs,lambda _:False,delay)
            assert c.rx==s.rx and c.features==s.features
            rows.append([c.features,payoff(switched,target)-payoff(stayed,target)])
    return rows


def fit(pool):
    all_rows=[row for rows in pool.map(training,range(89000000,89000000+NTRAIN),chunksize=24)
              for row in rows]
    x=np.array([v for v,_ in all_rows])
    y=np.array([v for _,v in all_rows])
    result={}
    for mode,n in (("blind",8),("feedback",13)):
        a=x[:,:n]
        penalty=np.eye(n)*5
        penalty[0,0]=0
        result[mode]=np.linalg.solve(a.T@a+penalty,a.T@y).tolist()
    return dict(weights=result,training_states=len(y),training_missions=NTRAIN,
                switch_better=int((y>0).sum()),stay_better=int((y<0).sum()))


def decision(mode,weights):
    if mode=="timer":
        return lambda _:True
    w=weights[mode]
    return lambda x:sum(a*b for a,b in zip(w,x))>0


@lru_cache(10)
def new_station(s,y):
    return warming(read_station(ROOT/"sources"/f"{s}h{y}.txt.gz",y))


def field(seed,g):
    if seed<NEW:
        _,_,_,noise,cases=worlds(seed,g)
        obs,losses,cal=cases["variable"]
    else:
        unseen=seed>=FRESH
        yi,rem=divmod(seed-(FRESH if unseen else NEW),26*32)
        year=(2021,2025)[yi] if unseen else 2022+yi
        rng=Random(seed*100+92)
        start=336*(rem//32)+rng.randrange(6,336-g.n+1)
        obs={node:new_station(s,year)[start:start+g.n].tolist()
             for node,s in zip("XY",("41009","41013"))}
        losses=loss_table(rng.choice(archive()[1])[3])
        cal=jitter(g.deadline,rng)
        noise=[rng.random() for _ in range(g.deadline)]
    return obs,noise,losses,cal


def counterfactual(g,plan,inputs,variant,weights):
    mode,delay=variant[:2]
    if mode in ("direct","relay"):
        return simulate(g,plan,inputs)
    return simulate(g,plan,inputs,decision(mode,weights),delay)


def audit_result(g,states,target,out):
    assert out["time"]<=g.deadline and out["energy4"]<=g.energy4 and out["node_energy"]<=g.battery
    if out["output"] is not None:
        proof=list(map(int,out["proof"]))
        assert verdict(proof)==out["output"]==target
        assert all(a==UNKNOWN or a==b for a,b in zip(proof,states,strict=True))


def mission(task,weights):
    seed,topology,options=task
    g=layout(seed,topology)
    computed=plan_task(g,seed,False,("joint","joint_X","joint_Y","direct"))
    if options is not None:
        assert all(tuple(computed[a])==tuple(options[a]) for a in ("joint","joint_Y","direct"))
    options=computed
    relay,visit=tuple(options["joint"]),tuple(options["direct"])
    relays={h:tuple(options["joint_"+h]) for h in ("X","Y")}
    variants=[("relay",0,relay[0]),("direct",0,visit[0])]+[
        (m,d,h) for m in ("timer","blind","feedback") for h in ("X","Y") for d in DELAYS]
    scores={v:[0]*4 for v in variants}
    for i in range(PREDICTIONS):
        truth,obs,noise=samples(g,seed*100+10+i,"standard")
        inputs=(obs,noise,None,None)
        pos=any(truth["X"][j] and truth["Y"][j] for j in g.ids)
        forecasts={}
        for v,p in zip(variants[:2],(relay,visit)):
            forecasts[v]=simulate(g,p,inputs)[0]
        for h,p in relays.items():
            for delay in DELAYS:
                turn,c=simulate(g,p,inputs,lambda _:True,delay)
                wait=simulate(g,p,inputs,lambda _:False,delay)[0] if c.turned else turn
                for mode in ("timer","blind","feedback"):
                    forecasts[mode,delay,h]=turn if c.turned and decision(mode,weights)(c.features) else wait
        for v,r in forecasts.items():
            for k,value in enumerate(score(r,pos,g)):
                scores[v][k]+=value
    best=lambda subset:max(subset,key=scores.get)
    # Stable ties: the legacy portfolio prefers relay to direct. The timing-only,
    # blind and evidence policies each retain the simpler preceding portfolios.
    fixed=best(variants[:2])
    screened=variants[0] if fixed[0]=="direct" and not two_visit_floor(g) else fixed
    selected=[variants[0],variants[1],fixed,screened,best(variants[:6]),best(variants[:10]),best(variants)]
    inputs=field(seed,g)
    obs=inputs[0]
    states=[conjunction(obs["X"][j],obs["Y"][j]) for j in g.ids]
    target=verdict(states)
    results={}
    def record(v,out,c):
        audit_result(g,states,target,out)
        return dict(plan=v,output=out["output"],time=out["time"],wire=out["wire"],
                    visits=out["visits"],energy4=out["energy4"],node_energy=out["node_energy"],
                    proof=out["proof"],message=c.rx if c else None,charged=c.progress_bytes if c else 0,
                    turned=c.turned if c else False)
    for v in set(selected):
        out,c=counterfactual(g,visit if v[0]=="direct" else relays[v[2]],inputs,v,weights)
        results[v]=record(v,out,c)
    return dict(seed=seed,topology=topology,relays=relays,direct=visit,states=states,target=target,
                deadline=g.deadline,energy4=g.energy4,battery=g.battery,
                arms={a:results[v] for a,v in zip(ARMS,selected,strict=True)})


def groups(name):
    if name in ("west","east"):
        directory=Path("output/observed-relay")
        if name=="east":
            directory=directory/"atlantic"
        with gzip.open(directory/"missions.jsonl.gz","rt",encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                yield row["seed"],"standard",row["plans"][0]
    else:
        topology={"ring":"standard","chain":"chain","branch":"branch"}[name.split("_")[1]]
        fresh=name.startswith("fresh")
        start=FRESH if fresh else NEW
        for seed in range(start,start+(2 if fresh else 3)*26*32):
            yield seed,topology,None


def summarize(rows):
    n=len(rows)
    years=n//(26*32)
    positives=np.array([r["target"] is not None and r["target"]>=0 for r in rows])
    known=int(positives.sum())
    rates={}
    cert={}
    for arm in ARMS:
        outputs=[r["arms"][arm] for r in rows]
        ok=np.array([v["output"] is not None for v in outputs])
        cert[arm]=ok & positives
        npos=int(cert[arm].sum())
        rates[arm]=dict(positive=npos/known,overall=float(ok.mean()),positive_count=npos,
                        wire=float(np.mean([v["wire"] for v in outputs])),
                        time=float(np.mean([v["time"] if success else row["deadline"]
                                             for v,success,row in zip(outputs,ok,rows)])),
                        turns=sum(v["turned"] for v in outputs),reports=sum(v["message"] is not None for v in outputs),
                        sent=sum(v["charged"]>0 for v in outputs),progress_bytes=sum(v["charged"] for v in outputs),
                        selection=Counter(v["plan"][0] for v in outputs))
    draw=np.random.default_rng(41263).integers(26,size=(3000,years,26))
    yi=np.arange(years)[None,:,None]
    denom=positives.reshape(years,26,32).sum(axis=2)[yi,draw].sum(axis=(1,2))
    paired={}
    for a,b in (("hybrid","relay"),("screened","hybrid"),("timer","hybrid"),("blind","timer"),
                ("feedback","hybrid"),("feedback","blind")):
        delta=cert[a].astype(int)-cert[b]
        block=delta.reshape(years,26,32).sum(axis=2)
        boot=block[yi,draw].sum(axis=(1,2))/denom
        turns=np.array([r["arms"][a]["turned"] for r in rows])
        paired[a+"-"+b]=dict(wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                              turned_wins=int(((delta>0)&turns).sum()),turned_losses=int(((delta<0)&turns).sum()),
                              ci=np.quantile(boot,[.025,.975]).tolist())
    return dict(n=n,identified_positive=known,unknown=sum(r["target"] is None for r in rows),
                rates=rates,paired=paired)


def main():
    from functools import partial
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--audit-only",action="store_true")
    args=p.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    model_path=ROOT/"decision.json"
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.audit_only:
            model=json.loads(model_path.read_text())
        else:
            model=fit(pool)
            model_path.write_text(json.dumps(model,indent=2))
        results={}
        for name in ("west","east","new_ring","new_chain","new_branch","fresh_ring","fresh_chain","fresh_branch"):
            path=ROOT/(name+".jsonl.gz")
            jobs=list(groups(name))
            worker=partial(mission,weights=model["weights"])
            if not args.audit_only:
                with gzip.open(path,"wt",encoding="utf-8") as f:
                    for row in pool.map(worker,jobs,chunksize=16):
                        f.write(json.dumps(row,separators=(",",":"))+"\n")
            with gzip.open(path,"rt",encoding="utf-8") as f:
                rows=list(map(json.loads,f))
            assert [r["seed"] for r in rows]==[j[0] for j in jobs]
            if args.audit_only:
                # Rebuild every executed action from its trace and verify control-dependent
                # communications. Recompute all predeparture forecasts on a fixed subset.
                for r in rows:
                    g=layout(r["seed"],r["topology"])
                    inputs=field(r["seed"],g)
                    target=target_of(g,inputs[0])
                    assert target==r["target"]
                    seen={}
                    for arm,v in r["arms"].items():
                        variant=tuple(v["plan"])
                        if variant not in seen:
                            plan=r["direct"] if variant[0]=="direct" else r["relays"][variant[2]]
                            seen[variant]=counterfactual(g,plan,inputs,variant,model["weights"])
                        out,c=seen[variant]
                        audit_result(g,r["states"],target,out)
                        assert all(out[k]==v[k] for k in ("output","time","wire","visits","proof","energy4","node_energy"))
                        assert v["turned"]==bool(c and c.turned) and v["charged"]==(c.progress_bytes if c else 0)
                        assert v["message"]==(list(c.rx) if c and c.rx else None)
                for index in range(0,len(rows),113):
                    assert json.loads(json.dumps(worker(jobs[index])))==rows[index]
            results[name]=summarize(rows)
            print(name,len(rows),"verified",flush=True)
    results["sources"]={p.name:{"sha256":sha256(p.read_bytes()).hexdigest(),
                                  "url":"https://www.ndbc.noaa.gov/data/historical/stdmet/"+p.name}
                        for p in sorted((ROOT/"sources").glob("*.txt.gz"))}
    path=ROOT/"results.json"
    if args.audit_only:
        assert results==json.loads(path.read_text())
    else:
        path.write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
