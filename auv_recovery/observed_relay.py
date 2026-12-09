"""Replay prefix protocols against paired hourly ocean measurements and laboratory BER tables."""
import argparse
from calendar import isleap
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date
from functools import lru_cache
import gzip
from hashlib import md5, sha256
import json
from math import expm1, log1p
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from .relay_prefix import UNKNOWN, conjunction, direct, execute, layout, samples, two_visit_floor, verdict
from .relay_prefix_study import PREDICTIONS, plans, score, select_plans


ROOT = Path("output/observed-relay")
TRAIN = (2017,2018,2019)
YEARS = tuple(range(2020,2026))
STATIONS = ("46013","46026")
EAST = ("44009","44025")
BLOCK = 336
PER_BLOCK = 32
START = 81000000
EAST_START = 82000000
BER_FILES = {
    "Dataset_2_clean_water_comparison_between_distances.csv":"6022f42fa5ab7b4e8ad4f6543809dfeb",
    "Dataset_4_water_pump_comparison_between_distances.csv":"600ff889cf7ad43d3ed2c37228e24fd2",
}
ARMS = ("direct","raw","exact_Y","exact_mobile","joint_Y","compact_mobile","joint")
CASES = ("synthetic","shuffled","observed","ber","variable","calibrated")


def read_station(path,year):
    """Keep actual UTC hours. Resolve multiple valid within-hour samples by their median."""
    buckets = defaultdict(list)
    with gzip.open(path,"rt",encoding="ascii") as f:
        col = f.readline().split().index("WTMP")
        units = f.readline().split()
        assert units[col]=="degC"
        for line in f:
            row = line.split()
            y,m,d,h = map(int,row[:4])
            if y!=year:  # some annual exports include 23:50 of the previous UTC year
                continue
            assert 0<=h<24
            value = float(row[col])
            if value!=999.:
                assert -3<=value<=45
                idx = 24*(date(y,m,d)-date(y,1,1)).days+h
                buckets[idx].append(round(10*value))
    raw = np.full((365+isleap(year))*24,np.nan)
    for i,values in buckets.items():
        raw[i]=median(values)/10
    return raw


def warming(raw):
    # Preserve missing endpoints and the first six hours of each calendar year.
    x = np.full(len(raw),UNKNOWN,dtype=np.uint8)
    delta = np.round(raw[6:]-raw[:-6],3)
    x[6:] = np.where(np.isfinite(delta),delta>=.2,UNKNOWN)
    return x


@lru_cache(maxsize=None)
def archive(east=False):
    bits = {}
    sources = {}
    quality = {}
    for s in EAST if east else STATIONS:
        for y in YEARS if east else TRAIN+YEARS:
            name=f"{s}h{y}.txt.gz"
            path=ROOT/"sources"/name
            raw=read_station(path,y)
            x=warming(raw)
            bits[s,y]=x
            quality[name]={"hours":len(raw),"valid_temperature":int(np.isfinite(raw).sum()),
                           "valid_changes":int((x!=UNKNOWN).sum()),"positive_changes":int((x==1).sum())}
            sources[name]=dict(url="https://www.ndbc.noaa.gov/data/historical/stdmet/"+name,
                               sha256=sha256(path.read_bytes()).hexdigest())
    measurements=[]
    for name,checksum in BER_FILES.items():
        path=ROOT/"sources"/name
        assert md5(path.read_bytes()).hexdigest()==checksum
        sources[name]=dict(url="https://zenodo.org/records/17256508/files/"+name,
                           sha256=sha256(path.read_bytes()).hexdigest())
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f,delimiter=";"):
                for modulation in ("64QAM","128QAM","256QAM"):
                    measurements.append((name,row["Distance"].strip(),modulation,float(row[modulation])))
    assert len(measurements)==54
    return bits,measurements,sources,quality


def slice_pair(year,start,n,east=False):
    bits=(archive(True) if east else archive())[0]
    return {node:bits[s,year][start:start+n].tolist() for node,s in zip("XY",EAST if east else STATIONS)}


def jitter(d,rng):
    calendar=[]
    while len(calendar)<d:
        order=list(range(4))
        rng.shuffle(order)
        calendar.extend(order+[4])
    return calendar[:d]


@lru_cache(54)
def loss_table(ber):
    return tuple(-expm1(8*size*log1p(-ber)) for size in range(41))


def run_plan(g,plan,obs,noise,losses,calendar):
    h,m,k=plan
    if m=="direct":
        return direct(g,obs,noise,h,frame_losses=losses)
    return execute(g,obs,noise,h,m,k,frame_losses=losses,calendar=calendar)


def plan_task(g,seed,calibrated,arms=ARMS):
    candidates=list(plans(len(g.ids)))
    forecast={p:[0]*4 for p in candidates}
    for i in range(PREDICTIONS):
        rseed=seed*100+10+i
        if calibrated:
            rng=Random(rseed)
            y=rng.choice(TRAIN)
            start=rng.randrange(24*(365+isleap(y))-g.n+1)
            obs=slice_pair(y,start,g.n)
            states=[conjunction(obs["X"][j],obs["Y"][j]) for j in g.ids]
            target=verdict(states)
            pos=target is not None and target>=0
            losses=loss_table(rng.choice(archive()[1])[3])
            cal=jitter(g.deadline,rng)
            noise=[rng.random() for _ in range(g.deadline)]
        else:
            truth,obs,noise=samples(g,rseed,"standard")
            pos=any(truth["X"][j] and truth["Y"][j] for j in g.ids)
            losses=cal=None
        for p in candidates:
            vals=score(run_plan(g,p,obs,noise,losses,cal),pos,g)
            for k,v in enumerate(vals):
                forecast[p][k]+=v
    chosen=select_plans(g,candidates,forecast)[0]
    return {a:chosen[a] for a in arms}


def coordinates(seed):
    group,rep=divmod(seed-(EAST_START if seed>=EAST_START else START),PER_BLOCK)
    yi,block=divmod(group,26)
    return YEARS[yi],block,rep


def worlds(seed,g):
    year,block,_=coordinates(seed)
    rng=Random(seed*100+92)
    # The six-hour antecedent is also inside the chosen test block.
    start=block*BLOCK+rng.randrange(6,BLOCK-g.n+1)
    measured=slice_pair(year,start,g.n,east=seed>=EAST_START)
    shuffled={s:rng.sample(x,len(x)) for s,x in measured.items()}
    index=rng.randrange(54)
    losses=loss_table(archive()[1][index][3])
    calendar=jitter(g.deadline,rng)
    truth,synth,noise=samples(g,seed*100+91,"standard")
    data={"synthetic":(synth,None,None),"shuffled":(shuffled,None,None),
          "observed":(measured,None,None),"ber":(measured,losses,None),
          "variable":(measured,losses,calendar),"calibrated":(measured,losses,calendar)}
    return start,index,truth,noise,data


def mission(seed,expected=None):
    g=layout(seed,"standard")
    selected=([plan_task(g,seed,flag) for flag in (False,True)] if expected is None else expected["plans"])
    start,index,truth,noise,cases=worlds(seed,g)
    year,block,_=coordinates(seed)
    rec=dict(seed=seed,year=year,block=block,start_hour=start,ber_row=index,
             plans=selected,deadline=g.deadline,ids=g.ids,two_visit_possible=two_visit_floor(g),cases={})
    for name,(obs,losses,cal) in cases.items():
        states=[conjunction(obs["X"][j],obs["Y"][j]) for j in g.ids]
        target=verdict(states) if name!="synthetic" else verdict([truth["X"][j]*truth["Y"][j] for j in g.ids])
        rows={}
        reused={}
        for arm,p in selected[int(name=="calibrated")].items():
            p=tuple(p)
            if p not in reused:
                r=run_plan(g,p,obs,noise,losses,cal)
                out=r["output"]
                assert r["time"]<=g.deadline and r["energy4"]<=g.energy4 and r["node_energy"]<=g.battery
                if out is not None:
                    assert out==target==verdict(states)
                    proof=list(map(int,r["proof"]))
                    assert verdict(proof)==out and all(a==UNKNOWN or a==b for a,b in zip(proof,states,strict=True))
                reused[p]=[out,r["wire"],r["time"],r["visits"],r["energy4"],r["node_energy"],r["proof"]]
            rows[arm]=reused[p]
        rec["cases"][name]=dict(target=target,states=states,rows=rows)
    return rec


def aggregate(records):
    """Stratify by year, resample paired 14-day blocks, keep their repeated layouts together."""
    totals=np.zeros((len(CASES),len(ARMS),len(YEARS),26,9),dtype=float)
    denominator=defaultdict(lambda:defaultdict(int))
    paired=defaultdict(lambda:defaultdict(lambda:[0,0]))
    rescued=defaultdict(lambda:defaultdict(int))
    for rec in records:
        yi=YEARS.index(rec["year"])
        for si,(name,case) in enumerate(rec["cases"].items()):
            assert name==CASES[si]
            target=case["target"]
            positive=target is not None and target>=0
            unknown=target is None
            denominator[name]["indeterminate"]+=unknown
            denominator[name]["indeterminate_but_positive"]+=unknown and 1 in case["states"]
            if positive and not rec["two_visit_possible"]:
                rescued[name]["positive_tasks"]+=1
            for ai,arm in enumerate(ARMS):
                out,wire,t,visits,*_=case["rows"][arm]
                ok=out is not None
                totals[si,ai,yi,rec["block"]]+=[1,positive,ok,positive and ok,wire,
                                                   t if ok else rec["deadline"],visits,unknown,
                                                   unknown and 1 in case["states"]]
                if positive:
                    if not rec["two_visit_possible"]:
                        rescued[name][arm]+=ok
                    d=int(case["rows"]["joint"][0] is not None)-int(ok)
                    if d:
                        paired[name][arm][0 if d>0 else 1]+=1
    rng=np.random.default_rng(61180)
    draw=rng.integers(26,size=(3000,len(YEARS),26))
    # Sensitivity to longer spells: resample runs of four neighboring fortnights.
    starts=rng.integers(26,size=(3000,len(YEARS),7))
    runs=((starts[:,:,:,None]+np.arange(4))%26).reshape(3000,len(YEARS),28)[:,:,:26]
    years=np.arange(len(YEARS))[None,:,None]
    out={}
    for si,name in enumerate(CASES):
        overall={}
        boot={}
        long_boot={}
        for ai,arm in enumerate(ARMS):
            mat=totals[si,ai]
            n,pos,ok,pok,wire,time,visits,unknown,mandatory=mat.sum(axis=(0,1))
            b=mat[years,draw].sum(axis=(1,2))
            boot[arm]=b[:,3]/b[:,1]
            by_run=mat[years,runs].sum(axis=(1,2))
            long_boot[arm]=by_run[:,3]/by_run[:,1]
            annual={}
            for y,(ny,py,oy,sy,_,_,_,uy,_) in zip(YEARS,mat.sum(axis=1)):
                annual[y]=dict(tasks=int(ny),positives=int(py),certified_positive=int(sy),
                               indeterminate=int(uy),overall=oy/ny,positive_rate=sy/py if py else None)
            overall[arm]=dict(positive_rate=pok/pos,overall=ok/n,positives=int(pos),certified_positive=int(pok),
                              all_positive_bounds=[pok/(pos+unknown),pok/(pos+mandatory)],
                              mean_wire=wire/n,capped_seconds=time/n,visits=visits/n,annual=annual)
        out[name]=dict(arms=overall,**denominator[name],two_visit_infeasible=rescued[name],paired_vs={})
        for arm in ("exact_Y","exact_mobile","compact_mobile"):
            delta=boot["joint"]-boot[arm]
            out[name]["paired_vs"][arm]=dict(wins_losses=paired[name][arm],ci=np.quantile(delta,[.025,.975]).tolist(),
                ci_56day=np.quantile(long_boot["joint"]-long_boot[arm],[.025,.975]).tolist())
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--pair",choices=("pacific","atlantic"),default="pacific")
    parser.add_argument("--resummarize",action="store_true",help="Recompute statistics from existing task records")
    args=parser.parse_args()
    east=args.pair=="atlantic"
    directory=ROOT/"atlantic" if east else ROOT
    directory.mkdir(exist_ok=True,parents=True)
    path=directory/"missions.jsonl.gz"
    first=EAST_START if east else START
    seeds=range(first,first+len(YEARS)*26*PER_BLOCK)
    if not args.audit_only and not args.resummarize:
        with ProcessPoolExecutor(args.jobs) as pool,gzip.open(path,"wt",encoding="utf-8") as f:
            for rec in pool.map(mission,seeds,chunksize=8):
                f.write(json.dumps(rec,separators=(",",":"))+"\n")
    with gzip.open(path,"rt",encoding="utf-8") as f:
        records=list(map(json.loads,f))
    assert [r["seed"] for r in records]==list(seeds)
    if args.audit_only:
        for r in records:
            again=mission(r["seed"],expected=r)
            assert json.loads(json.dumps(again))==r
        # Independently re-select plans on a deterministic subset of each year's tasks.
        for r in records[::97]:
            assert json.loads(json.dumps(mission(r["seed"])))==r
    bits,ber,sources,quality=archive(east)
    stations=EAST if east else STATIONS
    matrix=np.concatenate([np.stack([bits[s,y] for s in stations]) for y in YEARS],axis=1)
    overlap=(matrix!=UNKNOWN).all(axis=0)
    result=dict(pair=args.pair,missions=len(seeds),cohorts=aggregate(records),ber_values=ber,
                sources=sources,coverage=quality,paired_valid_hours=int(overlap.sum()),
                paired_indicator_correlation=float(np.corrcoef(matrix[:,overlap])[0,1]))
    if east:
        result["training_sources"]={k:v for k,v in archive()[2].items() if any(str(y) in k for y in TRAIN)}
    dest=directory/"results.json"
    if args.audit_only:
        assert json.loads(dest.read_text(encoding="utf-8"))==json.loads(json.dumps(result))
    else:
        dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(len(seeds),"paired layouts,",len(seeds)*len(CASES)*len(ARMS),"policy executions verified")


if __name__=="__main__":
    main()
