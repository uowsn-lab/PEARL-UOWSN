"""Online optical service benchmark. Run: python -m auv_recovery.online_contact"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from random import Random
from statistics import mean
from itertools import product
import argparse
import json

from .interactive_recovery import ATTENUATION, DOWN, FRAME_HEADER, LEFT, MOTION, RIGHT, UP, bits_for, head
from .optical_network import LinkBudget


@dataclass(frozen=True)
class Service:
    epoch: int
    offset: int
    n: int
    j: int
    cap: int
    reposition: int
    propulsion4: int
    down: bool
    raw_loss: float
    query_loss: float


@dataclass(frozen=True)
class Attempt:
    mode: str
    end: int
    energy4: int
    slot: int
    request: int = -1


def motion(a, b):
    travel, energy = MOTION.travel(a.position, b.position)
    align = MOTION.align(a, b) if a != b else 0
    return travel + align, round(4*energy) + align


def next_phase(t, epoch, phase):
    return t + (phase - (t-epoch)) % 3


def attempts(s, clock):
    # Every service period has a query slot, a scheduled reply slot, then
    # a passive carousel slot. Both services have the same public calendar.
    per_frame = 4*(s.cap-FRAME_HEADER)  # 2 bits/window: false, true, missing
    frames = ceil(s.n/per_frame)
    first = next_phase(clock, s.epoch, 2)
    current = (s.offset+(first-s.epoch)//3) % frames
    raw_slot = first + 3*((s.j//per_frame-current) % frames)
    yield Attempt("raw", raw_slot+1, raw_slot+1-clock, raw_slot)
    if s.down:
        request = next_phase(clock+s.reposition, s.epoch, 0)
        reply = next_phase(request+1+s.reposition, s.epoch, 1)
        # propulsion4 includes alignment hover; subtract movement duration
        # already counted by the elapsed-time term and replace with move cost.
        energy4 = reply+1-clock + 2*(s.propulsion4-s.reposition)
        yield Attempt("query", reply+1, energy4, reply, request)


def choose(s, clock, end, energy4, policy):
    @lru_cache(None)
    def plan(t, e):
        available = [a for a in attempts(s, t) if a.end <= end and a.energy4 <= e]
        if policy in ("raw", "query"):
            available = [a for a in available if a.mode == policy]
        if not available:
            return 0., float(end), None
        if policy != "online":
            best = min(available, key=lambda a: (a.end, a.energy4))
            return 0., float(best.end), best
        best_key, result = None, None
        for a in available:
            loss = s.raw_loss if a.mode == "raw" else s.query_loss
            rest_p, rest_t, _ = plan(a.end, e-a.energy4) if loss else (0., float(end), None)
            prob = (1-loss) + loss*rest_p
            time = (1-loss)*a.end + loss*rest_t
            key = (round(prob,12), -round(time,12), -a.energy4)
            if best_key is None or key > best_key:
                best_key, result = key, (prob, time, a)
        return result
    return plan(clock, energy4)[2]


@dataclass(frozen=True)
class Environment:
    x: int
    split: bool
    cap: int
    offset: int
    down: bool
    missing: bool
    truth: int
    history: bytes
    request_noise: tuple
    reply_noise: tuple


@lru_cache(1024)
def environment(seed, profile, prior):
    # Fixed independent streams. Changing stress factors preserves random draws.
    rng = Random(seed)
    n = rng.choice((128, 512, 2048))
    j = rng.randrange(n)
    deadline = rng.choice((42, 55, 72, 90))
    energy = rng.choice((38, 50, 70))
    envs = {}
    for i, name in enumerate("BC"):
        x = (-1 if i==0 else 1)*rng.randint(4,10)
        cap = rng.choice((16,32,128))
        split = rng.random() < .5
        link_ok = rng.random() >= .12
        phase = rng.randrange(4096)
        missing_draw, truth_draw = rng.random(), rng.random()
        rate = (.25 if j%2==i else .75)
        rate = {"matched":rate, "uniform":.5, "reversed":1-rate}[prior]
        missing = missing_draw < (.12 if profile=="missing" else 0)
        truth = int(truth_draw < rate)
        aux = Random(seed*3+i)
        history = bytearray(aux.randbytes(n//4))
        # Unused entries are valid independent binary observations in 2-bit fields.
        for off in range(len(history)):
            history[off] &= 0x55
        shift = 2*(j%4)
        history[j//4] = (history[j//4] & ~(3 << shift)) | ((2 if missing else truth) << shift)
        envs[name] = Environment(x, split, cap, phase, link_ok, missing, truth, bytes(history),
                                 tuple(rng.random() for _ in range(100)),
                                 tuple(rng.random() for _ in range(100)))
    return n,j,deadline,energy,envs


def losses(profile, cap):
    if profile=="clean":
        return 0., 0., 0.
    # Effective per-attempt loss for an entire frame, synthetic.
    return .08, (.36 if cap==16 else .20), .12


def receive(service, action, history):
    if action.mode == "raw":
        width = service.cap-FRAME_HEADER
        count = ceil(len(history)/width)
        page = (service.offset+(action.slot-service.epoch)//3) % count
        data = history[page*width:(page+1)*width]
        offset = service.j//4-page*width
        assert 0 <= offset < len(data)
        code = (data[offset] >> (2*(service.j%4))) & 3
    else:
        request = service.j.to_bytes((bits_for(service.n)+7)//8, "big")
        index = int.from_bytes(request, "big")
        reply = bytes([(history[index//4] >> (2*(index%4))) & 3])
        assert max(len(request),len(reply))+FRAME_HEADER <= service.cap
        code = reply[0]
    assert code != 3
    return None if code == 2 else code


def observed_service(site, read, clock, n, j, profile, belief):
    tx = head(site.x,-3,UP,RIGHT if site.split else UP)
    qpose = head(site.x+1,-3,LEFT,LEFT) if site.split else read
    budget = LinkBudget(1,1e-6,8*site.cap,1,FRAME_HEADER)
    assert budget.byte_capacity(tx,read,ATTENUATION,1)==site.cap
    reverse = site.down and budget.byte_capacity(qpose,tx,ATTENUATION,1)>FRAME_HEADER
    switch, cost = motion(read,qpose)
    req_loss, raw_loss, answer_loss = losses(profile,site.cap)
    est = (0.,0.) if belief=="optimistic" else (raw_loss,1-(1-req_loss)*(1-answer_loss))
    return Service(clock,site.offset,n,j,site.cap,switch,cost,reverse,*est)


def simulate(seed, profile, prior, policy, ordering="informed", belief="matched",
             *, calibration_probe=False, first_controller=None, reserve_slots=4,
             service_log=None):
    n,j,D,E,world = environment(seed,profile,prior)
    dock = head(0,0,DOWN,DOWN)
    a_pose = head(0,-2,DOWN,DOWN)
    upload = head(0,-1,UP,UP)
    poses = {k:head(v.x,-2,DOWN,DOWN) for k,v in world.items()}
    def back(pose):
        t,e = motion(pose,upload)
        return t+3, e+1  # one reliable upload slot, one RF and one commit
    clock, spent = motion(dock,a_pose)
    clock += 1
    spent += 1  # reliable trigger frame, same for all arms
    wire = FRAME_HEADER + (bits_for(n)+7)//8
    pos = a_pose
    values = {}
    trace, failures, probes = [], 0, 0
    left = list("CB" if ordering == "C-first" else "BC")
    # In offline calibration only, continue after a negative receipt to measure
    # joint receipt availability under the same navigation and service budget.
    while left and (calibration_probe or 0 not in values.values()):
        if ordering in ("fixed", "B-first", "C-first"):
            node = left[0]
        else:
            def priority(name):
                p0 = .5 if ordering=="neutral" else (.75 if "BC".index(name)==j%2 else .25)
                return p0/(1+motion(pos,poses[name])[0])
            node = max(left,key=priority)
        left.remove(node)
        read = poses[node]
        travel, effort = motion(pos,read)
        rt,re = back(read)
        if clock+travel+1+rt>D or spent+effort+1+re>4*E:
            continue
        clock += travel+1
        spent += effort+1
        probes += 1
        wire += FRAME_HEADER  # beacon information is carried in the common control header
        pos = read
        site = world[node]  # beacon reveals only current rate, phase and query availability
        req_loss, raw_loss, answer_loss = losses(profile,site.cap)
        service = observed_service(site,read,clock,n,j,profile,belief)
        visit_start = clock
        # Reserve the second verifier's travel + beacon + one service opportunity
        # when it fits. This public heuristic uses no future beacon or payload.
        tail_t,tail_e = rt,re
        controller = None
        if left:
            nxt = poses[left[0]]
            move_t,move_e = motion(read,nxt)
            nt,ne = back(nxt)
            if first_controller is not None:
                controller = first_controller(service, D-rt, move_t+1+nt, move_e+1+ne,
                                              D, re)
            if clock+move_t+nt+reserve_slots < D and spent+move_e+ne+reserve_slots < 4*E:
                tail_t,tail_e = move_t+nt+reserve_slots,move_e+ne+reserve_slots
        active_policy = "online" if policy=="freeze" else policy
        while True:
            if controller is None:
                action = choose(service,clock,D-tail_t,4*E-spent-tail_e,active_policy)
            else:
                action = controller(clock,4*E-spent)
            if service_log is not None:
                service_log.append((node,clock,4*E-spent,action.mode if action else "leave"))
            if action is None:
                break
            if policy=="freeze":
                active_policy = action.mode
            clock, spent = action.end, spent+action.energy4
            trace.append((node,action.mode))
            erased = (site.reply_noise[action.slot] < (raw_loss if action.mode=="raw" else answer_loss)
                      or (action.mode=="query" and site.request_noise[action.request]<req_loss))
            if action.mode=="query":
                wire += FRAME_HEADER+(bits_for(n)+7)//8
                if site.request_noise[action.request]>=req_loss:
                    wire += FRAME_HEADER+1
            if erased:
                failures += 1
                continue
            values[node] = receive(service, action, site.history)
            break
        # All passive pages broadcast during this visit, including those ignored
        # during repositioning or a query. Outside-visit background is excluded.
        chunk = site.cap-FRAME_HEADER
        pages = ceil(len(site.history)/chunk)
        for slot in range(visit_start+2, clock, 3):
            page = (site.offset+(slot-visit_start)//3) % pages
            wire += FRAME_HEADER+min(chunk,len(site.history)-page*chunk)
    rt,re = back(pos)
    clock += rt
    spent += re
    wire += FRAME_HEADER+(bits_for(n)+2+7)//8
    assert clock<=D and spent<=4*E
    if 0 in values.values():
        output = -1
    elif all(values.get(k)==1 for k in "BC"):
        output = j
    else:
        output = None
    truth = j if all(v.truth==1 for v in world.values()) else -1
    assert output is None or output==truth
    def receipt(node):
        if node not in values:
            return "unseen"
        return "missing" if values[node] is None else str(values[node])
    return dict(success=int(output is not None),positive=int(truth!=-1),
                time=clock if output is not None else D,energy=spent/4,
                raw=sum(mode=="raw" for _,mode in trace),query=sum(mode=="query" for _,mode in trace),
                switches=int(any(a[0]==b[0] and a[1]!=b[1] for a,b in zip(trace,trace[1:]))),
                failures=failures, probes=probes, missing=int(None in values.values()),wire=wire,
                b_receipt=receipt("B"),c_receipt=receipt("C"),output=output,
                actual_end=clock,deadline=D,budget=E,trigger=j,windows=n)


def summarize(rows):
    successes = sum(r["success"] for r in rows)
    positives = sum(r["positive"] for r in rows)
    return dict(count=len(rows),success=successes/len(rows),
                positive_success=sum(r["success"]*r["positive"] for r in rows)/positives if positives else None,
                negative_success=sum(r["success"]*(1-r["positive"]) for r in rows)/(len(rows)-positives)
                if positives<len(rows) else None,
                **{key:mean(r[key] for r in rows) for key in
                   ("time","energy","raw","query","switches","failures","probes","missing","wire")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=2026111501)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    rows, summary = [], []
    for profile, prior in product(("clean","loss","missing"),("matched","uniform","reversed")):
        for policy, ordering, belief in (
                ("raw","informed","matched"),("query","informed","matched"),
                ("fastest","informed","matched"),("freeze","informed","matched"),("online","informed","matched"),
                ("online","neutral","matched"),("online","fixed","matched"),
                ("online","informed","optimistic")):
            group = []
            for seed in range(args.first_seed,args.first_seed+args.count):
                r = simulate(seed,profile,prior,policy,ordering,belief)
                group.append(r)
                rows.append([seed,profile,prior,policy,ordering,belief,*r.values()])
            summary.append(dict(profile=profile,prior=prior,policy=policy,order=ordering,
                                belief=belief,**summarize(group)))
    print(json.dumps(dict(fields=["seed","profile","prior","policy","order","belief",*r.keys()],
                          summary=summary,rows=rows),separators=(",",":")))


if __name__=="__main__":
    main()
