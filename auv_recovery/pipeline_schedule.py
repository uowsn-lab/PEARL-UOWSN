"""Choose the order of existing optical grants within an active superframe."""
from .prepared_recovery import early_period
from .relay_prefix import frame_cost
from .shore_checkpoint import schedule, variate


def prepare(engine,forward=True,spread=1):
    """Retain physical slots, load, sleep masks and per-edge grants at spread=1.

    spread>1 is a separate retimed-wake experiment. It moves full five-slot
    rounds by multiples of 20s so every sender retains its original duty mask.
    No round may cross the next announcement or the failure.
    """
    g,net=engine.g,engine.net
    windows=schedule(g.ids,g.n,engine.s.since_checkpoint)
    for idx,(start,(rank,checkpoint)) in enumerate(windows):
        if rank is not None:
            net.announce(rank,g.ids[rank])
        if checkpoint:
            net.flush()
        stop=min(0,windows[idx+1][0] if idx+1<len(windows) else 0)
        used=set()
        attempted=[False,0]
        for slot in range(start,min(start+30,stop)):
            t=slot+20*(spread-1)*((slot-start)//5)
            if t>=stop:
                break
            order,samples=early_period(engine.seed,t//5)
            edge=t%5 if forward else order[t%5]
            sample=samples[t%5]
            if engine.s.outage and variate(engine.seed,t//10,1)<engine.s.outage:
                sample=-1
            engine.radio(t)
            if slot<start+5 and variate(engine.seed,start,2)<engine.s.load:
                if edge==4 and net.spent[3]+frame_cost(10)<=g.battery and engine.external[0]+1<=g.battery:
                    engine.normal+=10
                    net.spent[3]+=frame_cost(10)
                    engine.external[0]+=1
                    if hasattr(engine,"piggyback"):
                        engine.piggyback(t)
                continue
            if edge==4:
                engine.service(t,sample,checkpoint and not attempted[0],attempted)
            else:
                routine=checkpoint and edge not in used and (t//5+g.shifts[edge])%4!=0
                if routine:
                    used.add(edge)
                if engine.policy!="periodic" or checkpoint:
                    engine.relay_slot(t,edge,sample,routine)
    engine.rf=engine.down=None
