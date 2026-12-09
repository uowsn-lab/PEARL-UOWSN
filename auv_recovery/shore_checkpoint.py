"""Causal primary-floating-node checkpoint, paid return acknowledgments and AUV replay."""
from dataclasses import dataclass
from functools import lru_cache

from .prepared_recovery import Config, Prepared, early_period, geometry
from .relay_prefix import FRAME_HEADER, UNKNOWN, frame_cost, pack, unpack, verdict

POLICIES=("periodic","priority","backup","prepared","frontier")


@dataclass(frozen=True)
class Conditions:
    since_checkpoint: int = 12   # hours since the last ordinary station wake
    load: float = .10
    outage: float = 0.
    angular_span: float = 0.    # yaw/elevation represented by net PD pointing error


SCENARIOS=dict(nominal=Conditions(),early_fault=Conditions(1),late_fault=Conditions(23),
               heavy_load=Conditions(load=.60),burst=Conditions(outage=.25),
               pointing=Conditions(angular_span=40),combined=Conditions(23,.60,.25,40))


def variate(seed,index,salt):
    """Counter-based, policy-independent environment sample, including negative times."""
    mask=(1<<64)-1
    v=(seed+0x9E3779B97F4A7C15*(index+salt*123457))&mask
    v=((v^(v>>30))*0xBF58476D1CE4E5B9)&mask
    v=((v^(v>>27))*0x94D049BB133111EB)&mask
    return (v^(v>>31))/2**64


class Record:
    def __init__(self,k):
        self.states=[UNKNOWN]*k
        self.result=None

    def apply(self,packet):
        kind,b=packet
        if kind=="terminal":
            scope,rank=b
            assert scope==len(self.states) and (rank==255 or rank<scope)
            certified=-1 if rank==255 else rank
            assert self.result is None or self.result==certified
            self.result=certified
        else:
            front,start,n=b[:3]
            assert front<=len(self.states) and start+n<=len(self.states)
            for i,v in list(enumerate([0]*front))+list(enumerate(unpack(b[3:],n,2),start)):
                if v!=UNKNOWN:
                    assert self.states[i] in (UNKNOWN,v)
                    self.states[i]=v
            if self.result is None:
                self.result=verdict(self.states)

    def ack(self):
        return 255 if self.result is not None else self.states.index(UNKNOWN)


class Relay(Prepared):
    def __init__(self,g,obs,policy):
        super().__init__(g,obs,Config(24,2,use_origin=True,batch=8))
        self.policy=policy
        self.released=0
        self.seen_ack=None
        self.last_repair=None

    def announce(self,rank,window):
        self.released=max(self.released,rank+1)
        super().announce(rank,window)

    def accept(self,node,payload):
        if node==0 and len(payload)==3:
            _,rank,_=payload
            if rank<self.released and node not in self.ready:
                # Separate transaction identity for the one authorized repair.
                self.enqueue(0,1,bytes((rank+32,self.g.ids[rank])))
            return
        if node==3 and payload[0]>=32:
            payload=bytes((payload[0]-32,))+payload[1:]
        super().accept(node,payload)

    def acknowledgment(self,r):
        self.seen_ack=r
        if (r!=255 and self.g.return_edge and self.front<=r and r not in self.prefix
                and r!=self.last_repair and 3 not in self.ready):
            self.enqueue(3,0,bytes((0,r,0)))
            self.last_repair=r

    def packet(self,cursor=0):
        if 3 in self.ready:
            return "terminal",bytes((len(self.g.ids),self.ready[3]%256))
        k=len(self.g.ids)
        if not self.front and not self.prefix:
            return None
        start=min(k-1,max(self.front,min(cursor,k-1)))
        width=min(16,self.g.capacities[3])-FRAME_HEADER
        n=min(k-start,4*(width-3))
        states=[self.prefix.get(i,UNKNOWN) for i in range(start,start+n)]
        if not self.front and all(v==UNKNOWN for v in states):
            return None
        return "page",bytes((self.front,start,n))+pack(states,2)


@lru_cache(4096)
def schedule(ids,n,phase):
    # A candidate's latest possible hourly record closed 30 seconds before failure.
    # Slots within maintenance bursts are exclusive; idle gaps expend no radio energy.
    starts={ (j-n+1)*3600-30:(i,False) for i,j in enumerate(ids) }
    for t in range(-phase*3600,-n*3600,-24*3600):
        starts[t]=(None,True)
    return sorted(starts.items())


class Replay:
    def __init__(self,g,inputs,seed,conditions,budget,policy,trace=False):
        self.g=g
        self.obs,self.noise,self.losses,self.calendar=inputs
        self.seed,self.s,self.limit,self.policy=seed,conditions,budget,policy
        self.net=Relay(g,self.obs,policy)
        self.shore=Record(len(g.ids))
        self.backup=Record(len(g.ids))
        self.extra=self.normal=self.after=0
        self.external=[0,0]  # primary and backup use independent, equal node budgets
        self.rf=None
        self.down=None
        self.last_packet=None
        self.tries=0
        self.trace=[] if trace else None

    def log(self,t,event,**values):
        if self.trace is not None:
            self.trace.append(dict(t=t,event=event,**values))

    def pay(self,n,routine):
        if not routine and self.extra+n>self.limit:
            return False
        if routine:
            self.normal+=n
        else:
            self.extra+=n
        return True

    def relay_slot(self,t,edge,sample,routine=False):
        net,g=self.net,self.g
        node=4 if edge==2 and g.branch and (t//5)%2 else edge
        if not net.queues[node] or (t//5+g.shifts[edge])%4==0:
            return
        n=FRAME_HEADER+len(net.queues[node][0][1])
        if t<0 and not routine and self.extra+n>self.limit:
            return
        before=sum(net.wire)
        peer=net.queues[node][0][0]
        net.grant(t,edge,sample,self.losses)
        if sum(net.wire)>before:
            if t<0:
                assert self.pay(n,routine)
            else:
                self.after+=n
            self.log(t,"relay",sender=node,receiver=peer,size=n,received=sample>=self.losses[n])

    def radio(self,t):
        if self.rf is None:
            return
        sender,dest,packet,routine=self.rf
        size=FRAME_HEADER+len(packet[1])
        cost=[0,0]
        if sender in ("P","B"):
            cost[int(sender=="B")]+=frame_cost(size)
        if dest in ("P","B"):
            cost[int(dest=="B")]+=1
        # Reliable RF core, one serialized hop per second. Shore ACK generation
        # is a distinct downlink hop and cannot shortcut the optical last hop.
        if any(a+b>self.g.battery for a,b in zip(self.external,cost)) or not self.pay(size,routine):
            self.rf=None
            return
        for i,v in enumerate(cost):
            self.external[i]+=v
        self.log(t,"RF",sender=sender,dest=dest,size=size,routine=routine)
        self.rf=None
        if dest=="B":
            self.backup.apply(packet)
            self.rf=("B","S",packet,routine)
            self.log(t,"backup_store",result=self.backup.result)
        elif dest=="P":
            self.down=packet
        else:
            old=self.shore.result
            self.shore.apply(packet)
            self.log(t,"shore_commit",result=self.shore.result,front=self.shore.ack())
            if self.policy=="frontier" and (self.shore.result is None or old is None):
                self.rf=("S","P",("ack",bytes((self.shore.ack(),))),False)

    def service(self,t,sample,routine,attempted):
        net,g=self.net,self.g
        if self.down is not None:
            size=9
            if (net.spent[3]+1<=g.battery-frame_cost(10) and
                    self.external[0]+frame_cost(size)<=g.battery and self.pay(size,False)):
                net.spent[3]+=1
                self.external[0]+=frame_cost(size)
                net.acknowledgment(self.down[1][0])
                self.log(t,"ack_at_Y",rank=net.seen_ack)
            self.down=None
            return
        if self.rf is not None:
            return
        cursor=net.seen_ack if self.policy=="frontier" and net.seen_ack is not None else 0
        packet=net.packet(cursor)
        if packet is None:
            return
        terminal=packet[0]=="terminal"
        opportunistic=(self.policy=="priority" and terminal or self.policy=="backup" or
                       self.policy=="frontier" and net.seen_ack!=255)
        if not routine and (not opportunistic or packet==self.last_packet and self.tries>=2):
            return
        if (not routine and self.policy=="frontier" and not terminal and net.seen_ack is not None
                and net.front<=cursor and net.prefix.get(cursor,UNKNOWN)==UNKNOWN):
            return
        if routine and attempted[0]:
            return
        size=FRAME_HEADER+len(packet[1])
        if (net.spent[3]+frame_cost(size)>g.battery-frame_cost(10) or
                self.external[0]+1>g.battery or not self.pay(size,routine)):
            return
        if routine:
            attempted[0]=True
        else:
            if self.last_packet!=packet:
                self.tries=0
            self.tries+=1
        self.last_packet=packet
        net.spent[3]+=frame_cost(size)
        self.external[0]+=1
        # Y's normal primary access is an explicitly modeled reliable cable.
        # Its serialized service shares the reserved gateway slot. It dies at t=0.
        self.rf=("P","B" if self.policy=="backup" and not routine else "S",packet,routine)
        self.log(t,"Y_to_primary",routine=routine,received=True)

    def before_failure(self):
        g,net=self.g,self.net
        windows=schedule(g.ids,g.n,self.s.since_checkpoint)
        for idx,(start,(rank,checkpoint)) in enumerate(windows):
            if rank is not None:
                net.announce(rank,g.ids[rank])
                self.log(start,"candidate",rank=rank)
            if checkpoint:
                net.flush()
            end=min(0,start+30,windows[idx+1][0] if idx+1<len(windows) else 0)
            routine_slots=set()
            attempted=[False,0]
            for t in range(start,end):
                self.radio(t)
                period=t//5
                order,samples=early_period(self.seed,period)
                edge,sample=order[t%5],samples[t%5]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                # One contiguous ordinary traffic opportunity per wake may occupy
                # the medium. A real short Y telemetry frame spends node energy.
                if t<start+5 and variate(self.seed,start,2)<self.s.load:
                    if edge==4 and net.spent[3]+frame_cost(10)<=g.battery and self.external[0]+1<=g.battery:
                        self.normal+=10
                        net.spent[3]+=frame_cost(10)
                        self.external[0]+=1
                    continue
                if edge==4:
                    self.service(t,sample,checkpoint and not attempted[0],attempted)
                else:
                    routine=checkpoint and edge not in routine_slots and (t//5+g.shifts[edge])%4!=0
                    if routine:
                        routine_slots.add(edge)
                    # Periodic baseline can spend extra bytes to complete/retry
                    # a checkpoint. Other arms also have the identical routine grant.
                    if self.policy!="periodic" or checkpoint:
                        self.relay_slot(t,edge,sample,routine)
        self.log(0,"primary_failed",shore=self.shore.result,backup=self.backup.result)
        self.rf=self.down=None

    def finish(self):
        g,net=self.g,self.net
        initial=self.shore.result
        shore_front=self.shore.ack()
        known=sum(v!=UNKNOWN for v in self.shore.states)
        origin_at_fault=self.net.ready.get(0)
        y_at_fault=self.net.ready.get(3)
        b_at_fault=self.backup.result
        time=energy=0
        if initial is None:
            # A live backup can replay its durable prefix through its RF service.
            b=self.backup
            if b.result is not None or any(v!=UNKNOWN for v in b.states):
                cert=("terminal",bytes((len(g.ids),b.result%256))) if b.result is not None else None
                packets=[cert] if cert else [
                    ("page",bytes((0,i,len(b.states[i:i+16])))+pack(b.states[i:i+16],2))
                    for i in range(0,len(b.states),16) if any(v!=UNKNOWN for v in b.states[i:i+16])]
                for p in packets:
                    n=8+len(p[1])
                    if self.external[1]+frame_cost(n)<=g.battery:
                        self.external[1]+=frame_cost(n)
                        self.after+=n
                        self.shore.apply(p)
                        time+=1
            if self.shore.result is None:
                time,energy=self.sortie(start=time)
        if energy==0:
            # Prepared reserves reliable bootstrap energy in advance. Release the
            # reservation for an AUV mission that the shore never had to launch.
            width=g.capacities[0]-FRAME_HEADER
            net.spent[0]-=sum(frame_cost(FRAME_HEADER+min(width,len(g.ids)+1-i))
                              for i in range(0,len(g.ids)+1,width))
        assert self.extra<=self.limit and max(*net.spent,*self.external)<=g.battery
        assert time<=g.deadline and energy<=g.energy4 and max(net.peak)<=net.config.storage
        return dict(shore=initial,final=self.shore.result,pre_bytes=self.extra,normal_bytes=self.normal,
                    post_bytes=self.after,energy=max(*net.spent,*self.external),auv_energy4=energy,
                    time=time,storage=max(net.peak),ack_at_y=net.seen_ack,prepared=net.ready.get(3),
                    shore_front=shore_front,known_at_shore=known,origin_at_fault=origin_at_fault,
                    y_at_fault=y_at_fault,backup_at_fault=b_at_fault)

    def sortie(self,start=0):
        g,net=self.g,self.net
        net.flush()
        self.after+=net.manifest
        arrival,last=geometry(g,"Y")
        arrival+=start
        last=min(last+start,g.deadline-g.recovery["Y"][0]-4)
        packet=None
        if (0 in net.ready and len(g.ids)+3<=g.bootstrap*(g.capacities[0]-FRAME_HEADER)):
            width=g.capacities[0]-FRAME_HEADER
            size=FRAME_HEADER+(len(g.ids)%width)+1
            delta=frame_cost(size+2)-frame_cost(size)
            if net.spent[0]+delta<=g.battery:
                net.spent[0]+=delta
                packet=("terminal",bytes((len(g.ids),net.ready[0]%256)))
                self.after+=2
        if packet is not None or arrival>last:
            time=start+g.bootstrap+g.abort_return[0]+3
            energy=g.bootstrap+g.abort_return[1]+1
        else:
            leave=last
            for t in range(start+g.bootstrap,last+1):
                edge=self.calendar[t]
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if edge!=4:
                    self.relay_slot(t,edge,sample)
                elif t>=arrival:
                    candidate=net.packet(net.seen_ack if net.seen_ack not in (None,255) else 0)
                    if candidate is None or candidate==packet:
                        continue
                    n=8+len(candidate[1])
                    if net.spent[3]+frame_cost(n)>g.battery:
                        continue
                    net.spent[3]+=frame_cost(n)
                    self.after+=n
                    angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                    if angle<=25 and sample>=self.losses[n]:
                        packet=candidate
                        if packet[0]=="terminal":
                            leave=t
                            break
            time=leave+1+g.recovery["Y"][0]+3
            energy=g.bootstrap+g.origin["Y"][1]+leave+1-arrival+g.recovery["Y"][1]+1
        if packet is not None:
            # One frame at the backup upload pose, followed by reliable RF + commit.
            n=FRAME_HEADER+len(packet[1])
            assert n<=16
            self.after+=n
            if self.external[1]+1+frame_cost(n)<=g.battery:
                self.external[1]+=1+frame_cost(n)
                self.after+=n
                self.shore.apply(packet)
                self.log(time,"recovery_commit",result=self.shore.result)
        return time,energy


def run(g,inputs,seed,scenario,budget,policy,trace=False):
    engine=Replay(g,inputs,seed,SCENARIOS[scenario],budget,policy,trace)
    engine.before_failure()
    result=engine.finish()
    if trace:
        result["events"]=engine.trace
    return result
