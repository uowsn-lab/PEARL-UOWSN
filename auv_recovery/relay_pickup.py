"""Use the existing X and relay optical heads as alternate pickups for X's evidence."""
from functools import lru_cache
from random import Random
from math import sqrt

from .anchor_checkpoint import joint_return,joint_read
from .cumulative_checkpoint import encode,decode
from .duty_checkpoint import DutyReplay
from .interactive_recovery import ATTENUATION,FRAME_HEADER,UP,head
from .online_contact import motion
from .optical import OpticalHead,unit
from .optical_network import LinkBudget
from .relay_prefix import UNKNOWN,conjunction,frame_cost,verdict
from .shore_checkpoint import variate


@lru_cache(8192)
def site_map(seed,branch):
    # Recreate the public physical layout only. Policy receives physical poses
    # and calibrated capacities; random future outcomes never enter planning.
    rng=Random(seed)
    n=rng.choice((64,128,256))
    k=rng.choice((4,8,16,24))
    rng.sample(range(n),k)
    w,h=rng.randint(5,13),rng.randint(4,12)
    caps=[rng.choice((12,16,24,40)) for _ in range(4)]
    backup=rng.choice((0,w))
    origin=OpticalHead((1,0,-3),(-1,0,0),(-1,0,0),25,25,.01)
    upload=head(backup,-1,UP,UP)
    Y=(0,h,-3)
    links=[(1,(w,0,-3),(w,h,-3),caps[1]),(2,(w,h,-3),Y,caps[2])]
    if branch:
        links.append((4,(w-.6,h-.4,-3),Y,caps[2]))
    sites=[]
    for node,src,dest,cap in links:
        axis=unit(tuple(b-a for a,b in zip(src,dest)))
        tx=OpticalHead(src,axis,axis,25,25,.01)
        receiver_axis=tuple(-v for v in axis)
        distance=sqrt(sum((b-a)**2 for a,b in zip(src,dest)))
        for fraction in (1/distance,.25,.5,.75,.9):
            off=distance*fraction
            if off<.99 or distance-off<.45:
                continue
            pos=tuple(a+off*v for a,v in zip(src,axis))
            rx=OpticalHead(pos,receiver_axis,receiver_axis,25,25,.01)
            link=LinkBudget(1,1e-7,cap*8,1,FRAME_HEADER)
            if link.byte_capacity(tx,rx,ATTENUATION,1)==cap:
                sites.append((node,rx,cap,motion(origin,rx),motion(rx,upload)))
    return tuple(sites)


class RelayPickup(DutyReplay):
    def __init__(self,g,inputs,seed,conditions,budget,discount=.70,prefer_pair=True):
        super().__init__(g,inputs,seed,conditions,budget,2.5,"negative")
        self.sites=site_map(seed,g.branch)
        assert self.sites[0][3:]==(g.origin["X"],g.recovery["X"])
        self.discount=discount
        self.prefer_pair=prefer_pair
        self.route_nodes=()

    def itinerary(self,start):
        g=self.g
        best_score=-1.
        best=[]
        for first in self.sites:
            for second in (None,*self.sites) if self.prefer_pair else (None,):
                if second and (first[0]==second[0] or 1 not in (first[0],second[0])):
                    continue
                visits=[first,second] if second else [first]
                t=start+g.bootstrap
                energy=g.bootstrap
                plan=[]
                for idx,site in enumerate(visits):
                    dur,cost=site[3] if idx==0 else motion(visits[idx-1][1],site[1])
                    t+=dur
                    arrival=t
                    energy+=cost
                    t+=(4-t)%5
                    plan.append([site,arrival,t])
                    energy+=t-arrival+1
                    t+=1
                rt,re=visits[-1][4]
                slack=min(g.deadline-t-rt-3,g.energy4-energy-re-1)
                if slack<0:
                    continue
                extra=min(12,slack//5)
                # Only whole additional rounds are inserted, preserving the
                # observed phase of the next public mobile grant.
                if second:
                    n1=(extra+1)//2
                    plan[0][2]+=5*n1
                    plan[1][1]+=5*n1
                    plan[1][2]+=5*extra
                else:
                    plan[0][2]+=extra*5
                miss=1.
                for site,arrival,last in plan:
                    count=1+(last-(arrival+(4-arrival)%5))//5
                    prior=1. if site[0]==1 else self.discount*(.75 if g.branch else 1.)
                    miss*=1-prior*(1-.42**count)
                score=1-miss-.0001*(t+rt)
                if score>best_score:
                    best_score,best=score,plan
        return best

    def sortie(self,start=0):
        g=self.g
        mask=[int(j in self.announced) for j in self.hours[0]]
        indices=[i for i,b in enumerate(mask) if b]
        assert len(indices)==len(g.ids)
        self.after+=self.net.manifest
        plan=self.itinerary(start)
        self.route_nodes=tuple(site[0] for site,_,_ in plan)
        raw=[UNKNOWN]*len(mask)
        t=start+g.bootstrap
        energy=g.bootstrap
        intended_back=g.abort_return
        for idx,(site,arrival,last) in enumerate(plan):
            node,rx,capacity,origin,back=site
            travel=origin if idx==0 else motion(plan[idx-1][0][1],rx)
            energy+=travel[1]
            exposures={}
            for tick in range(t,last+1):
                if self.calendar[tick]!=4:
                    # Nodes continue their locally authorized work during travel.
                    self.relay_slot(tick,self.calendar[tick],self.noise[tick] if not (
                        self.s.outage and variate(self.seed,tick//10,1)<self.s.outage) else -1)
                    continue
                if tick<arrival:
                    continue
                vals=self.local(1,0) if node==1 else self.states[node][:len(mask)]
                best=None
                score=0
                for begin in (0,16):
                    for end in range(begin+1,len(vals)+1):
                        vs=tuple(vals[begin:end])
                        if vs[-1]==UNKNOWN:
                            continue
                        p=encode(self.max_slots,begin,vs)
                        if 8+len(p)>capacity:
                            continue
                        merit=sum((1+(v==1))/(1+j/24)/(1+exposures.get(j,0)) for j,v in
                                  enumerate(vs,begin) if v!=UNKNOWN)
                        if merit>score:
                            best,score=p,merit
                if best is None:
                    continue
                size=8+len(best)
                if self.net.spent[node]+frame_cost(size)>g.battery:
                    continue
                self.net.spent[node]+=frame_cost(size)
                self.after+=size
                begin,vs=decode(self.max_slots,best)
                for j,v in enumerate(vs,begin):
                    if v!=UNKNOWN:
                        exposures[j]=1+exposures.get(j,0)
                angle=self.s.angular_span*abs(2*variate(self.seed,tick//5,3)-1)
                if (angle<=25 and self.noise[tick]>=self.losses[size] and
                        not (self.s.outage and variate(self.seed,tick//10,1)<self.s.outage)):
                    for j,v in enumerate(vs,begin):
                        if v!=UNKNOWN:
                            raw[j]=v
                if all(raw[j]!=UNKNOWN for j in indices):
                    # A pair might have a more expensive direct return from
                    # the first pose. Stop only if that return is feasible.
                    used=energy+tick-arrival+1
                    if tick+1+back[0]+3<=g.deadline and used+back[1]+1<=g.energy4:
                        last=tick
                        break
            energy+=last-arrival+1
            t=last+1
            intended_back=back
            if all(raw[j]!=UNKNOWN for j in indices) and t+back[0]+3<=g.deadline and energy+back[1]+1<=g.energy4:
                break
        t+=intended_back[0]
        energy+=intended_back[1]
        p=joint_return(indices,self.max_slots,[raw[i] for i in indices])
        n=len(p)+8
        if t+3<=g.deadline and energy+1<=g.energy4 and self.external[1]+1+frame_cost(n)<=g.battery:
            t+=2
            energy+=1
            self.external[1]+=1+frame_cost(n)
            self.after+=2*n
            ids,vs=joint_read(p,self.max_slots,len(g.ids))
            self.shore.states=[self.durable[i] if self.durable[i]<2 else conjunction(x,1 if
                               self.durable[i]==2 else UNKNOWN) for i,x in zip(ids,vs)]
            self.shore.result=verdict(self.shore.states)
        return t+1,energy
