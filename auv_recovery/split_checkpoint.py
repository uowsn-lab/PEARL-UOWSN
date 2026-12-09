"""Join independent sensor checkpoints at shore after a paid mobile manifest delivery."""
from math import comb

from .rank_checkpoint import RankReplay, subset_bytes, subset_read
from .range_archive import compress,expand
from .relay_prefix import FRAME_HEADER, UNKNOWN, conjunction, frame_cost, verdict
from .shore_checkpoint import variate


def manifest_frames(ids,n):
    frames=[]
    start=0
    while start<len(ids):
        count=manifest_count(n,len(ids)-start)
        frames.append(bytes((start,))+subset_bytes(ids[start:start+count],n))
        start+=count
    return frames


def manifest_count(n,remaining):
    return max(i for i in range(1,remaining+1) if comb(n,i)<=1<<56)


def rank_frame(values,start,end):
    code=sum(v*3**j for j,v in enumerate(values[start:end]))
    width=((3**(end-start)-1).bit_length()+7)//8
    return bytes((128+start,end-start))+code.to_bytes(width,"little")


def read_ranks(frame):
    start,count=frame[0]-128,frame[1]
    code=int.from_bytes(frame[2:],"little")
    states=[]
    for _ in range(count):
        code,v=divmod(code,3)
        states.append(v)
    return start,states


def merge(states,start,items):
    for i,v in enumerate(items,start):
        if v!=UNKNOWN:
            assert states[i] in (v,UNKNOWN)
            states[i]=v


class SplitReplay(RankReplay):
    def __init__(self,g,inputs,seed,conditions,budget,visit=True):
        super().__init__(g,inputs,seed,conditions,budget,3,3)
        self.visit=visit
        k=len(g.ids)
        self.x={node:[UNKNOWN]*k for node in (1,2,3,4)}
        self.exposure={node:[0]*k for node in (1,2,3,4)}
        self.y_sent=[0]*(g.n//8)
        self.shore_y=[UNKNOWN]*g.n
        self.shore_x=[UNKNOWN]*k
        self.transit=None
        self.bytes_by_node=[0]*5
        # Reuse the timestamp+state slots already reserved at X and R. Y
        # stores X's two-bit vector, four-bit exposure and block watermarks.
        assert self.net.keep(3,(k+3)//4+(k+1)//2+len(self.y_sent))

    def rank_offer(self,node,cap,t,mobile=False):
        states=self.x[node]
        max_width=min(cap-FRAME_HEADER,(16 if mobile else 32)-FRAME_HEADER)-2
        if max_width<1:
            return None
        max_count=max(i for i in range(1,41) if 3**i<=256**max_width)
        best=None
        best_score=0
        for i in range(0,len(states),max_count):
            end=min(i+max_count,len(states))
            while end>i and states[end-1]==UNKNOWN:
                end-=1
            if end==i:
                continue
            gains=[(1 if mobile else (.32**c if c<3 and
                    (not c or node!=3 and t-self.last.get(node,-10**9)>=10) else 0))
                   /(1+j/6) for j,(v,c) in enumerate(zip(states[i:end],self.exposure[node][i:end]),i)
                   if v!=UNKNOWN]
            frame=rank_frame(states,i,end)
            score=sum(gains)/(8+len(frame))
            if score>best_score:
                best_score,best=score,(frame,score)
        return best

    def relay_slot(self,t,edge,sample,routine=False):
        g,net=self.g,self.net
        if edge==3 or (t//5+g.shifts[edge])%4==0:
            return
        node=4 if g.branch and edge==2 and (t//5)%2 else edge
        if net.spent[node]+frame_cost(10)>g.battery:
            return
        if edge==0:
            offer=self.choose(0,t,edge,routine)
            if offer is None:
                return
            i,size,frame=offer
        else:
            offer=self.rank_offer(node,g.capacities[edge],t)
            if offer is None:
                return
            frame=offer[0]
        dest=4 if node==1 and g.branch and (self.rev[1]%2) else (3 if node==4 else node+1)
        n=8+len(frame)
        if (max(net.stored[node],net.stored[dest])+n>net.config.storage or
                net.spent[node]+frame_cost(n)>g.battery or net.spent[dest]+1>g.battery or
                (t<0 and not self.pay(n,routine))):
            return
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        if t>=0:
            self.after+=n
        if edge==0:
            for j in range(i,i+size):
                self.attempts[0][j]=min(15,self.attempts[0][j]+1)
            if sample>=self.losses[n]:
                from .rank_checkpoint import read_wire
                start,ids=read_wire(frame,g.n,True)
                merge(self.x[1],start,[self.obs["X"][j] for j in ids])
        else:
            self.mark_rank(node,frame)
            if sample>=self.losses[n]:
                start,values=read_ranks(frame)
                merge(self.x[dest],start,values)
        self.last[node]=t
        self.rev[node]+=1

    def mark_rank(self,node,frame):
        first,states=read_ranks(frame)
        for i,v in enumerate(states,first):
            if v!=UNKNOWN:
                self.exposure[node][i]=min(15,self.exposure[node][i]+1)

    def y_offer(self,t):
        g=self.g
        hours=min(g.n,max(0,g.n+(t+30)//3600))
        best=None
        # Fully closed eight-hour groups can be merged across nearby blocks.
        for start in range(hours//8):
            if self.y_sent[start]:
                continue
            for power in range(6):
                end=start+(1<<power)
                if end*8>hours:
                    break
                mode,data=compress(tuple(self.obs["Y"][start*8:end*8]))
                frame=bytes((start,8*mode+power))+data
                if len(frame)+8>min(24,g.capacities[3]):
                    continue
                score=sum(not b for b in self.y_sent[start:end])/(8+len(frame))/(1+start*8/g.n)
                if best is None or score>best[1]:
                    best=frame,score
        return best

    def service(self,t,sample,routine,attempted):
        net,g=self.net,self.g
        if self.transit or net.spent[3]+frame_cost(10)>g.battery:
            return
        y=self.y_offer(t)
        x=self.rank_offer(3,g.capacities[3],t)
        if x and (not y or x[1]>y[1]):
            kind,frame="x",x[0]
        elif y:
            kind,frame="y",y[0]
        else:
            return
        n=8+len(frame)
        if (net.spent[3]+frame_cost(n)>g.battery or self.external[0]+1>g.battery
                or net.stored[3]+n>net.config.storage or not self.pay(n,routine)):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=frame_cost(n)
        self.external[0]+=1
        self.transit=kind,frame,routine
        if kind=="x":
            self.mark_rank(3,frame)
        else:
            for i in range(frame[0],frame[0]+(1<<(frame[1]%8))):
                self.y_sent[i]=1
        if routine:
            attempted[0]=True

    def radio(self,t):
        if self.transit:
            kind,frame,routine=self.transit
            self.transit=None
            n=8+len(frame)
            if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
                self.external[0]+=frame_cost(n)
                if kind=="x":
                    merge(self.shore_x,*read_ranks(frame))
                else:
                    merge(self.shore_y,*expand(frame))

    def sortie(self,start=0):
        g=self.g
        frames=manifest_frames(g.ids,g.n)
        self.after+=self.net.manifest
        time=start+g.bootstrap+g.abort_return[0]
        energy=g.bootstrap+g.abort_return[1]
        arrival=start+g.bootstrap+g.origin["X"][0]
        back,back_energy=g.recovery["X"]
        outbound=g.bootstrap+g.origin["X"][1]
        reserve=len(frames)+1
        last=min(g.deadline-back-2*reserve-2,arrival+g.energy4-outbound-back_energy-reserve-1)
        if self.visit and arrival<=last:
            received=None
            for t in range(start+g.bootstrap,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                elif t>=arrival:
                    offer=self.rank_offer(1,min(16,g.capacities[1]),t,True)
                    if not offer:
                        continue
                    frame=offer[0]
                    n=8+len(frame)
                    if self.net.spent[1]+frame_cost(n)>g.battery:
                        continue
                    self.net.spent[1]+=frame_cost(n)
                    self.after+=n
                    angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                    if angle<=25 and sample>=self.losses[n]:
                        received=frame
                        last=t
                        break
            if received:
                frames.append(received)
            time=last+1+back
            energy=outbound+last+1-arrival+back_energy
        ids={}
        for p in frames:
            n=8+len(p)
            assert n<=16
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(n)>g.battery:
                break
            time+=2
            energy+=1
            self.after+=2*n
            self.external[1]+=1+frame_cost(n)
            if p[0]>=128:
                merge(self.shore_x,*read_ranks(p))
            else:
                start_rank=p[0]
                count=manifest_count(g.n,len(g.ids)-start_rank)
                for i,j in enumerate(subset_read(p[1:],g.n,count),start_rank):
                    ids[i]=j
        states=[conjunction(x,self.shore_y[ids[i]] if i in ids else UNKNOWN) for i,x in enumerate(self.shore_x)]
        self.shore.states=states
        self.shore.result=verdict(states)
        return time+1,energy
