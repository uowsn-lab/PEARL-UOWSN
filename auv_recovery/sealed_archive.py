"""Forward sealed time intervals and collect unexported checkpoints at Y."""
from .prepared_recovery import geometry
from .range_archive import RangeReplay,compress,expand
from .relay_prefix import UNKNOWN,conjunction,frame_cost,verdict
from .shore_checkpoint import variate
from .split_checkpoint import manifest_count,manifest_frames,rank_frame,read_ranks,merge
from .rank_checkpoint import subset_read


class SealedReplay(RangeReplay):
    def __init__(self,g,inputs,seed,conditions,budget,copies=3,visit=True):
        super().__init__(g,inputs,seed,conditions,budget)
        self.copies=copies
        self.visit=visit
        self.cover={n:set() for n in (2,3,4)}
        self.pending_source=None
        for n in (2,3,4) if g.branch else (2,3):
            assert self.net.keep(n,(g.n+63)//64)

    def select(self,node,t,capacity):
        g=self.g
        hours=min(g.n,max(0,g.n+(t+30)//3600))
        groups=g.n//8
        total=hours//8
        fresh=t-self.last.get(node,-10**9)>=10
        width=min(capacity,24,self.net.config.storage-self.net.stored[node])-8
        key=(total,self.version[node],width,fresh)
        if self.cache.get(node,(None,))[0]==key:
            return self.cache[node][1]
        data=self.local(node,hours)
        allowed=set(range(total)) if node==1 else self.cover[node]
        ceiling=1 if node==3 else self.copies
        best=None
        best_score=0.
        for i in sorted(allowed):
            if self.sent[node][i][1]>=ceiling:
                continue
            end=i
            gain=0
            for power in range(6):
                next_end=i+(1<<power)
                if next_end>groups or any(j not in allowed for j in range(end,next_end)):
                    break
                for j in range(end,next_end):
                    rep=self.sent[node][j][1]
                    if rep<ceiling and (not rep or fresh):
                        gain+=.33**rep/(1+4*j/groups)
                end=next_end
                mode,payload=compress(tuple(data[i*8:end*8]))
                if len(payload)+2<=width:
                    score=gain/(10+len(payload))
                    if score>best_score:
                        best_score=score
                        best=(bytes((i,mode*8+power))+payload,[8]*(end-i))
        self.cache[node]=(key,best)
        return best

    def merge(self,target,frame):
        changed=RangeReplay.merge(target,frame)
        for node,history in self.history.items():
            if target is history:
                first=frame[0]
                part=set(range(first,first+(1<<(frame[1]%8))))
                changed|=bool(part-self.cover[node])
                self.cover[node].update(part)
                break
        return changed

    def relay_slot(self,t,edge,sample,routine=False):
        if t<0:
            return super().relay_slot(t,edge,sample,routine)
        # A relay continues its local queue on existing grants. Only the
        # primary port changes availability. Account separately after failure.
        g,net=self.g,self.net
        if edge not in (1,2) or (t//5+g.shifts[edge])%4==0:
            return
        node=4 if g.branch and edge==2 and (t//5)%2 else edge
        offer=self.select(node,t,g.capacities[edge])
        if not offer:
            return
        frame,counts=offer
        dest=(4 if g.branch and frame[0]%2 else 2) if node==1 else 3
        size=8+len(frame)
        if (net.spent[node]+frame_cost(size)>g.battery or
                net.spent[dest]+1+(frame_cost(10) if dest==3 else 0)>g.battery or
                net.stored[dest]+size>net.config.storage):
            return
        self.after+=size
        net.spent[node]+=frame_cost(size)
        net.spent[dest]+=1
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+size)
        self.mark(node,t,frame,counts)
        if sample>=self.losses[size] and self.merge(self.history[dest],frame):
            self.version[dest]+=1

    def sortie(self,start=0):
        g=self.g
        frames=manifest_frames(g.ids,g.n)
        self.after+=self.net.manifest
        time=start+g.bootstrap+g.abort_return[0]
        energy=g.bootstrap+g.abort_return[1]
        arrival=start+g.bootstrap+g.origin["Y"][0]
        rt,re=g.recovery["Y"]
        outbound=g.bootstrap+g.origin["Y"][1]
        reserve=len(frames)+1
        last=min(g.deadline-rt-2*reserve-2,arrival+g.energy4-outbound-re-reserve-1)
        if self.visit and arrival<=last:
            picked=[UNKNOWN]*len(g.ids)
            for t in range(start+g.bootstrap,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                elif t>=arrival:
                    offer=self.select(3,t,min(16,g.capacities[3]))
                    if not offer:
                        continue
                    frame,counts=offer
                    n=8+len(frame)
                    if self.net.spent[3]+frame_cost(n)>g.battery:
                        continue
                    self.net.spent[3]+=frame_cost(n)
                    self.net.peak[3]=max(self.net.peak[3],self.net.stored[3]+n)
                    self.after+=n
                    self.mark(3,t,frame,counts)
                    angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                    if angle<=25 and sample>=self.losses[n]:
                        lo,vals=expand(frame)
                        for i,j in enumerate(g.ids):
                            if lo<=j<lo+len(vals):
                                picked[i]=vals[j-lo]
            if any(v!=UNKNOWN for v in picked):
                # A mobile frame has six bytes for trits after the range tag.
                frames.append(rank_frame(picked,0,len(g.ids)))
            time=last+1+rt
            energy=outbound+last+1-arrival+re
        states=[UNKNOWN]*len(g.ids)
        for p in frames:
            size=8+len(p)
            assert size<=16
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(size)>g.battery:
                break
            self.after+=2*size
            self.external[1]+=1+frame_cost(size)
            energy+=1
            time+=2
            if p[0]>=128:
                merge(states,*read_ranks(p))
            else:
                rank=p[0]
                count=manifest_count(g.n,len(g.ids)-rank)
                ids=subset_read(p[1:],g.n,count)
                merge(states,rank,[self.durable[j] for j in ids])
        self.shore.states=states
        self.shore.result=verdict(states)
        return time+1,energy
