"""Progressive conjunction checkpoints on sampled hours with a compact manifest."""
from .wake_checkpoint import WakeReplay,unpack_frame,trit_frame
from .relay_prefix import UNKNOWN,conjunction,frame_cost,verdict


class FusedWake(WakeReplay):
    def __init__(self,g,inputs,seed,conditions,budget,batch=6):
        super().__init__(g,inputs,seed,conditions,budget,batch,False)
        self.delivered=[UNKNOWN]*self.max_slots
        self.snapshots={}
        self.repeats={}
        self.previous_time={}
        self.piggybacks=0
        for node in (1,2,3,4) if g.branch else (1,2,3):
            # Track the last reported two-bit vector and one clock per group.
            assert self.net.keep(node,(self.max_slots+3)//4+2*self.groups)

    def vector(self,node):
        if node==1:
            return self.local(1,0)
        if node in (2,4):
            return self.states[node]
        return [conjunction(self.states[3][i],self.obs["Y"][j])
                for i,j in enumerate(self.hours[3])]

    def packet_for(self,node,t,routine,capacity=None):
        cap=capacity or self.g.capacities[2 if node==4 else node]
        # Fixed subranges permit a later cumulative version to repair losses
        # of earlier versions. Keep the same ranges even on a short gateway.
        step=self.limit_width
        local=self.vector(node)
        result=None
        for i in range(0,len(local),step):
            part=local[i:i+step]
            while part and part[-1]==UNKNOWN:
                part=part[:-1]
            if not part:
                continue
            frame=trit_frame(0,i,part)
            if len(frame)+8>cap:
                continue
            key=node,i
            known=sum(v!=UNKNOWN for v in part)
            old=self.snapshots.get(key,0)
            reps=self.repeats.get(key,0)
            delta=known-old
            if delta<=0:
                if node==3 or reps>=3 or t-self.previous_time.get(key,t)<20:
                    continue
            # Coalesce across separate wakes. A newly seen positive can
            # discharge an existing prefix and justifies an earlier flush.
            min_update=self.batch
            if routine or t>=0 or len(part)==step:
                min_update=1
            if delta>0 and delta<min_update:
                if not any(v==1 for v in part[-delta:]) or delta<max(1,min_update//2):
                    continue
            score=(delta+old*.26**reps)/(len(frame)+8)/(1+i/12)
            if result is None or score>result[0]:
                result=score,frame,known
        return result

    def offer(self,node,kind,t,routine=False,for_mobile=False):
        return self.packet_for(node,t,routine)

    def mark(self,node,t,frame,known):
        _,i,_=unpack_frame(frame)
        key=node,i
        self.repeats[key]=(1 if known>self.snapshots.get(key,0) else self.repeats.get(key,0)+1)
        self.snapshots[key]=known
        self.previous_time[key]=t

    def service(self,t,sample,routine,attempted):
        self.observe(3,t)
        if self.transit:
            return
        offer=self.packet_for(3,t,routine)
        if not offer:
            return
        _,frame,known=offer
        n=len(frame)+8
        net=self.net
        if (net.spent[3]+frame_cost(n)>self.g.battery or self.external[0]+1>self.g.battery
                or net.stored[3]+n>net.config.storage or not self.pay(n,routine)):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=frame_cost(n)
        self.external[0]+=1
        self.mark(3,t,frame,known)
        self.transit=frame,routine
        if routine:
            attempted[0]=True

    def radio(self,t):
        if self.transit:
            frame,routine=self.transit
            self.transit=None
            n=8+len(frame)
            if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
                self.external[0]+=frame_cost(n)
                self.apply(self.delivered,frame)

    def sortie(self,start=0):
        from .relay_prefix import pack,unpack
        g=self.g
        mask=[int(j in self.announced) for j in self.hours[0]]
        assert sum(mask)==len(g.ids)
        p=bytes((len(mask),))+pack(mask,1)
        n=8+len(p)
        assert n<=16 and len(p)<=len(g.ids)+1
        self.after+=self.net.manifest+n
        if self.external[1]+1+frame_cost(n)<=g.battery:
            self.external[1]+=1+frame_cost(n)
            self.after+=n
            self.shore.states=[self.delivered[i] for i,b in enumerate(unpack(p[1:],p[0],1)) if b]
            self.shore.result=verdict(self.shore.states)
        return start+g.bootstrap+g.abort_return[0]+3,g.bootstrap+g.abort_return[1]+1
