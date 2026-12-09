"""Joint temporal checkpoints, independent Y side information, and budgeted pickups."""
from .compact_witness import packet,decode
from .mobile_checkpoint import MobileCheckpoint
from .relay_prefix import UNKNOWN,conjunction,frame_cost,pack,unpack,verdict
from .shore_checkpoint import variate
from .wake_checkpoint import unpack_frame
from .witness_words import candidates,unpack_word


class ComplementReplay(MobileCheckpoint):
    def __init__(self,g,inputs,seed,conditions,budget,pace=.7,route="both",batch=5):
        super().__init__(g,inputs,seed,conditions,budget,batch,pace)
        self.route=route
        self.shore_y=[UNKNOWN]*self.max_slots
        self.primary_y=[UNKNOWN]*self.max_slots
        self.sent_y=set()
        self.side_tx=None
        self.visited=""
        self.source_repairs=0
        assert self.net.keep(3,(self.max_slots+7)//8)

    def piggyback(self,t):
        self.observe(3,t)
        if self.transit:
            return
        super().piggyback(t)
        if self.transit:
            return
        net,g=self.net,self.g
        # This is the existing background frame to the primary. A fixed
        # two-byte value encodes an exact prefix or an eight-entry trit block.
        vals=tuple(self.local(3,1))
        best=None
        gain=0
        for word in candidates(self.max_slots,vals):
            start,part=unpack_word(self.max_slots,word)
            utility=sum((1+2*(v==1))/(1+i/20) for i,v in enumerate(part,start)
                        if v!=UNKNOWN and i not in self.sent_y)
            if utility>gain:
                best,gain=word,utility
        if best is None or not self.pay(2,False):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+12)
        # 10 and 12 bytes have identical frame energy in this model.
        start,part=unpack_word(self.max_slots,best)
        self.sent_y.update(i for i,v in enumerate(part,start) if v!=UNKNOWN)
        # Reliable primary port already charged by the calendar, but shore
        # learns nothing before an actual paid RF transmission.
        for i,v in enumerate(part,start):
            if v!=UNKNOWN:
                self.primary_y[i]=v
        self.side_tx=best

    def radio(self,t):
        if self.transit:
            return super().radio(t)
        if self.side_tx is None:
            return
        word=self.side_tx
        self.side_tx=None
        if self.external[0]+frame_cost(10)<=self.g.battery and self.pay(10,False):
            self.external[0]+=frame_cost(10)
            i,vs=unpack_word(self.max_slots,word)
            for j,v in enumerate(vs,i):
                if v!=UNKNOWN:
                    self.shore_y[j]=v

    def itinerary(self,start):
        g=self.g
        choices=(("Y",),("X",),("X","Y"),("Y","X"))
        if self.route=="single":
            choices=choices[:2]
        if self.route in ("X","Y"):
            choices=((self.route,),)
        best=0
        plan=[]
        for route in choices:
            t=start+g.bootstrap
            energy=g.bootstrap
            visits=[]
            for j,hub in enumerate(route):
                transit=g.origin[hub] if j==0 else g.between
                t+=transit[0]
                energy+=transit[1]
                # One receive slot per five-second superframe; its phase is
                # always 4, as specified by the mobile grant calendar.
                first=t+(4-t)%5
                visits.append((hub,t,first))
                energy+=first-t+1
                t=first+1
            back=g.recovery[route[-1]]
            extra=min(g.deadline-t-back[0]-5,g.energy4-energy-back[1]-2)
            if extra<0:
                continue
            score=len(visits)+min(3,extra//5)*.20+(.12 if route[-1]=="Y" else 0)
            if score>best:
                best=score
                share=min(10,extra)//len(visits)
                plan=[]
                t=start+g.bootstrap
                for j,hub in enumerate(route):
                    transit=g.origin[hub] if j==0 else g.between
                    t+=transit[0]
                    last=t+(4-t)%5+5*(share//5)
                    plan.append((hub,t,last))
                    t=last+1
                # Adding five-slot rounds preserves phase at the next visit.
        return plan

    def snapshot_packet(self,hub,kind,reported):
        node=1 if hub=="X" else 3
        values=(self.local(node,0 if node==1 else 1) if kind!="joint" else self.vector(3))
        best=None
        utility=0
        for i in range(0,len(values),4):
            for end in {len(values),min(len(values),i+8),min(len(values),i+16)}:
                p=packet(i,values[i:end])
                # One explicit byte identifies the content type on the mobile link.
                if 9+len(p)>self.g.capacities[node]:
                    continue
                gain=sum((1+(v==1))/(1+j/30) for j,v in enumerate(values[i:end],i)
                         if v!=UNKNOWN and (kind,j) not in reported)
                if gain>utility:
                    best,utility=p,gain
        return best,utility

    def sortie(self,start=0):
        g=self.g
        mask=[int(j in self.announced) for j in self.hours[0]]
        mbytes=bytes((len(mask),))+pack(mask,1)
        assert sum(mask)==len(g.ids) and len(mbytes)<=len(g.ids)+1
        self.after+=self.net.manifest
        frames=[("mask",mbytes)]
        plan=self.itinerary(start)
        self.visited="".join(h for h,_,_ in plan)
        streams={kind:[UNKNOWN]*len(mask) for kind in ("X","Y","joint")}
        time=start+g.bootstrap
        energy=g.bootstrap
        last_hub=None
        for hub,arrival,last in plan:
            travel=g.origin[hub] if last_hub is None else g.between
            energy+=travel[1]+last-arrival+1
            # A node has no feedback about which optical attempts arrived.
            attempted=set()
            for t in range(time,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                elif t>=arrival:
                    node=1 if hub=="X" else 3
                    kinds=("X",) if hub=="X" else ("joint","Y")
                    options=[(*self.snapshot_packet(hub,k,attempted),k) for k in kinds]
                    p,gain,kind=max(options,key=lambda item:item[1]*(1.25 if item[2]=="joint" else 1))
                    if p is None:
                        continue
                    n=9+len(p)
                    if self.net.spent[node]+frame_cost(n)>g.battery:
                        continue
                    self.net.spent[node]+=frame_cost(n)
                    self.after+=n
                    i,vs=decode(p)
                    attempted.update((kind,j) for j,v in enumerate(vs,i) if v!=UNKNOWN)
                    angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                    if sample>=self.losses[n] and angle<=25:
                        for j,v in enumerate(vs,i):
                            if v!=UNKNOWN:
                                streams[kind][j]=v
                        self.source_repairs+=1
            last_hub=hub
            time=last+1
        back=g.recovery[last_hub] if last_hub else g.abort_return
        time+=back[0]
        energy+=back[1]
        ranks=[i for i,v in enumerate(mask) if v]
        joint=[(streams["joint"][i] if streams["joint"][i]!=UNKNOWN else
                conjunction(streams["X"][i],streams["Y"][i])) for i in ranks]
        result=verdict(joint)
        if result is not None:
            frames=[("terminal",bytes((len(ranks),result%256)))]
        elif plan:
            # One self-contained recovery frame in addition to the manifest.
            opts=[("joint",joint),("X",[streams["X"][i] for i in ranks])]
            kind,vals=max(opts,key=lambda item:sum(v!=UNKNOWN for v in item[1]))
            p=packet(0,vals)
            if any(v!=UNKNOWN for v in vals) and 8+len(p)<=16:
                frames.append((kind,p))
        states=[UNKNOWN]*len(ranks)
        decoded_indices=None
        for kind,p in frames:
            n=8+len(p)
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(n)>g.battery:
                break
            self.after+=2*n
            self.external[1]+=1+frame_cost(n)
            time+=2
            energy+=1
            if kind=="terminal":
                self.shore.apply((kind,p))
            elif kind=="mask":
                decoded_indices=[i for i,b in enumerate(unpack(p[1:],p[0],1)) if b]
                states=[self.delivered[i] for i in decoded_indices]
                for i,j in enumerate(decoded_indices):
                    if self.shore_y[j]==0:
                        assert states[i] in (0,UNKNOWN)
                        states[i]=0
            else:
                assert decoded_indices is not None
                offset,values=decode(p)
                for i,v in enumerate(values,offset):
                    if kind=="X":
                        v=conjunction(v,self.shore_y[decoded_indices[i]])
                    if v!=UNKNOWN:
                        assert states[i] in (UNKNOWN,v)
                        states[i]=v
        if self.shore.result is None:
            self.shore.states=states
            self.shore.result=verdict(states)
        return time+1,energy
