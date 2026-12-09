"""Charged one-decision progress report and a physically scheduled second contact."""
from math import ceil

from .interactive_recovery import FRAME_HEADER
from .relay_prefix import UNKNOWN, conjunction, frame_cost, pack, unpack, verdict


def progress_packet(partial,local,capacity):
    start=partial.index(UNKNOWN)
    count=min(len(partial)-start,4*(capacity-FRAME_HEADER-2))
    # 0 confirmed negative, 3 confirmed positive, 1 locally positive, 2 open.
    values=[(3 if v==1 else v) if v!=UNKNOWN else local[i]
            for i,v in enumerate(partial[start:start+count],start)]
    if all(v==UNKNOWN for v in values) and start==0:
        return None
    return bytes((start,count))+pack(values,2)


def decode_progress(packet,k):
    start,count=packet[:2]
    assert count>0 and start+count<=k and len(packet)==2+ceil(count/4)
    return [0]*start+unpack(packet[2:],count,2)+[UNKNOWN]*(k-start-count)


def final_proof(codes,ranks,answers):
    states=[0 if v==0 else 1 if v==3 else UNKNOWN for v in codes]
    for i,v in zip(ranks,answers,strict=True):
        states[i]=conjunction(codes[i],v)
    return states


def itinerary(g,node,t,spent4,count):
    """t is the first slot after a paid progress reception at the first read pose."""
    other="Y" if node=="X" else "X"
    _,travel,align=g.requests[other]
    rt,re=g.recovery[other]
    width=g.capacities[1 if other=="X" else 3]-FRAME_HEADER
    clock=t+travel[0]
    events=[]
    for request,length in ((True,1+count),(False,1+ceil(count/4))):
        if not request:
            clock+=align[0]
        for off in range(0,length,width):
            size=FRAME_HEADER+min(width,length-off)
            for copy in range(g.copies):
                slot=clock+(4-clock)%5
                events.append((slot,request,size,off,copy==g.copies-1))
                clock=slot+1
    energy=spent4+travel[1]+align[1]+clock-t-travel[0]-align[0]+re+1
    if clock+rt+3>g.deadline or energy>g.energy4:
        return None
    return events,clock+rt+3,energy


def return_value(codes,ranks,r,m):
    """Expected 3:1 certification utility under a simple independent remote-value prior."""
    reach,positive=1.,0.
    queried=set(ranks)
    for i,code in enumerate(codes):
        if code==3:
            positive+=reach
            reach=0.
            break
        if code==0:
            continue
        if i not in queried:
            reach=0.
            break
        if code==1:
            positive+=reach*(1-m)*r
        reach*= (1-m)*(1-r)
    return 3*positive+reach


class TurnContact:
    def __init__(self,delay,decide):
        self.delay,self.decide=delay,decide
        self.sent=0
        self.rx=None
        self.features=None
        self.turned=False
        self.events={}
        self.packet_ok={True:True,False:True}
        self.frag_ok=False
        self.proof=None
        self.progress_bytes=0
        self.end=None
        self.energy=None

    def offer(self,g,hub,t,arrive,spent4,partial,local,spent,noise,losses):
        if self.sent or (t-arrive)//5<self.delay:
            return 0
        h=1 if hub=="X" else 3
        if not itinerary(g,hub,t+1,spent4,1):
            return 0
        packet=progress_packet(partial,local,g.capacities[h])
        if packet is None:
            return 0
        size=FRAME_HEADER+len(packet)
        if spent[h]+frame_cost(size)>g.battery:
            return 0
        spent[h]+=frame_cost(size)
        self.sent=1
        self.progress_bytes=size
        if noise[t]<(g.loss if losses is None else losses[size]):
            return size
        self.rx=(t,packet.hex())
        codes=decode_progress(packet,len(g.ids))
        ids=[]
        for i,v in enumerate(codes):
            if v==3:
                break
            if v in (1,UNKNOWN):
                ids.append(i)
        if not ids:
            return size
        for n in range(len(ids),0,-1):
            route=itinerary(g,hub,t+1,spent4,n)
            if route:
                break
        if not route:
            return size
        events,end,energy=route
        ranks=ids[:n]
        later="Y" if hub=="X" else "X"
        p=g.rates[0 if later=="X" else 1]
        # First fields are public geometry, time and frame budget. The last fields
        # use only the actually decoded progress bytes, including implicit negatives.
        self.features=[1.,(g.deadline-t)/70,(g.energy4-spent4)/200,g.between[0]/20,
                       float(hub=="X"),len(g.ids)/24,(t-arrive)/20,g.capacities[h]/40,
                       packet[0]/len(g.ids),float(codes[packet[0]]==1),codes.count(1)/len(codes),
                       codes.count(UNKNOWN)/len(codes),return_value(codes,ranks,p,g.missing)/3]
        if not self.decide(self.features):
            return size
        self.turned=True
        self.end,self.energy=end,energy
        self.codes,self.ranks=codes,ranks
        self.request=bytes([len(ranks)]+[g.ids[i] for i in ranks])
        self.reply=None
        self.request_data=bytearray(len(self.request))
        self.reply_data=bytearray(1+ceil(len(ranks)/4))
        self.events={slot:(req,sz,off,last) for slot,req,sz,off,last in events}
        self.other=later
        self.proof=final_proof(codes,[],[])
        return size

    def step(self,t,g,obs,noise,losses,spent):
        if t not in self.events:
            return 0
        req,size,offset,last=self.events[t]
        i=1 if self.other=="X" else 3
        if not req and not self.packet_ok[True]:
            return 0
        charge=1 if req else frame_cost(size)
        active=spent[i]+charge<=g.battery
        if active:
            spent[i]+=charge
        if active and noise[t]>=(g.loss if losses is None else losses[size]):
            if not req and self.reply is None:
                ids=self.request_data[1:]
                assert self.request_data[0]==len(ids)
                self.reply=bytes((len(ids),))+pack([obs[self.other][j] for j in ids],2)
            source=self.request if req else self.reply
            dest=self.request_data if req else self.reply_data
            stop=offset+size-FRAME_HEADER
            dest[offset:stop]=source[offset:stop]
            self.frag_ok=True
        if last:
            self.packet_ok[req]&=self.frag_ok
            self.frag_ok=False
        if t==max(self.events) and self.packet_ok[False]:
            assert self.reply_data[0]==len(self.ranks)
            self.proof=final_proof(self.codes,self.ranks,unpack(self.reply_data[1:],len(self.ranks),2))
        return size if req or active else 0

    def result(self):
        return dict(output=verdict(self.proof),proof="".join(map(str,self.proof)),time=self.end,
                    energy4=self.energy,visits=2,pickup=max(self.events) if verdict(self.proof) is not None else None)
