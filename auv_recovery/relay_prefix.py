"""One-visit first-alert certification on a directed optical ring with a mobile receiver."""
from collections import deque
from dataclasses import dataclass
from math import ceil
from random import Random

from .interactive_recovery import ATTENUATION, DOWN, FRAME_HEADER, UP, head
from .online_contact import motion
from .optical import OpticalHead, unit
from .optical_network import LinkBudget


UNKNOWN = 2
NO_ALERT = -1
RING = ("A","X","R","Y")  # X and Y are the upstream and downstream validators


def verdict(values):
    for rank,v in enumerate(values):
        if v==UNKNOWN:
            return None
        if v==1:
            return rank
    return NO_ALERT


def conjunction(a,b):
    if 0 in (a,b):
        return 0
    return 1 if a==b==1 else UNKNOWN


def pack(values,bits):
    code = sum(v<<(bits*i) for i,v in enumerate(values))
    return code.to_bytes(ceil(len(values)*bits/8),"little")


def unpack(blob,count,bits):
    code = int.from_bytes(blob,"little")
    return [(code>>(bits*i))&((1<<bits)-1) for i in range(count)]


def encode_reply(ids,local,adaptive):
    # IDs are single bytes in the declared 64/128/256-window backlog.
    dense = b"D"+bytes(ids)+pack(local,2)
    if not adaptive:
        return dense
    mask = [int(v!=0) for v in local]
    kept = [(j,v) for j,v in zip(ids,local) if v!=0]
    sparse = b"S"+pack(mask,1)+bytes(j for j,_ in kept)+pack([v-1 for _,v in kept],1)
    return min((dense,sparse),key=len)


def evaluate_reply(blob,n,remote):
    if blob[:1]==b"D":
        ids = blob[1:1+n]
        return [conjunction(v,remote[j]) for j,v in zip(ids,unpack(blob[1+n:],n,2),strict=True)]
    assert blob[:1]==b"S"
    end = 1+ceil(n/8)
    mask = unpack(blob[1:end],n,1)
    k = sum(mask)
    ids = iter(blob[end:end+k])
    bits = iter(unpack(blob[end+k:],k,1))
    return [conjunction(1+next(bits),remote[next(ids)]) if b else 0 for b in mask]


@dataclass
class Layout:
    n: int
    ids: tuple
    deadline: int
    energy4: int
    battery: int
    capacities: tuple
    shifts: tuple
    origin: dict
    recovery: dict
    between: tuple
    abort_return: tuple
    requests: dict
    nominal_b: str
    rates: tuple
    missing: float
    loss: float
    copies: int
    bootstrap: int
    return_edge: bool
    branch: bool = False
    y_standoff: int = 1


def layout(seed,condition,*,y_read_fraction=0):
    if not 0<=y_read_fraction<=.5:
        raise ValueError("Y pickup must remain in the near half of its LED axis")
    rng = Random(seed)
    n = rng.choice((64,128,256))
    k = rng.choice((4,8,16,24))
    ids = tuple(sorted(rng.sample(range(n),k)))
    width,height = rng.randint(5,13),rng.randint(4,12)
    standoff=max(1,int(height*y_read_fraction))
    pos = ((0,0,-3),(width,0,-3),(width,height,-3),(0,height,-3))
    heads,reads = [],[]
    for i,p in enumerate(pos):
        tx = unit(tuple(b-a for a,b in zip(p,pos[(i+1)%4])))
        rx = unit(tuple(b-a for a,b in zip(p,pos[(i-1)%4])))
        source = OpticalHead(p,tx,rx,25,25,.01)
        axes = tuple(-a for a in tx)
        distance=standoff if i==3 else 1
        read = OpticalHead(tuple(a+distance*b for a,b in zip(p,tx)),axes,axes,25,25,.01)
        heads.append(source)
        reads.append(read)
    caps = [rng.choice((12,16,24,40)) for _ in RING]
    if condition=="branch":
        # A second physical relay lies inside X's LED cone and Y's PD cone.
        p=(width-.6,height-.4,-3)
        relay=OpticalHead(p,unit(tuple(b-a for a,b in zip(p,pos[3]))),
                          unit(tuple(b-a for a,b in zip(p,pos[1]))),25,25,.01)
        for src,dst,cap in ((heads[1],relay,caps[1]),(relay,heads[3],caps[2])):
            assert LinkBudget(1,1e-7,cap*8,1,FRAME_HEADER).byte_capacity(src,dst,ATTENUATION,1)==cap
    for i,cap in enumerate(caps):
        link = LinkBudget(1,1e-7,cap*8,1,FRAME_HEADER)
        assert link.byte_capacity(heads[i],heads[(i+1)%4],ATTENUATION,1)==cap
        assert link.byte_capacity(heads[i],reads[i],ATTENUATION,1)==cap
    backup = head(rng.choice((0,width)),0,UP,UP)
    upload = head(backup.position[0],-1,UP,UP)
    assert LinkBudget(1,1e-7,16*8,1,FRAME_HEADER).byte_capacity(
        upload,head(backup.position[0],0,DOWN,DOWN),ATTENUATION,1)==16
    origin = {node:motion(reads[0],reads[i]) for node,i in (("X",1),("Y",3))}
    recovery = {node:motion(reads[i],upload) for node,i in (("X",1),("Y",3))}
    between = motion(reads[1],reads[3])
    requests = {}
    for label,i,other in (("X",1,3),("Y",3,1)):
        axis = heads[i].rx_axis
        inward = tuple(-a for a in axis)
        request = OpticalHead(tuple(x+a for x,a in zip(pos[i],axis)),inward,inward,25,25,.01)
        assert LinkBudget(1,1e-7,8*caps[i],1,FRAME_HEADER).byte_capacity(request,heads[i],ATTENUATION,1)==caps[i]
        requests[label] = (motion(reads[0],request),motion(reads[other],request),motion(request,reads[i]))
    rates = rng.choice(((.25,.7),(.7,.25),(.55,.55),(.18,.45)))
    deadline = rng.choice((37,47,62,82,105))
    cap0 = caps[0]-FRAME_HEADER
    return Layout(n,ids,deadline,4*rng.choice((35,48,65)),rng.choice((44,72,110)),
                  tuple(caps),tuple(rng.randrange(4) for _ in RING),origin,recovery,between,motion(reads[0],upload),requests,
                  rng.choice(("X","Y")),rates,.16 if condition=="missing" else .05,
                  .12 if condition=="lossy" else .035,2 if condition=="lossy" else 1,
                  ceil((1+k)/cap0),condition!="chain",condition=="branch",standoff)


def samples(g,seed,condition):
    rng = Random(seed)
    truth,observed = {},{}
    for i,node in enumerate(("X","Y")):
        truth[node] = [int(rng.random()<g.rates[i]) for _ in range(g.n)]
        observed[node] = [UNKNOWN if rng.random()<g.missing else v for v in truth[node]]
    noise = [rng.random() for _ in range(g.deadline)]
    if condition=="blackout":
        blocked = rng.choice((0,1,2,3))
        start = rng.randint(5,18)
        for t in range(start,min(g.deadline,start+24)):
            if t%5==blocked:
                noise[t] = 0.
    return truth,observed,noise


def two_visit_floor(g):
    # Both visits are granted a free local manifest and one-slot complete responses.
    for first,second in (("X","Y"),("Y","X")):
        t,e = g.origin[first]
        rt,re = g.recovery[second]
        if (g.bootstrap+t+g.between[0]+rt+5<=g.deadline and
                g.bootstrap+e+g.between[1]+re+3<=g.energy4):
            return True
    return False


def frame_cost(size):
    return 2+ceil(size/16)


def execute(g,obs,noise,hub,mode,chunk,*,frame_losses=None,calendar=None,turn=None):
    """Only the sender of a delivered application message may consult its own observations."""
    k = len(g.ids)
    h = RING.index(hub)
    queues = [deque() for _ in range(4+int(g.branch))]
    spent = [0]*len(queues)
    hub_local=[UNKNOWN]*k if turn is not None else None
    branch_messages=0
    # A delivers the length and full manifest reliably to the co-located AUV.
    wire = k+1+g.bootstrap*FRAME_HEADER
    cap0 = g.capacities[0]-FRAME_HEADER
    spent[0] = sum(frame_cost(FRAME_HEADER+min(cap0,k+1-i)) for i in range(0,k+1,cap0))
    partial = {1:[UNKNOWN]*k,3:[UNKNOWN]*k}
    raw_pages,raw_ids,overheard_queries = {},{},{}
    received = None
    actual = None
    t0,e0 = g.origin[hub]
    rt,re = g.recovery[hub]
    arrive = g.bootstrap+t0
    last = min(g.deadline-rt-3,arrive+g.energy4-g.bootstrap-e0-re-1)-1
    # If leaving A cannot guarantee return, abort at A; budget includes the manifest.
    if arrive>last:
        return dict(output=None,time=g.bootstrap+g.abort_return[0]+3,
                    energy4=g.bootstrap+g.abort_return[1]+1,visits=0,wire=wire+FRAME_HEADER+2,
                    node_energy=max(spent),proof="",pickup=None)

    def send(src,dst,kind,start,count,data):
        nonlocal branch_messages
        payload = bytes((kind,start,count))+data
        width = g.capacities[2 if src==4 else src]-FRAME_HEADER
        frames = [payload[i:i+width] for i in range(0,len(payload),width)]
        # Each hop reassembles the entire message. A fragment is sent a fixed
        # number of times, with no instantaneous reverse ACK or hidden feedback.
        peer=(src+1)%4 if src!=4 else 3
        if g.branch and src==1:
            peer=4 if branch_messages%2 else 2
            branch_messages+=1
        queues[src].append([dst,payload,frames,0,0,set(),peer])

    def arrive_message(i,dst,payload):
        kind,start,count = payload[:3]
        body = payload[3:]
        if hub_local is not None and i==h:
            if kind in (1,6,7):
                hub_local[start:start+count]=[obs[hub][j] for j in body]
            elif kind in (2,8):
                if body[:1]==b"D":
                    hub_local[start:start+count]=[obs[hub][j] for j in body[1:1+count]]
                else:
                    off=1+ceil(count/8)
                    mask=unpack(body[1:off],count,1)
                    ids=iter(body[off:off+sum(mask)])
                    for rank,kept in enumerate(mask,start):
                        if kept:
                            hub_local[rank]=obs[hub][next(ids)]
        if i==h and kind in (1,7):
            if kind==7:
                overheard_queries[start] = body
            for rank,j in enumerate(body,start):
                if obs[hub][j]==0:
                    partial[h][rank]=0
        if i!=dst:
            send(i,dst,*payload[:3],payload[3:])
            return
        if kind==1:  # query at X
            local = [obs["X"][j] for j in body]
            for offset,v in enumerate(local,start):
                if v==0:
                    partial[1][offset]=0
            adaptive = mode.startswith("filter")
            pos = 0
            while pos<count:
                take = count-pos
                if mode.endswith("fit"):
                    capacity = min(g.capacities[1:3])-FRAME_HEADER-3
                    take = 1
                    for length in range(2,count-pos+1):
                        encoded = encode_reply(body[pos:pos+length],local[pos:pos+length],adaptive)
                        if len(encoded)>capacity:
                            break
                        take = length
                send(1,3,2,start+pos,take,encode_reply(body[pos:pos+take],local[pos:pos+take],adaptive))
                pos+=take
        elif kind==2:  # Y can compute each AND from the received bytes and its local record
            state = evaluate_reply(body,count,obs["Y"])
            partial[3][start:start+count] = state
            if hub=="X":
                send(3,1,3,start,count,pack(state,2))
        elif kind==3:
            partial[1][start:start+count] = unpack(body,count,2)
        elif kind==4:  # raw control reaches the remote history holder
            size = 64 if mode=="raw64" else 16
            for off in range(0,g.n,size):
                page = obs[RING[i]][off:off+size]
                send(i,h,5,off,len(page),pack(page,2))
        elif kind==5:
            raw_pages.update(enumerate(unpack(body,count,2),start))
        elif kind==6:
            raw_ids.update(enumerate(body,start))
        elif kind==7:  # request sent directly to the other validator
            local = [obs[RING[i]][j] for j in body]
            if h==1:  # the directed request already passed X; omit all repeated IDs
                send(i,h,9,start,count,pack(local,2))
            else:
                send(i,h,8,start,count,encode_reply(body,local,mode=="pull_filter"))
        elif kind==8:
            partial[h][start:start+count] = evaluate_reply(body,count,obs[hub])
        elif kind==9:
            partial[h][start:start+count] = [conjunction(obs[hub][j],v) for j,v in
                zip(overheard_queries[start],unpack(body,count,2),strict=True)]
        if kind in (5,6):
            for rank,j in raw_ids.items():
                partial[h][rank] = conjunction(obs[hub][j],raw_pages.get(j,UNKNOWN))

    raw = mode.startswith("raw")
    if raw:
        send(0,3 if h==1 else 1,4,0,0,b"")
    for start in range(0,k,chunk):
        ids = bytes(g.ids[start:start+chunk])
        if mode.startswith("pull"):
            send(0,3 if h==1 else 1,7,start,len(ids),ids)
        else:
            send(0,h if raw else 1,6 if raw else 1,start,len(ids),ids)
    for t in range(g.bootstrap,g.deadline):
        edge = t%5 if calendar is None else calendar[t]
        if edge==4:
            if turn is not None and turn.turned:
                wire+=turn.step(t,g,obs,noise,frame_losses,spent)
                continue
            if received is None and arrive<=t<=last:
                value = verdict(partial[h])
                if value is not None:
                    size = FRAME_HEADER+2  # trusted prefix attestation, rank/none and scope
                    cost = frame_cost(size)
                    if spent[h]+cost<=g.battery:
                        spent[h]+=cost
                        wire+=size
                        if noise[t]>=(g.loss if frame_losses is None else frame_losses[size]):
                            attestation = bytes((k,255 if value==NO_ALERT else value))
                            assert attestation[0]==len(g.ids)
                            received = NO_ALERT if attestation[1]==255 else attestation[1]
                            actual = t
                            proof = "".join(map(str,partial[h]))
                elif turn is not None:
                    energy=g.bootstrap+e0+t+1-arrive
                    wire+=turn.offer(g,hub,t,arrive,energy,partial[h],hub_local,spent,noise,frame_losses)
            continue
        # Public rotation: one of four periods has a planned directional outage.
        if (t//5+g.shifts[edge])%4==0:
            continue
        if edge==2 and g.branch:
            if (t//5)%2:
                edge=4
        if not queues[edge] or (edge==3 and not g.return_edge):
            continue
        dst,payload,frames,idx,rep,good,peer = queues[edge][0]
        size = FRAME_HEADER+len(frames[idx])
        charge = frame_cost(size)
        if spent[edge]+charge>g.battery or spent[peer]+1>g.battery:
            continue
        spent[edge]+=charge
        spent[peer]+=1
        wire+=size
        if noise[t]>=(g.loss if frame_losses is None else frame_losses[size]):
            good.add(idx)
        rep+=1
        if rep==g.copies:
            idx+=1
            rep=0
        if idx==len(frames):
            queues[edge].popleft()
            if len(good)==len(frames):
                arrive_message(peer,dst,payload)
        else:
            queues[edge][0][3:5]=[idx,rep]
    if turn is not None and turn.turned:
        assert turn.end<=g.deadline and turn.energy<=g.energy4 and max(spent)<=g.battery
        return dict(**turn.result(),wire=wire+FRAME_HEADER+2,node_energy=max(spent))
    leave = (actual if actual is not None else last)+1
    elapsed = leave+rt+3
    energy = g.bootstrap+e0+(leave-arrive)+re+1
    assert elapsed<=g.deadline and energy<=g.energy4 and max(spent)<=g.battery
    return dict(output=received,time=elapsed,energy4=energy,visits=1,wire=wire+FRAME_HEADER+2,
                node_energy=max(spent),proof=proof if received is not None else "",pickup=actual)


def direct(g,obs,noise,first,*,frame_losses=None):
    # Each local exchange has a request pose at the PD and a pickup pose at the LED.
    k = len(g.ids)
    t = energy = g.bootstrap
    wire = k+1+g.bootstrap*FRAME_HEADER
    width = g.capacities[0]-FRAME_HEADER
    spent = [sum(frame_cost(FRAME_HEADER+min(width,k+1-i)) for i in range(0,k+1,width)),0,0,0]
    returns = g.abort_return
    values = {node:[UNKNOWN]*k for node in ("X","Y")}
    proof = [UNKNOWN]*k
    visits = 0
    pickup = None
    for node in (first,"Y" if first=="X" else "X"):
        i = RING.index(node)
        width = g.capacities[i]-FRAME_HEADER
        initial,between,align = g.requests[node]
        travel = between if visits else initial
        clock = t+travel[0]
        events = []
        for req,size in ((True,k+1),(False,ceil(k/4)+1)):
            if not req:
                clock+=align[0]
            for offset in range(0,size,width):
                times = []
                for _ in range(g.copies):
                    slot = clock+(4-clock)%5
                    times.append(slot)
                    clock = slot+1
                events.append((req,FRAME_HEADER+min(width,size-offset),times))
        rt,re = g.recovery[node]
        cost = clock-t-travel[0]-align[0]+travel[1]+align[1]
        if clock+rt+3>g.deadline or energy+cost+re+1>g.energy4:
            break
        visits+=1
        request_ok = reply_ok = True
        for req,size,times in events:
            good = False
            for slot in times:
                charge = 1 if req else frame_cost(size)
                if not req and not request_ok:
                    continue
                if req:
                    wire+=size
                if spent[i]+charge>g.battery:
                    continue
                spent[i]+=charge
                if not req:
                    wire+=size
                good |= noise[slot]>=(g.loss if frame_losses is None else frame_losses[size])
            if req:
                request_ok &= good
            else:
                reply_ok &= good
        t,energy,returns = clock,energy+cost,(rt,re)
        if request_ok and reply_ok:
            values[node] = unpack(pack([obs[node][j] for j in g.ids],2),k,2)
        proof = list(map(conjunction,values["X"],values["Y"]))
        if verdict(proof) is not None:
            pickup = clock-1
            break
    t+=returns[0]+3
    energy+=returns[1]+1
    assert t<=g.deadline and energy<=g.energy4 and max(spent)<=g.battery
    return dict(output=verdict(proof),time=t,energy4=energy,visits=visits,wire=wire+FRAME_HEADER+2,
                node_energy=max(spent),proof="".join(map(str,proof)),pickup=pickup)
