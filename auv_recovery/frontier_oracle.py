"""Exact content reassignment on paid frames, and an all-grants relaxation."""
from .duty_checkpoint import DutyReplay
from .pipeline_schedule import prepare
from .relay_prefix import UNKNOWN, conjunction, frame_cost, verdict, pack
from .anchor_checkpoint import status_items
from .shore_checkpoint import schedule
from bisect import bisect_right


class PaidTrace(DutyReplay):
    def __init__(self, *args):
        super().__init__(*args, 2.5, "negative")
        self.y_frames, self.rf_frames = [], []
        self.record_cost = None
        self.offers, self.radio_ticks = [], []
        self.y_spend = self.primary_spend = self.special_bytes = 0
        self.regular = {}
        windows = schedule(self.g.ids,self.g.n,self.s.since_checkpoint)
        for i,(start,(_,regular)) in enumerate(windows):
            stop = min(0,windows[i+1][0] if i+1 < len(windows) else 0)
            if regular:
                self.regular.update((t,start) for t in range(start,min(stop,start+30)))

    def pay(self, n, routine):
        ok = super().pay(n,routine)
        if ok and self.record_cost is not None:
            self.record_cost.append(n)
            if not routine:
                self.special_bytes += n
        return ok

    def transfer(self, t, background, routine):
        self.record_cost = []
        self.observe(3,t)
        self.offers.append((t,background,self.regular.get(t),tuple(self.status())))
        y0,p0 = self.net.spent[3],self.external[0]
        sent = super().transfer(t,background,routine)
        self.y_spend += self.net.spent[3]-y0
        self.primary_spend += self.external[0]-p0
        if sent:
            size, = self.record_cost
            self.y_frames.append((t,size if background else size-8,tuple(self.status())))
        self.record_cost = None
        return sent

    def radio(self,t):
        self.radio_ticks.append(t)
        self.record_cost = []
        p0 = self.external[0]
        linked = len(self.y_frames)-1 if self.pending_rf else None
        super().radio(t)
        self.primary_spend += self.external[0]-p0
        if self.record_cost:
            size, = self.record_cost
            self.rf_frames.append((t,size-8,linked))
        self.record_cost = None


def fits(mask, size):
    if mask.bit_count() <= size:
        return True
    start = ((mask & -mask).bit_length()-1)//8*8
    return mask.bit_length()-start <= 4*(size-1)


def assign(requirements, y_sizes, rf_sizes):
    """Enumerate legal two-hop assignments, fail first on constrained records."""
    ym = [0]*len(y_sizes)
    rm = [0]*len(rf_sizes)
    order = sorted(requirements, key=lambda i:len(requirements[i]))
    def search(k):
        if k == len(order):
            return True
        i = order[k]
        bit = 1 << i
        for a,b in requirements[i]:
            if fits(ym[a]|bit,y_sizes[a]) and fits(rm[b]|bit,rf_sizes[b]):
                ym[a] |= bit
                rm[b] |= bit
                if search(k+1):
                    return True
                ym[a] ^= bit
                rm[b] ^= bit
        return False
    return search(0)


def body_size(mask):
    first = ((mask & -mask).bit_length()-1)//8*8
    return min(mask.bit_count(), 1+(mask.bit_length()-first+3)//4)


def make_body(mask, values):
    indices = [i for i in range(mask.bit_length()) if mask & (1<<i)]
    if body_size(mask) == len(indices):
        return bytes(4*i+values[i] for i in indices)
    start = indices[0]//8*8
    page = [3]*(4*((indices[-1]-start+4)//4))
    for i in indices:
        page[i-start] = values[i]
    return bytes([192+start//8])+pack(page,2)


def movable_witness(e, needed, raw_at, target_at):
    """Construct an explicit store-and-forward schedule; all other traffic reserved.

    Recursively cover consecutive chunks of required records. Equality with
    the independent free-Y upper bound proves optimality when this succeeds.
    Absence of such a witness alone does not prove infeasibility.
    """
    if not needed:
        return []
    y_limit = e.g.battery-e.net.spent[3]+e.y_spend
    p_limit = e.g.battery-e.external[0]+e.primary_spend
    byte_limit = e.limit-e.extra+e.special_bytes
    offers = []
    for t,bg,window,vs in e.offers:
        after = bisect_right(e.radio_ticks,t)
        if after == len(e.radio_ticks):
            continue
        mask = 0
        for i in needed:
            if i >= len(vs):
                continue
            v = vs[i]
            actual = v if v<2 else conjunction(raw_at[i],1 if v==2 else UNKNOWN)
            if actual == target_at[i]:
                mask |= 1<<i
        if mask:
            offers.append((t,e.radio_ticks[after],bg,window,mask,vs))
    # Pair each transmission with a separate later RF tick. A routine RF
    # credit forwards exactly the optical frame paid for by that routine.
    def solve(start, earliest, y_left, p_left, byte_left, used):
        if start == len(needed):
            return []
        for end in range(len(needed),start,-1):
            mask = sum(1<<i for i in needed[start:end])
            size = body_size(mask)
            for t,rt,bg,win,available,vs in offers:
                if t < earliest or mask & ~available:
                    continue
                regular = not bg and win is not None and win not in used
                base = 10 if bg else 8
                if base+size > min(24,e.g.capacities[3],e.net.config.storage-e.net.stored[3]):
                    continue
                if size > 8 and not regular:
                    continue
                y_cost = frame_cost(base+size)-(frame_cost(10) if bg else 0)
                p_cost = int(not bg)+frame_cost(8+size)
                byte_cost = 0 if regular else (size if bg else base+size)+8+size
                if y_cost > y_left or p_cost > p_left or byte_cost > byte_left:
                    continue
                tail = solve(end,rt,y_left-y_cost,p_left-p_cost,byte_left-byte_cost,
                             used|{win} if regular else used)
                if tail is not None:
                    page = make_body(mask,vs)
                    assert len(page) == size
                    payload = {i:v for i,v in status_items(page,e.max_slots) if v!=3}
                    assert payload == {i:vs[i] for i in needed[start:end]}
                    return [[t,rt,page.hex(),bg,regular,y_cost,p_cost,byte_cost],*tail]
        return None
    return solve(0,-10**12,y_limit,p_limit,byte_limit,set())


def audit(g, inputs, seed, scenario, target):
    e = PaidTrace(g,inputs,seed,scenario,384)
    prepare(e,False)
    assert e.hours[0] == e.hours[1] == e.hours[3]
    ids = [i for i,h in enumerate(e.hours[0]) if h in e.announced]
    staged = e.durable[:]
    local = e.status()
    e.durable[:] = [2]*e.max_slots
    e.finish()
    uploaded = bool(e.external[1])
    raw = e.shore.states
    def joined(v,x):
        return v if v < 2 else conjunction(x,1 if v == 2 else UNKNOWN)
    def evaluate(snapshot):
        return uploaded and verdict([joined(snapshot[i],x) for i,x in zip(ids,raw)]) == target
    old, relaxed = evaluate(staged), evaluate(local)
    assert not old or relaxed
    if old or not relaxed:
        return old,old,relaxed,old,[]
    jobs = {}
    for j in range(target+1):
        i,x = ids[j],raw[j]
        wanted = int(j == target)
        if joined(3,x) == wanted:
            continue
        jobs[i] = [(a,b) for a,(ty,_,available) in enumerate(e.y_frames)
                   if i < len(available) and joined(available[i],x) == wanted
                   for b,(tr,_,link) in enumerate(e.rf_frames)
                   if ty < tr and (link is None or link == a)]
    fixed = assign(jobs,[s for _,s,_ in e.y_frames],[s for _,s,_ in e.rf_frames])
    raw_at = dict(zip(ids,raw))
    target_at = {i:int(j==target) for j,i in enumerate(ids)}
    witness = [] if fixed else movable_witness(e,sorted(jobs),raw_at,target_at)
    return old,fixed,relaxed,witness is not None,witness
