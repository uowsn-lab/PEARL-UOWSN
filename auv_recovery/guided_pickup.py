"""Optional post-fault A-to-X request concurrent with an existing courier flight."""
from .anchor_checkpoint import joint_read, joint_return
from .cumulative_checkpoint import decode, encode
from .relay_prefix import UNKNOWN, conjunction, frame_cost, pack, unpack, verdict
from .shore_checkpoint import variate
from .surplus_checkpoint import SurplusCheckpoint


def page(scope, values, counts, capacity):
    best, utility = None, 0
    for start in (0, 16):
        for end in range(start + 1, len(values) + 1):
            part = tuple(values[start:end])
            payload = encode(scope, start, part)
            if 8 + len(payload) > capacity:
                continue
            score = sum((1 + (v == 1)) / (1 + j / 24) / (1 + counts[j])
                        for j, v in enumerate(part, start) if v != UNKNOWN)
            if score > utility:
                best, utility = payload, score
    return best


def request_frame(mask, timing):
    # Position is a synchronized wake index. The frame length delimits the mask.
    return bytes((timing,)) + pack(mask, 1)


def grant_window(first, last):
    """Pack first mobile grant and up to four subsequent grants in one byte."""
    assert first % 5 == 4 and first//5 < 32 and last >= first
    return first//5 | (min(4,(last-first)//5) << 5)


def read_window(code):
    first = 5*(code & 31)+4
    return first, first+5*(code >> 5)


def projection_positions(request, count):
    explicit = min(count, 8*(len(request)-1))
    bits = unpack(request[1:], explicit, 1)
    return [i for i,b in enumerate(bits) if b] + list(range(explicit, count))


def projected_frame(values):
    # One byte explicitly distinguishes a candidate response. For a full
    # vector its length is known to both ends from the paid candidate mask.
    binary = UNKNOWN not in values
    base = 2 if binary else 3
    word = sum(v * base**i for i, v in enumerate(values))
    return bytes((int(binary),)) + word.to_bytes((word.bit_length()+7)//8, "little")


def read_projection(payload, count):
    base = 2 if payload[0] else 3
    word = int.from_bytes(payload[1:], "little")
    values = []
    for _ in range(count):
        word, v = divmod(word, base)
        values.append(v)
    assert word == 0
    return values


class GuidedPickup(SurplusCheckpoint):
    def __init__(self, *args, mode="gated"):
        super().__init__(*args)
        if mode not in ("simple", "guided", "selective", "paced", "compact", "paced_only",
                        "reserve","spread","short","tail","blind","coverage","adaptive",
                        "gated","gated_blind","gated_immediate"):
            raise ValueError(mode)
        self.pickup_mode = mode
        self.audit = dict(armed=0, query=0, accepted=0, projected=0, extra_tx=0,
                          extra_rx=0, extra_good=0, request_wire=0, extra_wire=0,
                          skipped=0, complete=0, tail_bytes=0)

    def sortie(self, start=0):
        g, net = self.g, self.net
        begin = start + g.bootstrap
        arrival = begin + g.origin["X"][0]
        outbound = g.bootstrap + g.origin["X"][1]
        rt, re = g.recovery["X"]
        last = min(g.deadline-rt-4, arrival+g.energy4-outbound-re-2)
        mask = [int(h in self.announced) for h in self.hours[0]]
        indices = [j for j, flag in enumerate(mask) if flag]
        contract = self.pickup_mode not in ("guided","selective")
        # A issues a finite X transmission lease. Last service slot is an
        # absolute timestamp (one byte within the public mission horizon).
        # Both endpoints know the wake count, so no length field is needed.
        first_mobile = arrival + (4-arrival) % 5
        gated = self.pickup_mode.startswith("gated")
        if first_mobile > last:
            return super().sortie(start)
        short = gated or self.pickup_mode in ("short","adaptive","blind","simple")
        expiry = min(last,first_mobile+20) if short else last
        timing = grant_window(first_mobile, expiry) if short else expiry if contract else arrival
        request = request_frame(mask, timing)
        if contract:
            # Omitted suffix bits mean "include". A small grant can overfetch
            # ordinary wakes, but it can never exclude a real candidate.
            request = request[:g.capacities[0]-8]
        response_positions = projection_positions(request, len(mask))
        passive = self.pickup_mode == "coverage"
        if self.pickup_mode == "adaptive" or gated:
            # Advertise candidates only when projecting actually saves a
            # worst-case payload byte and a full wake log may hit the MTU.
            size_all = (3**len(mask)-1).bit_length()
            size_subset = (3**len(response_positions)-1).bit_length()
            passive = (9+(size_all+7)//8 <= g.capacities[1] or
                       (size_subset+7)//8 >= (size_all+7)//8)
            if gated and passive:
                return super().sortie(start)
        if self.pickup_mode in ("blind","gated_blind"):
            request = request[:1]
            response_positions = projection_positions(request, len(mask))
        qsize = 8 + len(request)
        # The extra receiver listen costs one unit even if no frame arrives.
        spare = (self.pickup_mode in ("guided","selective") and arrival < first_mobile <= last-1
                 and (arrival//5 + g.shifts[1]) % 4 != 0)
        if (first_mobile > last or qsize > g.capacities[0]
                or not passive and net.spent[0]+frame_cost(qsize) > g.battery
                or self.pickup_mode == "selective" and not spare):
            return super().sortie(start)
        self.audit["armed"] = 1
        self.after += net.manifest
        raw = [UNKNOWN]*len(mask)
        self.seen = set()
        counts = [0]*len(mask)
        subscription = None
        window_start, window_end = arrival, last
        listened = 0
        t = begin
        next_attempt = 0
        certified_frame = False
        departure = None
        while t <= last-listened:
            edge = self.calendar[t]
            sample = self.noise[t]
            if self.s.outage and variate(self.seed, t//10, 1) < self.s.outage:
                sample = -1
            if (edge == 0 and not passive and not self.audit["query"] and t < first_mobile
                    and (t//5 + g.shifts[0]) % 4 and net.stored[0]+qsize <= net.config.storage):
                self.audit["query"] = 1
                self.audit["request_wire"] = qsize
                net.spent[0] += frame_cost(qsize)
                net.peak[0] = max(net.peak[0], net.stored[0]+qsize)
                self.after += qsize
                if net.spent[1] < g.battery and net.stored[1]+qsize <= net.config.storage:
                    net.spent[1] += 1
                    net.peak[1] = max(net.peak[1], net.stored[1]+qsize)
                    if sample >= self.losses[qsize]:
                        subscription = bytes(request)
                        if short:
                            window_start, window_end = read_window(subscription[0])
                        assert net.keep(1, len(subscription))
                        self.audit["accepted"] = 1
            elif edge != 4:
                extra = spare and edge == 1 and arrival <= t < first_mobile
                if extra:
                    listened = 1
                    self.audit["extra_rx"] = 1
                if extra and subscription is not None and subscription[0] <= t:
                    self.transmit(raw, counts, response_positions, subscription, sample, t, extra=True)
                else:
                    self.relay_slot(t, edge, sample)
            elif t >= arrival:
                leased = contract and subscription is not None
                if leased and (t < max(next_attempt,window_start) or t > window_end):
                    self.audit["skipped"] += 1
                else:
                    bytes_before = self.after
                    certified_frame = self.transmit(raw, counts, response_positions, subscription,
                                                    sample, t, extra=False, listening=departure is None)
                    size = self.after-bytes_before
                    if departure is not None:
                        self.audit["tail_bytes"] += size
                    if leased and size and self.pickup_mode in ("paced","paced_only"):
                        remaining = (g.battery-net.spent[1])//frame_cost(size)
                        slots_left = (window_end-t)//5
                        # A scarce duplicate is more useful in a later
                        # coherence interval. Never delay the first frame.
                        if remaining and slots_left >= 2:
                            gap = min(slots_left,max(2,slots_left//remaining))
                            next_attempt = t+5*gap
                    if leased and size and (self.pickup_mode in ("reserve","spread","short","tail","adaptive","blind","gated","gated_blind")):
                        remaining = (g.battery-net.spent[1])//frame_cost(size)
                        slots_left = (window_end-t)//5
                        if remaining == 1 and slots_left > 1:
                            gap = slots_left if self.pickup_mode == "tail" else (slots_left+1)//2
                            next_attempt = t + 5*max(2,gap)
                        elif self.pickup_mode == "spread" and remaining >= 2 and slots_left > remaining:
                            next_attempt = t + 10
                if departure is None and (all(raw[j] != UNKNOWN for j in indices)
                        or certified_frame and (gated or self.pickup_mode in ("paced","compact","reserve","spread","short","tail","adaptive","blind","simple"))
                        or passive and all(j in self.seen for j in indices)):
                    departure = t+1
                    if not leased and not passive:
                        break
                    # No acknowledgment of success. Keep charging the source
                    # until lease expiry, even after the vehicle leaves.
            if departure is not None and subscription is not None and contract and t >= window_end:
                break
            t += 1
        if subscription is not None:
            net.stored[1] -= len(subscription)
        end = t if departure is None else departure
        time = end + rt
        energy = outbound + end-arrival + listened + re
        payload = joint_return(indices, self.max_slots, [raw[j] for j in indices])
        size = 8 + len(payload)
        assert size <= 16
        if (time+3 <= g.deadline and energy+1 <= g.energy4
                and self.external[1]+1+frame_cost(size) <= g.battery):
            self.after += 2*size
            self.external[1] += 1+frame_cost(size)
            time += 2
            energy += 1
            ranks, values = joint_read(payload, self.max_slots, len(indices))
            self.shore.states = [self.durable[j] if self.durable[j] < 2 else
                                 conjunction(values[i], 1 if self.durable[j] == 2 else UNKNOWN)
                                 for i,j in enumerate(ranks)]
            self.shore.result = verdict(self.shore.states)
        return time+1, energy

    def transmit(self, raw, counts, indices, subscription, sample, t, extra, listening=True):
        g, net = self.g, self.net
        vals = self.local(1, 0)
        capacity = g.capacities[1]
        payload = None
        if subscription is not None:
            # Receiver can identify a projection by a reserved low-bit tag 11.
            # Legacy page encodings only use 00, 01, 10. Tag and radix share
            # the already counted first projection byte.
            positions = projection_positions(subscription,len(vals))
            chosen = [vals[j] for j in positions]
            body = projected_frame(chosen)
            if 8+len(body) <= capacity:
                payload = bytes(((body[0]<<2)|3,)) + body[1:]
        if payload is None:
            payload = page(self.max_slots, vals, counts, capacity)
        if payload is None:
            return
        size = 8+len(payload)
        # Reserve one ordinary mobile reply when advancing a transmission.
        charge = frame_cost(size)
        if (net.spent[1]+charge*(1+int(extra)) > g.battery
                or net.stored[1]+size > net.config.storage):
            return
        net.spent[1] += charge
        net.peak[1] = max(net.peak[1], net.stored[1]+size)
        self.after += size
        if extra:
            self.audit["extra_tx"] += 1
            self.audit["extra_wire"] += size
        projected = payload[0] & 3 == 3
        if projected:
            self.audit["projected"] += 1
        else:
            offset, part = decode(self.max_slots, payload)
            for j in range(offset, offset+len(part)):
                counts[j] += 1
        if not listening:
            return
        angle = self.s.angular_span * abs(2*variate(self.seed, t//5, 3)-1)
        if angle > 25 or sample < self.losses[size]:
            return
        if extra:
            self.audit["extra_good"] += 1
        if projected:
            body = bytes((payload[0]>>2,)) + payload[1:]
            for j,v in zip(indices, read_projection(body, len(indices)), strict=True):
                raw[j] = v
            self.audit["complete"] += 1
            return True
        else:
            raw[offset:offset+len(part)] = part
            self.seen.update(range(offset, offset+len(part)))
