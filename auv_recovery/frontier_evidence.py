"""Causal checkpointing with priorities for closing the first-alert prefix."""
from .anchor_checkpoint import apply_status, status_items, status_payload
from .duty_checkpoint import DutyReplay
from .relay_prefix import frame_cost, pack


def choose_frame(values, previous, space, chronological=False):
    changed = [i for i, v in enumerate(values) if v != 3 and v != previous[i]]
    if not changed or space < 1:
        return b"", 0
    first = changed[0]
    # Discount past potential positives: an earlier candidate could already
    # be terminal. No node consults A's private mask.
    survival = 1.
    weights = {}
    for i, v in enumerate(values):
        if i in changed:
            weights[i] = (1 / (i+1) if chronological else
                          survival * (1.6 if i == first else 1.) * (2.1 if v == 1 else 1.))
        survival *= .58 if v == 1 else .86 if v == 2 else 1.
    singles = sorted(changed, key=weights.get, reverse=True)[:space]
    best = bytes(4*i + values[i] for i in singles)
    benefit = sum(weights[i] for i in singles)
    for start in range(0, len(values), 8):
        group = values[start:start+4*(space-1)]
        if not group:
            continue
        last = max((j for j in weights if start <= j < start+len(group)), default=-1)
        if last < 0:
            continue
        group = group[:last-start+1]
        body = bytes([192+start//8]) + pack(group + [3]*(-len(group)%4), 2)
        score = sum(w for i,w in weights.items() if start <= i <= last)
        if (score, -len(body)) > (benefit, -len(best)):
            best, benefit = body, score
    return best, benefit


class FrontierReplay(DutyReplay):
    def __init__(self, g, inputs, seed, conditions, budget, mode, batch):
        super().__init__(g, inputs, seed, conditions, budget, 2.5, "negative")
        self.mode, self.batch = mode, batch

    def transfer(self, t, background, routine):
        self.observe(3, t)
        values = self.status()
        base = 10 if background else 8
        space = min(24, self.g.capacities[3])-base
        body, _ = choose_frame(values, self.y_sent, space, self.mode == "chronological")
        if not body:
            return False
        updates = [(i,v) for i,v in status_items(body,self.max_slots)
                   if v != 3 and self.y_sent[i] != v]
        if not (background or routine):
            joint = any(v == 1 for _,v in updates)
            positive = any(v in (1,2) and self.y_sent[i] == 3 for i,v in updates)
            if self.mode == "chronological":
                if len(updates) < self.batch and not joint:
                    return False
            else:
                # For short prefixes, staging a Y-only positive can close the
                # proof immediately when the courier supplies the X side.
                first_positive = next((i for i,v in enumerate(values) if v in (1,2)), None)
                first_ready = positive and first_positive is not None and any(
                    i == first_positive for i,_ in updates)
                if len(updates) < self.batch and not (joint or first_ready):
                    return False
                if self.scarce(t) and not (positive or joint or len(updates) >= self.batch+2):
                    return False
            progress = max(0, min(1, (self.g.n+(t+30)//3600)/self.g.n))
            if self.net.spent[3]+3 > self.g.battery*(.45+.55*progress):
                return False
        n = base+len(body)
        cost = frame_cost(n)-(frame_cost(10) if background else 0)
        if (self.net.spent[3]+cost > self.g.battery or self.net.stored[3]+n > self.net.config.storage
                or self.external[0]+int(not background) > self.g.battery
                or not self.pay(len(body) if background else n, routine)):
            return False
        self.net.spent[3] += cost
        self.net.peak[3] = max(self.net.peak[3], self.net.stored[3]+n)
        self.external[0] += int(not background)
        for i,v in updates:
            apply_status(self.y_sent,i,v)
            apply_status(self.primary,i,v)
        self.rf_dirty, self.last_rf = True, t
        self.pending_rf = (body,True) if routine else None
        return True


class CommitReplay(DutyReplay):
    """Keep the primary receptive; flush completed or sufficiently large proof pages."""
    def __init__(self,g,inputs,seed,conditions,budget,batch,urgent,refine):
        super().__init__(g,inputs,seed,conditions,budget,2.5,"negative")
        self.rf_batch, self.urgent, self.refine = batch,urgent,refine

    def radio(self,t):
        if not self.rf_dirty:
            return
        pending = self.pending_rf
        self.pending_rf = None
        page = status_payload(self.primary,self.rf_sent,8)
        if not page:
            self.rf_dirty = False
            return
        unseen = [(i,v) for i,v in enumerate(self.primary) if v != 3 and self.rf_sent[i] != v]
        first_possible = next((i for i,v in enumerate(self.primary) if v in (1,2)),None)
        has_joint = any(v == 1 for i,v in unseen)
        first = any(i == first_possible for i,v in unseen)
        # A paid routine page expires with its corresponding access frame.
        # It does not make a larger aggregate RF frame free.
        credited = bool(pending and page == pending[0])
        newest = max(i for i,v in enumerate(self.primary) if v != 3)
        remaining = self.max_slots-1-newest
        spare = self.g.battery-self.external[0]
        batch = self.rf_batch if spare < 4*(remaining+1) else 1
        urgent = has_joint or (self.urgent and first)
        closure = self.refine and any(self.rf_sent[i] == 2 and v == 0 for i,v in unseen)
        if len(unseen) < batch and not (urgent or closure):
            return
        size = 8+len(page)
        cost = frame_cost(size)
        if cost > spare or not self.pay(size,credited):
            return
        self.external[0] += cost
        for i,v in status_items(page,self.max_slots):
            apply_status(self.rf_sent,i,v)
            apply_status(self.durable,i,v)
        self.rf_dirty = self.rf_sent != self.primary


class PairedReserve(CommitReplay):
    """Use ordinary telemetry for periodic progress; reserve both hop batteries."""
    def __init__(self,g,inputs,seed,conditions,budget,scale,listen,rf_batch):
        super().__init__(g,inputs,seed,conditions,budget,rf_batch,1,0)
        self.scale, self.listen = scale,listen

    def transfer(self,t,background,routine):
        self.observe(3,t)
        if not (background or routine):
            vals = self.status()
            unseen = [(i,v) for i,v in enumerate(vals) if v != 3 and v != self.y_sent[i]]
            remaining = max(0,self.max_slots-len(vals))
            slack = self.g.battery-self.net.spent[3]
            # Reserve energy for ordinary telemetry and reception through
            # the remaining possible wakes. Count only local battery debits.
            if slack < self.scale*(remaining+1):
                if not any(v==1 for _,v in unseen) or len(unseen)<2:
                    return False
        return super().transfer(t,background,routine)

    def relay_slot(self,t,edge,sample,routine=False):
        if self.listen and edge==2 and t<0 and not routine and self.scarce(t):
            self.observe(3,t)
            # The relay cannot supply anything that changes a negative Y.
            # Enable reception only for a pending positive or missing Y.
            if not any(v != 0 and self.states[3][i] == 2
                       for i,v in enumerate(self.local(3,1))):
                before = self.net.spent[3]
                super().relay_slot(t,edge,-1.,routine)
                self.net.spent[3] = before
                return
        return super().relay_slot(t,edge,sample,routine)


class WakeCommit(CommitReplay):
    """Coalesce routine evidence-only frames as well as discretionary reports."""
    def __init__(self,g,inputs,seed,conditions,budget,minimum,sleep,rf_batch):
        super().__init__(g,inputs,seed,conditions,budget,rf_batch,1,0)
        self.minimum,self.sleep = minimum,sleep

    def transfer(self,t,background,routine):
        self.observe(3,t)
        if not background:
            vals = self.status()
            headroom = self.g.battery-self.net.spent[3]
            left = max(1,self.max_slots-len(vals)+1)
            if headroom < 4*left:
                changes = [v for i,v in enumerate(vals) if v!=3 and self.y_sent[i]!=v]
                if len(changes)<self.minimum and 1 not in changes:
                    return False
        return super().transfer(t,background,routine)

    def relay_slot(self,t,edge,sample,routine=False):
        if self.sleep and edge==2 and t<0 and self.scarce(t):
            if (t//5+self.g.shifts[2])%self.sleep!=0:
                before = self.net.spent[3]
                super().relay_slot(t,edge,-1.,routine)
                self.net.spent[3] = before
                return
        return super().relay_slot(t,edge,sample,routine)
