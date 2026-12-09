"""Causal literature SOTA baselines evaluated under identical 3D optical/resource bounds.

Implements and dev-tunes five peer-reviewed (TMC / ToN / TWC / INFOCOM, 2023-2026)
scheduling paradigms against the exact simulator physics in auv_recovery/:
  1. FER-AUV        (Cheng et al., IEEE TWC 2023; Xu et al., IEEE TMC 2026)
  2. UOWSN-AoI      (Tian et al., IEEE INFOCOM 2023)
  3. AoII-CMDP      (Maatouk et al., IEEE TWC 2023; Bountrogiannis et al., IEEE/ACM ToN 2025)
  4. Lyapunov-DPP   (Huang et al., IEEE TMC 2026)
  5. GAMD           (An et al., IEEE/ACM ToN 2026; Chiariotti et al., IEEE/ACM ToN 2026)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
from pathlib import Path

from auv_recovery.anchor_checkpoint import (
    AnchorReplay,
    apply_status,
    joint_read,
    joint_return,
    status_items,
    status_payload,
)
from auv_recovery.cumulative_checkpoint import decode, encode
from auv_recovery.duty_checkpoint import DutyReplay
from auv_recovery.frontier_study import SCENES, SCENARIOS, TOPO, prepare
from auv_recovery.mobile_checkpoint import MobileCheckpoint
from auv_recovery.relay_prefix import UNKNOWN, conjunction, frame_cost, pack, verdict
from auv_recovery.shore_checkpoint import variate
from auv_recovery.shore_worlds import worlds


ROOT = Path(__file__).resolve().parents[1]
TUNING_PATH = ROOT / "output" / "evidence-frontier" / "sota-tuning.json"


def select_weighted_payload(status, previous, space, weight_fn, *, base=8, per_energy=False):
    """Build a decodable compact status payload maximizing weighted metric or per-energy gain."""
    if space <= 0:
        return None, 0.0
    changed = [i for i, (v, old) in enumerate(zip(status, previous)) if v != 3 and v != old]
    if not changed:
        return None, 0.0

    weights = {i: weight_fn(i, status[i], previous[i]) for i in changed}
    ordered = sorted(changed, key=lambda idx: (weights[idx], -idx), reverse=True)

    best_body = None
    best_obj = -1.0
    best_gain = 0.0
    best_len = 10**9

    # 1. Selective individual-wake encoding (1 byte per index for max_slots <= 47).
    limit = min(space, len(ordered))
    ks = range(1, limit + 1) if per_energy else (limit,)
    for k in ks:
        indices = ordered[:k]
        body = bytes(4 * i + status[i] for i in indices)
        gain = sum(weights[i] for i in indices)
        obj = gain / frame_cost(base + len(body)) if per_energy else gain
        if (obj, -len(body)) > (best_obj, -best_len):
            best_obj, best_body, best_gain, best_len = obj, body, gain, len(body)

    # 2. Packed 8/16/24/32-slot contiguous 2-bit blocks (matches status_payload).
    for i in range(0, len(status), 8):
        for width in (8, 16, 24, 32):
            data = status[i : i + width]
            if len(data) < 2:
                continue
            n = (len(data) + 3) // 4
            if n + 1 > space:
                continue
            gain = sum(weights[j] for j in changed if i <= j < i + len(data))
            if gain <= 0:
                continue
            padded = data + [3] * (4 * n - len(data))
            body = bytes((192 + i // 8,)) + pack(padded, 2)
            obj = gain / frame_cost(base + len(body)) if per_energy else gain
            if (obj, -len(body)) > (best_obj, -best_len):
                best_obj, best_body, best_gain, best_len = obj, body, gain, len(body)

    return best_body, best_gain


def commit_transfer(engine, t, background, routine, payload, base):
    """Apply hard Y/RF battery, storage, and pre-failure byte bounds identically to AnchorReplay."""
    g, net = engine.g, engine.net
    n = base + len(payload)
    extra_energy = frame_cost(n) - (frame_cost(10) if background else 0)
    if (
        net.spent[3] + extra_energy > g.battery
        or net.stored[3] + n > net.config.storage
        or engine.external[0] + int(not background) > g.battery
        or not engine.pay(len(payload) if background else n, routine)
    ):
        return False
    net.spent[3] += extra_energy
    net.peak[3] = max(net.peak[3], net.stored[3] + n)
    engine.external[0] += int(not background)
    for i, v in status_items(payload, engine.max_slots):
        apply_status(engine.y_sent, i, v)
        apply_status(engine.primary, i, v)
    engine.rf_dirty = True
    engine.last_rf = t
    engine.pending_rf = (payload, routine) if routine else None
    return True


def custom_sortie(engine, start, score_fn):
    """Physical post-failure AUV rendezvous at X matching AnchorReplay accounting."""
    g = engine.g
    mask = [int(j in engine.announced) for j in engine.hours[0]]
    body = bytes((len(mask),)) + pack(mask, 1)
    assert sum(mask) == len(g.ids) and len(body) <= len(g.ids) + 1
    engine.after += engine.net.manifest
    time = start + g.bootstrap + g.abort_return[0]
    energy = g.bootstrap + g.abort_return[1]
    arrival = start + g.bootstrap + g.origin["X"][0]
    rt, re = g.recovery["X"]
    outgoing = g.bootstrap + g.origin["X"][1]
    last = min(g.deadline - rt - 4, arrival + g.energy4 - outgoing - re - 2)
    raw = [UNKNOWN] * len(mask)
    txcount = [0] * len(mask)
    if arrival <= last:
        for t in range(start + g.bootstrap, last + 1):
            sample = engine.noise[t]
            if engine.s.outage and variate(engine.seed, t // 10, 1) < engine.s.outage:
                sample = -1
            if engine.calendar[t] != 4:
                engine.relay_slot(t, engine.calendar[t], sample)
                continue
            if t < arrival:
                continue
            vals = engine.local(1, 0)
            best = None
            utility = 0.0
            for i in (0, 16):
                for end in range(i + 1, len(vals) + 1):
                    part = tuple(vals[i:end])
                    p = encode(engine.max_slots, i, part)
                    if 8 + len(p) > g.capacities[1]:
                        continue
                    score = score_fn(vals, part, i, txcount)
                    if score > utility:
                        utility, best = score, p
            if best is None:
                continue
            n = 8 + len(best)
            if engine.net.spent[1] + frame_cost(n) > g.battery:
                continue
            engine.net.spent[1] += frame_cost(n)
            engine.after += n
            i, part = decode(engine.max_slots, best)
            for j in range(i, i + len(part)):
                txcount[j] += 1
            angle = engine.s.angular_span * abs(2 * variate(engine.seed, t // 5, 3) - 1)
            if angle <= 25 and sample >= engine.losses[n]:
                raw[i : i + len(part)] = part
                if all(v != UNKNOWN for v, b in zip(raw, mask) if b):
                    last = t
                    break
        time = last + 1 + rt
        energy = outgoing + last + 1 - arrival + re
    indices = [i for i, b in enumerate(mask) if b]
    frames = [joint_return(indices, engine.max_slots, [raw[j] for j in indices])]
    ranks = []
    source = [UNKNOWN] * len(g.ids)
    for p in frames:
        n = 8 + len(p)
        if time + 3 > g.deadline or energy + 1 > g.energy4 or engine.external[1] + 1 + frame_cost(n) > g.battery:
            break
        engine.after += 2 * n
        engine.external[1] += 1 + frame_cost(n)
        time += 2
        energy += 1
        ranks, source = joint_read(p, engine.max_slots, len(g.ids))
    if ranks:
        engine.shore.states = [
            engine.durable[j] if engine.durable[j] < 2 else conjunction(source[i], 1 if engine.durable[j] == 2 else UNKNOWN)
            for i, j in enumerate(ranks)
        ]
        engine.shore.result = verdict(engine.shore.states)
    return time + 1, energy


class UowsnAoiReplay(AnchorReplay):
    """AoI-minimizing optical scheduling baseline (Tian et al., IEEE INFOCOM 2023)."""

    def __init__(self, g, inputs, seed, conditions, budget, aoi_thresh=4, y_pace=0.55):
        super().__init__(g, inputs, seed, conditions, budget, 0, aoi_thresh, 2, 3, y_pace)
        self.aoi_thresh = aoi_thresh

    def transfer(self, t, background, routine):
        self.observe(3, t)
        net, g = self.net, self.g
        statuses = self.status()
        base = 10 if background else 8
        space = min(24, g.capacities[3]) - base
        L = max(1, len(statuses) - 1)
        payload, _ = select_weighted_payload(
            statuses,
            self.y_sent,
            space,
            lambda i, v, old: 1.0 + 2.5 * (i / L) + (0.5 if v == 1 else 0.0),
            base=base,
            per_energy=False,
        )
        if not payload:
            return False
        changes = [(i, v) for i, v in status_items(payload, self.max_slots) if v != 3 and self.y_sent[i] != v]
        if not changes:
            return False
        if not (background or routine):
            k_cur = len(statuses) - 1
            k_sync = max((i for i, v in enumerate(self.y_sent[: len(statuses)]) if v != 3), default=-1)
            aoi_gap = k_cur - k_sync
            progress = min(1.0, max(0.0, (g.n + (t + 30) // 3600) / g.n))
            if net.spent[3] + 3 > g.battery * (1.0 - self.y_pace + self.y_pace * progress):
                return False
            if aoi_gap < self.aoi_thresh and len(changes) < self.aoi_thresh:
                return False
        return commit_transfer(self, t, background, routine, payload, base)

    def sortie(self, start=0):
        return custom_sortie(
            self,
            start,
            lambda vals, part, i, txcount: sum(
                (1.0 + (v == 1)) * (1.0 + j / 16.0) / (1.0 + txcount[j])
                for j, v in enumerate(part, i)
                if v != UNKNOWN
            ),
        )


def _softmax_attention(logits):
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    z = sum(ex)
    return [e / z for e in ex]


class GamdAttnReplay(AnchorReplay):
    """Attention-prioritized belief-value collection (An et al., ToN 2026; Chiariotti et al., ToN 2026)."""

    def __init__(self, g, inputs, seed, conditions, budget, temp=1.0, attn_thresh=1.15, recency=0.08, y_pace=0.55):
        super().__init__(g, inputs, seed, conditions, budget, 0, 4, 2, 3, y_pace)
        self.temp = temp
        self.attn_thresh = attn_thresh
        self.recency = recency

    def transfer(self, t, background, routine):
        self.observe(3, t)
        net, g = self.net, self.g
        statuses = self.status()
        L = len(statuses)
        if L == 0:
            return False
        salience = {1: 3.2, 2: 2.0, 0: 0.6}
        logits = [
            (salience.get(v, 0.0) - self.recency * (L - 1 - j)) / self.temp for j, v in enumerate(statuses)
        ]
        alpha = _softmax_attention(logits)
        base = 10 if background else 8
        space = min(24, g.capacities[3]) - base
        payload, sum_w = select_weighted_payload(
            statuses,
            self.y_sent,
            space,
            lambda i, v, old: L * alpha[i] * (3.0 if v == 1 else 2.0 if v == 2 else 1.0),
            base=base,
            per_energy=True,
        )
        if not payload:
            return False
        changes = [(i, v) for i, v in status_items(payload, self.max_slots) if v != 3 and self.y_sent[i] != v]
        if not changes:
            return False
        if not (background or routine):
            progress = min(1.0, max(0.0, (g.n + (t + 30) // 3600) / g.n))
            if net.spent[3] + 3 > g.battery * (1.0 - self.y_pace + self.y_pace * progress):
                return False
            if sum_w / frame_cost(base + len(payload)) < self.attn_thresh:
                return False
        return commit_transfer(self, t, background, routine, payload, base)

    def sortie(self, start=0):
        def score_segment(vals, part, i, txcount):
            n = len(vals)
            logits = [
                ((2.8 if v == 1 else 0.6) - self.recency * (n - 1 - j)) / self.temp if v != UNKNOWN else -1e9
                for j, v in enumerate(vals)
            ]
            alpha = _softmax_attention(logits)
            return sum(
                n * alpha[j] * (2.5 if v == 1 else 1.0) / (1.0 + txcount[j])
                for j, v in enumerate(part, i)
                if v != UNKNOWN
            )

        return custom_sortie(self, start, score_segment)


class FerAuvReplay(MobileCheckpoint):
    """FER-restricted relay admission and reliability-weighted AUV pickup
    (Cheng et al., IEEE TWC 2023; Xu et al., IEEE TMC 2026)."""

    def __init__(self, g, inputs, seed, conditions, budget, fer_cap=0.35, batch=4):
        super().__init__(g, inputs, seed, conditions, budget, batch, 0.0, 2)
        self.fer_cap = fer_cap

    def packet_for(self, node, t, routine, capacity=None):
        proposal = super().packet_for(node, t, routine, capacity)
        if proposal is not None and not routine and t < 0:
            size = 8 + len(proposal[1])
            if self.losses[size] > self.fer_cap:
                return None
        return proposal

    def sortie(self, start=0):
        from auv_recovery.compact_witness import decode as cdecode, packet as cpacket
        from auv_recovery.relay_prefix import unpack

        g = self.g
        mask = [int(j in self.announced) for j in self.hours[0]]
        mask_packet = bytes((len(mask),)) + pack(mask, 1)
        assert len(mask_packet) <= len(g.ids) + 1 and sum(mask) == len(g.ids)
        self.after += self.net.manifest
        time = start + g.bootstrap + g.abort_return[0]
        energy = g.bootstrap + g.abort_return[1]
        arrival = start + g.bootstrap + g.origin["Y"][0]
        rt, re = g.recovery["Y"]
        outbound = g.bootstrap + g.origin["Y"][1]
        last = min(g.deadline - rt - 6, arrival + g.energy4 - outbound - re - 3)
        frames = [("mask", mask_packet)]
        if arrival <= last:
            local = [UNKNOWN] * len(mask)
            reported = set()
            for t in range(start + g.bootstrap, last + 1):
                sample = self.noise[t]
                if self.s.outage and variate(self.seed, t // 10, 1) < self.s.outage:
                    sample = -1
                if self.calendar[t] != 4:
                    self.relay_slot(t, self.calendar[t], sample)
                    continue
                if t < arrival:
                    continue
                data = self.vector(3)
                best = 0.0
                tx = None
                fallback = None
                for i in range(0, len(data), 4):
                    for end in {len(data), min(len(data), i + 8), min(len(data), i + 16)}:
                        p = cpacket(i, data[i:end])
                        if len(p) + 8 > min(g.capacities[3], 16):
                            continue
                        fer = self.losses[8 + len(p)]
                        raw = sum(
                            (1 + 2 * (d == 1)) * (1 if j not in reported else 0.20) / (1 + j / 30)
                            for j, d in enumerate(data[i:end], i)
                            if d != UNKNOWN
                        )
                        score = (1.0 - fer) * raw
                        if fer > min(0.65, self.fer_cap + 0.20):
                            if fallback is None or score > fallback[0]:
                                fallback = (score, p)
                            continue
                        if score > best:
                            best, tx = score, p
                if tx is None and fallback is not None:
                    tx = fallback[1]
                if tx is None:
                    continue
                size = 8 + len(tx)
                if self.net.spent[3] + frame_cost(size) > g.battery:
                    continue
                self.net.spent[3] += frame_cost(size)
                self.after += size
                i, vals = cdecode(tx)
                reported.update(j for j, v in enumerate(vals, i) if v != UNKNOWN)
                angle = self.s.angular_span * abs(2 * variate(self.seed, t // 5, 3) - 1)
                if angle <= 25 and sample >= self.losses[size]:
                    self.picked += 1
                    for j, v in enumerate(vals, i):
                        if v != UNKNOWN:
                            local[j] = v
                    rv = verdict([local[j] for j, b in enumerate(mask) if b])
                    if rv is not None:
                        frames = [("terminal", bytes((len(g.ids), rv % 256)))]
                        last = t
                        break
            if frames[0][0] == "mask":
                evidence = [local[i] for i, b in enumerate(mask) if b]
                if any(v != UNKNOWN for v in evidence):
                    p = cpacket(0, evidence)
                    assert 8 + len(p) <= 16
                    frames.append(("ranks", p))
            time = last + 1 + rt
            energy = outbound + last + 1 - arrival + re
        states = [UNKNOWN] * len(g.ids)
        for kind, p in frames:
            n = 8 + len(p)
            if time + 3 > g.deadline or energy + 1 > g.energy4 or self.external[1] + 1 + frame_cost(n) > g.battery:
                break
            self.after += 2 * n
            time += 2
            energy += 1
            self.external[1] += 1 + frame_cost(n)
            if kind == "terminal":
                self.shore.apply((kind, p))
            elif kind == "mask":
                states = [self.delivered[i] for i, b in enumerate(unpack(p[1:], p[0], 1)) if b]
            else:
                offset, vals = cdecode(p)
                for j, v in enumerate(vals, offset):
                    if v != UNKNOWN:
                        assert states[j] in (UNKNOWN, v)
                        states[j] = v
        if self.shore.result is None:
            self.shore.states = states
            self.shore.result = verdict(states)
        return time + 1, energy


class AoiiThresholdReplay(DutyReplay):
    """Resource-constrained Age-of-Incorrect-Information threshold policy (Maatouk et al., TWC 2023; ToN 2025)."""

    def __init__(self, g, inputs, seed, conditions, budget, eta0=14.0, rate=2.5):
        super().__init__(g, inputs, seed, conditions, budget, rate, "negative")
        self.eta0 = eta0

    def transfer(self, t, background, routine):
        self.observe(3, t)
        net, g = self.net, self.g
        statuses = self.status()
        L = len(statuses)

        def mismatch_penalty(i, z_i, hat_z):
            d = 3.0 if z_i == 1 else 2.0 if z_i == 2 else (1.5 if hat_z == 2 else 1.0)
            return d * max(1, L - i)

        base = 10 if background else 8
        space = min(24, g.capacities[3]) - base
        payload, _ = select_weighted_payload(
            statuses,
            self.y_sent,
            space,
            mismatch_penalty,
            base=base,
            per_energy=False,
        )
        if not payload:
            return False
        changes = [(i, v) for i, v in status_items(payload, self.max_slots) if v != 3 and self.y_sent[i] != v]
        if not changes:
            return False
        if not (background or routine):
            total_aoii = sum(
                mismatch_penalty(i, z_i, self.y_sent[i])
                for i, z_i in enumerate(statuses)
                if z_i != 3 and self.y_sent[i] != z_i
            )
            rho = max(0.12, (g.battery - net.spent[3]) / g.battery)
            eta = self.eta0 / rho
            if total_aoii < eta:
                return False
        return commit_transfer(self, t, background, routine, payload, base)


class LyapunovDppReplay(DutyReplay):
    """Lyapunov drift-plus-penalty energy-constrained scheduling (Huang et al., IEEE TMC 2026)."""

    def __init__(self, g, inputs, seed, conditions, budget, v_param=5.0, margin=8.0):
        super().__init__(g, inputs, seed, conditions, budget, 2.5, "negative")
        self.V = v_param
        self.margin = margin

    def transfer(self, t, background, routine):
        self.observe(3, t)
        net, g = self.net, self.g
        statuses = self.status()
        k = len(statuses)
        base = 10 if background else 8
        space = min(24, g.capacities[3]) - base
        payload = status_payload(statuses, self.y_sent, space)
        if not payload:
            return False
        changes = [(i, v) for i, v in status_items(payload, self.max_slots) if v != 3 and self.y_sent[i] != v]
        if not changes:
            return False
        if not (background or routine):
            e_bar = max(1.0, (g.battery - self.margin) / self.max_slots)
            Q = max(0.0, net.spent[3] - k * e_bar)
            U = sum((4.0 if v == 1 else 2.0 if v == 2 else 1.0) / (1.0 + i / 20.0) for i, v in changes)
            de = frame_cost(base + len(payload))
            if not (len(changes) >= 2 or any(v == 1 for _, v in changes)):
                return False
            if self.V * U < (Q + e_bar) * de:
                return False
        return commit_transfer(self, t, background, routine, payload, base)


GRIDS = {
    "fer_auv": (FerAuvReplay, [(cap, b) for cap in (0.28, 0.38, 0.50) for b in (4, 5)]),
    "aoi_infocom": (UowsnAoiReplay, [(th, pace) for th in (3, 4, 5, 6) for pace in (0.45, 0.55, 0.65)]),
    "aoii_cmdp": (AoiiThresholdReplay, [(eta0, rate) for eta0 in (10.0, 14.0, 18.0, 24.0) for rate in (2.0, 2.5)]),
    "lyapunov_dpp": (LyapunovDppReplay, [(v, m) for v in (3.5, 5.0, 7.0, 9.5) for m in (6.0, 10.0)]),
    "gamd_attn": (
        GamdAttnReplay,
        [(tp, th, rc) for tp in (0.8, 1.2) for th in (0.95, 1.25, 1.55) for rc in (0.06, 0.12)],
    ),
}


def _eval_fit_world(world, topo, arm_name, cls, param_list):
    seed, block, g, inputs, target = world[0], *world[-4:]
    out = []
    for scene in SCENES:
        hits = []
        for idx, params in enumerate(param_list):
            e = cls(g, inputs, seed, SCENARIOS[scene], 384, *params)
            prepare(e, False)
            assert e.hours[0] == e.hours[1] == e.hours[3]
            r = e.finish()
            assert r["final"] is None or r["final"] == target
            hits.append((int(r["final"] == target) if target is not None and target >= 0 else 0, int(r["final"] == -1) if target == -1 else 0))
        is_pos = int(target is not None and target >= 0)
        is_neg = int(target == -1)
        out.append((topo, scene, is_pos, is_neg, hits))
    return out


def tune_on_fit(only_arms=None):
    fit_worlds = {topo: list(worlds("development", topo, repeats=4)) for topo in TOPO}
    existing = json.loads(TUNING_PATH.read_text(encoding="utf-8")) if TUNING_PATH.exists() else {}
    target_names = list(only_arms) if only_arms else list(GRIDS)
    report = {k: existing[k] for k in GRIDS if k in existing and k not in target_names}
    with ProcessPoolExecutor(6) as pool:
        for arm_name in target_names:
            cls, param_list = GRIDS[arm_name]
            cells = {(t, sc): [0, 0, [0] * len(param_list), [0] * len(param_list)] for t in TOPO for sc in SCENES}
            for topo in TOPO:
                fn = partial(_eval_fit_world, topo=topo, arm_name=arm_name, cls=cls, param_list=param_list)
                for batch in pool.map(fn, fit_worlds[topo], chunksize=8):
                    for t, sc, is_pos, is_neg, hits in batch:
                        c = cells[(t, sc)]
                        c[0] += is_pos
                        c[1] += is_neg
                        for idx, (ph, nh) in enumerate(hits):
                            c[2][idx] += ph
                            c[3][idx] += nh
            candidates = []
            tot_pos = sum(c[0] for c in cells.values())
            tot_neg = sum(c[1] for c in cells.values())
            for idx, params in enumerate(param_list):
                pos_hits = sum(c[2][idx] for c in cells.values())
                neg_hits = sum(c[3][idx] for c in cells.values())
                min_cell = min(100.0 * c[2][idx] / c[0] for c in cells.values())
                candidates.append(
                    dict(
                        params=list(params),
                        min_cell_pct=round(min_cell, 3),
                        pos_hits=pos_hits,
                        pos_pct=round(100.0 * pos_hits / tot_pos, 3),
                        neg_hits=neg_hits,
                        neg_pct=round(100.0 * neg_hits / tot_neg, 3),
                    )
                )
            best = max(candidates, key=lambda row: (row["min_cell_pct"], row["pos_hits"], row["neg_hits"]))
            report[arm_name] = dict(best=best, grid=candidates)
            print(
                f"{arm_name:14s}: best={best['params']} pos={best['pos_hits']}/{tot_pos} ({best['pos_pct']:.2f}%), "
                f"min_cell={best['min_cell_pct']:.2f}%, neg={best['neg_hits']}/{tot_neg} ({best['neg_pct']:.2f}%)",
                flush=True,
            )
    ordered = {k: report[k] for k in GRIDS if k in report}
    TUNING_PATH.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    print("Saved tuning report to", TUNING_PATH)
    return ordered


def load_locked_sota_specs():
    """Return locked tuned SOTA classes & hyperparameters (run tune_on_fit first if absent)."""
    if TUNING_PATH.exists():
        saved = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
        return {
            name: (GRIDS[name][0], tuple(saved[name]["best"]["params"]))
            for name in GRIDS
        }
    return {
        "fer_auv": (FerAuvReplay, (0.38, 4)),
        "aoi_infocom": (UowsnAoiReplay, (5, 0.45)),
        "gamd_attn": (GamdAttnReplay, (1.0, 1.25, 0.08)),
        "aoii_cmdp": (AoiiThresholdReplay, (10.0, 2.0)),
        "lyapunov_dpp": (LyapunovDppReplay, (5.0, 10.0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="Run full grid search on dev cohort 41009/41013.")
    ap.add_argument("--tune-only", nargs="+", choices=tuple(GRIDS), help="Tune only selected SOTA arms on 41009/41013.")
    args = ap.parse_args()
    if args.tune_only:
        tune_on_fit(only_arms=args.tune_only)
    elif args.tune or not TUNING_PATH.exists():
        tune_on_fit()
    else:
        print(json.dumps({k: v["best"] for k, v in json.loads(TUNING_PATH.read_text()).items()}, indent=2))


if __name__ == "__main__":
    main()
