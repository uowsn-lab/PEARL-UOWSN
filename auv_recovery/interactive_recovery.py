"""Exact single-visit benchmark for interactive first-alert recovery.

Run from the project root: python -m auv_recovery.interactive_recovery
Only the finite protocols, static contacts and slotted costs described in
docs/interactive-recovery.md are covered by the physical optimum.
"""
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
import json

from .optical import OpticalHead
from .optical_network import LinkBudget
from .rendezvous import Motion


def bits_for(count):
    return (count - 1).bit_length()


def first_match(windows, bitmap):
    return next((j for j in windows if bitmap & (1 << j)), None)


def partitions(items):
    """All unlabelled set partitions, each appearing once."""
    if not items:
        yield ()
        return
    first, *rest = items
    for partition in partitions(rest):
        yield ((first,),) + partition
        for i, block in enumerate(partition):
            yield partition[:i] + ((first,) + block,) + partition[i + 1:]


def brute_frontier(n, k):
    """Enumerate all query partitions and all data vectors; small n only."""
    windows = tuple(combinations(range(n), k))
    @cache
    def width(group):
        signatures = {tuple(first_match(query, b) for query in group)
                      for b in range(1 << n)}
        return bits_for(len(signatures))
    limit = bits_for(len(windows))
    frontier = [n + 1] * (limit + 1)
    for part in partitions(windows):
        reply = max(width(group) for group in part)
        for q in range(bits_for(len(part)), limit + 1):
            frontier[q] = min(frontier[q], reply)
    return frontier


def block_width(n, q):
    return (n + (1 << q) - 1) >> q


def verify_index_protocol(n):
    checks = 0
    for q in range(bits_for(n) + 1):
        width = block_width(n, q)
        for j, bitmap in product(range(n), range(1 << n)):
            block, offset = divmod(j, width)
            assert block < (1 << q)
            reply = (bitmap >> (width * block)) & ((1 << width) - 1)
            assert (j if reply & (1 << offset) else None) == first_match((j,), bitmap)
            checks += 1
    return checks


def head(x, z, tx, rx):
    return OpticalHead((x, 0, z), tx, rx, 25, 25, .01)


UP, DOWN = (0, 0, 1), (0, 0, -1)
LEFT, RIGHT = (-1, 0, 0), (1, 0, 0)
MOTION = Motion()
ATTENUATION = .1
FRAME_HEADER = 8  # version/session and chunk metadata, synthetic total bytes


@dataclass(frozen=True)
class Leg:
    mobile: OpticalHead
    source: OpticalHead
    receiver: OpticalHead
    payload_bits: int


def evaluate(legs, start, budget, *, energy_limit):
    """One frame per slot; rechunk each logical message before transmission."""
    slots = 0
    energy = 0.
    wire = 0
    phases = []
    previous = start
    for leg in legs:
        capacity = budget.byte_capacity(leg.source, leg.receiver, ATTENUATION, 1)
        payload_capacity = capacity - FRAME_HEADER
        if payload_capacity <= 0:
            return None
        travel, propulsion = MOTION.travel(previous.position, leg.mobile.position)
        align = MOTION.align(previous, leg.mobile) if previous != leg.mobile else 0
        size = (leg.payload_bits + 7) // 8
        frames = (size + payload_capacity - 1) // payload_capacity
        slots += travel + align + frames
        energy += propulsion + MOTION.hover_w * (align + frames)
        wire += size + frames * FRAME_HEADER
        phases.append([travel, align, frames])
        previous = leg.mobile
    if energy > energy_limit:
        return None
    return dict(time=slots + 2, energy=energy, optical_bytes=wire, phases=phases)


def missions(n, *, capacity, split_pose, energy_limit=200):
    """Both routes, all query widths, all declared poses; fixed task schedule."""
    a = head(0, -3, UP, UP)
    b = head(12, -3, UP, RIGHT if split_pose else UP)
    gateway = head(-4, 0, DOWN, DOWN)
    start = head(16, 0, DOWN, DOWN)
    a_pose = head(0, -2, DOWN, DOWN)
    b_read = head(12, -2, DOWN, DOWN)
    b_side = head(13, -3, LEFT, LEFT)
    upload = head(-4, -1, UP, UP)
    budget = LinkBudget(1, 1e-6, 8 * capacity, 1, FRAME_HEADER)
    m = bits_for(n)
    a_leg = Leg(a_pose, a, a_pose, m)
    # Common trusted-AUV shore receipt: j plus the verified bit, even for no alert.
    return_leg = Leg(upload, upload, gateway, m + 1)
    results = []
    for order in ("AB", "BA"):
        for q in range((m if order == "AB" else 0) + 1):
            candidates = []
            for read in (b_read, b_side):
                for query_pose in ((b_read, b_side) if q else (None,)):
                    b_legs = []
                    if q:
                        b_legs.append(Leg(query_pose, query_pose, b, q))
                    b_legs.append(Leg(read, b, read, block_width(n, q)))
                    visits = [a_leg, *b_legs] if order == "AB" else [*b_legs, a_leg]
                    result = evaluate([*visits, return_leg], start, budget, energy_limit=energy_limit)
                    if result is not None:
                        candidates.append(result)
            if candidates:
                best = min(candidates, key=lambda r: (r["time"], r["energy"]))
                results.append(dict(order=order, query_bits=q, **best))
    return results


def local_forwarding_control(n, *, capacity):
    """Positive control: A can deliver j directly to B before pickup."""
    budget = LinkBudget(1, 1e-6, 8 * capacity, 1, FRAME_HEADER)
    a = head(12, -5, UP, UP)
    b = head(12, -3, UP, DOWN)
    if budget.byte_capacity(a, b, ATTENUATION, 1) < FRAME_HEADER + (bits_for(n) + 7) // 8:
        raise ValueError("control requires a one-frame forwarded query")
    start = head(16, 0, DOWN, DOWN)
    pickup = head(12, -2, DOWN, DOWN)
    upload = head(-4, -1, UP, UP)
    gateway = head(-4, 0, DOWN, DOWN)
    answer_bits = bits_for(n) + 1
    result = evaluate([Leg(pickup, b, pickup, answer_bits),
                       Leg(upload, upload, gateway, answer_bits)], start, budget,
                      energy_limit=200)
    # Slot 1 is reserved for the local A->B transfer. The AUV travels in parallel.
    assert result["phases"][0][0] >= 1
    local_bytes = FRAME_HEADER + (bits_for(n) + 7) // 8
    return dict(**result, local_forward_bytes=local_bytes,
                total_optical_bytes=result["optical_bytes"] + local_bytes)


def main():
    checked = sum(verify_index_protocol(n) for n in range(2, 9))
    for n in range(2, 8):
        assert brute_frontier(n, 1) == [block_width(n, q) for q in range(bits_for(n) + 1)]
    multi = brute_frontier(4, 2)
    rows = []
    for n, cap, split in product((16, 256, 4096, 16384), (16, 64), (False, True)):
        options = missions(n, capacity=cap, split_pose=split)
        def best(items):
            return min(items, key=lambda r: (r["time"], r["energy"], r["optical_bytes"]))
        rows.append(dict(n=n, slot_bytes=cap, split_pose=split,
                         best_passive=best(r for r in options if r["query_bits"] == 0),
                         best_interactive=best(r for r in options if r["query_bits"] > 0),
                         all_options=options))
    assert not missions(16, capacity=8, split_pose=False)
    assert not missions(16, capacity=64, split_pose=True, energy_limit=1)
    print(json.dumps(dict(index_decodes=checked, exhaustive_index_n=list(range(2, 8)),
                          multi_n4_k2=multi, scenarios=rows,
                          local_forwarding=local_forwarding_control(4096, capacity=16)), indent=2))


if __name__ == "__main__":
    main()
