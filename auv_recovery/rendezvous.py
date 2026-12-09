"""Sampled three-dimensional LED rendezvous and budgeted mobile execution."""

from copy import deepcopy
from dataclasses import dataclass, replace
from math import acos, atan2, ceil, cos, fsum, hypot, isfinite, pi, radians, sin, sqrt

from auv_recovery.optical import OpticalHead, unit
from auv_recovery.optical_network import OpticalNetwork, Transfer


@dataclass(frozen=True)
class Contact:
    node: str
    head: OpticalHead
    dwell_slots: int
    upload: bool = False

    def __post_init__(self):
        if not isinstance(self.dwell_slots, int) or self.dwell_slots < 1:
            raise ValueError("contact duration must be a positive integer slot count")
        if self.head.position[2] > 0 or self.head.tx_axis != self.head.rx_axis:
            raise ValueError("mobile contact must be underwater with co-aligned optical axes")


def candidates(node, source, mobile, budget, attenuation, *, ranges=(1.0, 2.0, 4.0),
               dwell_slots=(1, 2), fixed_depth=None, upload=False):
    """Sample a finite contact set; each slot is one model second.

    Free-depth positions lie on two angular rings about the relevant fixed
    optical axis. Fixed-depth positions intersect the same range spheres with
    the selected plane. Upload uses the gateway PD axis, pickup the node LED.
    Each AUV candidate points its co-aligned LED/PD head toward its peer.
    """
    if any(not isfinite(value) or value <= 0 for value in ranges):
        raise ValueError("sample ranges must be finite and positive")
    if fixed_depth is not None and (not isfinite(fixed_depth) or fixed_depth > 0):
        raise ValueError("fixed depth must be a finite nonpositive z coordinate")
    axis = source.rx_axis if upload else source.tx_axis
    directions = [axis]
    # Construct a perpendicular basis without a singularity at vertical axes.
    index = min(range(3), key=lambda index: abs(axis[index]))
    reference = tuple(float(index == other) for other in range(3))
    first = unit((axis[1] * reference[2] - axis[2] * reference[1],
                  axis[2] * reference[0] - axis[0] * reference[2],
                  axis[0] * reference[1] - axis[1] * reference[0]))
    second = (axis[1] * first[2] - axis[2] * first[1],
              axis[2] * first[0] - axis[0] * first[2],
              axis[0] * first[1] - axis[1] * first[0])
    aperture = source.rx_fov_deg if upload else source.tx_cutoff_deg
    angle = radians(aperture * 0.6)
    for azimuth in (0, pi / 2, pi, 3 * pi / 2):
        directions.append(tuple(cos(angle) * forward + sin(angle) *
                                (cos(azimuth) * left + sin(azimuth) * right)
                                for forward, left, right in zip(axis, first, second)))
    positions = []
    for distance in ranges:
        if fixed_depth is None:
            positions.extend(tuple(origin + distance * component
                                   for origin, component in zip(source.position, direction))
                             for direction in directions)
        else:
            dz = fixed_depth - source.position[2]
            if abs(dz) > distance:
                continue
            horizontal = sqrt(max(0, distance * distance - dz * dz))
            base = atan2(axis[1], axis[0])
            positions.extend((source.position[0] + horizontal * cos(base + index * pi / 4),
                              source.position[1] + horizontal * sin(base + index * pi / 4),
                              fixed_depth) for index in range(8))
    result, seen = [], set()
    for position in positions:
        if position[2] > 0:
            continue
        direction = unit(tuple(origin - coordinate for origin, coordinate in zip(source.position, position)))
        receiver = replace(mobile, position=position, tx_axis=direction, rx_axis=direction)
        tx, rx = (receiver, source) if upload else (source, receiver)
        if not budget.byte_capacity(tx, rx, attenuation, 1):
            continue
        key = tuple(round(value, 10) for value in position)
        if key in seen:
            continue
        seen.add(key)
        result.extend(Contact(node, receiver, dwell, upload) for dwell in dwell_slots)
    return tuple(result)


@dataclass(frozen=True)
class Motion:
    horizontal_speed: float = 1.0
    vertical_speed: float = 0.5
    horizontal_j_per_m: float = 1.0
    vertical_j_per_m: float = 2.0
    hover_w: float = 0.25
    angular_speed_deg: float = 90.0
    setup_slots: int = 1

    def __post_init__(self):
        if not all(isfinite(value) and value > 0 for value in
                   (self.horizontal_speed, self.vertical_speed, self.angular_speed_deg)):
            raise ValueError("motion speeds must be finite and positive")
        if not all(isfinite(value) and value >= 0 for value in
                   (self.horizontal_j_per_m, self.vertical_j_per_m, self.hover_w)):
            raise ValueError("energy coefficients must be finite and nonnegative")
        if not isinstance(self.setup_slots, int) or self.setup_slots < 0:
            raise ValueError("setup time must be a nonnegative integer")

    def travel(self, start, end):
        horizontal = hypot(end[0] - start[0], end[1] - start[1])
        vertical = abs(end[2] - start[2])
        slots = ceil(horizontal / self.horizontal_speed + vertical / self.vertical_speed)
        energy = horizontal * self.horizontal_j_per_m + vertical * self.vertical_j_per_m
        return slots, energy

    def align(self, start, end):
        cosine = max(-1, min(1, fsum(a * b for a, b in zip(start.rx_axis, end.rx_axis))))
        angle = 0.0 if cosine >= 1 - 1e-12 else acos(cosine)
        return self.setup_slots + ceil(angle / radians(self.angular_speed_deg) - 1e-12)


@dataclass(frozen=True)
class Sortie:
    network: OpticalNetwork
    mobile: OpticalHead
    motion: Motion
    deadline: int
    energy_budget: float
    clock: int = 0
    energy: float = 0.0
    actions: tuple[Contact, ...] = ()
    transfers: tuple[Transfer, ...] = ()

    def __post_init__(self):
        if not isinstance(self.deadline, int) or self.deadline < 1:
            raise ValueError("deadline must be a positive integer slot count")
        if not isfinite(self.energy_budget) or self.energy_budget < 0:
            raise ValueError("energy budget must be finite and nonnegative")
        if self.mobile.tx_axis != self.mobile.rx_axis:
            raise ValueError("AUV candidates require co-aligned LED and PD axes")

    def visit(self, action, environment=None):
        """Return independent next state or None; caller separately reserves return.

        The environment callback exposes disabled/occluded links at the current
        execution slot. While travelling or aligning, only fixed nodes relay.
        During contact, the two endpoints are reserved and others still relay.
        """
        if action.node not in self.network.heads:
            raise ValueError("contact peer is not in the network")
        if action.upload and action.node not in self.network.gateways:
            raise ValueError("upload peer must be a configured gateway")
        travel_slots, travel_energy = self.motion.travel(self.mobile.position, action.head.position)
        align_slots = self.motion.align(self.mobile, action.head)
        finished = self.clock + travel_slots + align_slots + action.dwell_slots
        energy = self.energy + travel_energy + self.motion.hover_w * (align_slots + action.dwell_slots)
        if finished > self.deadline or energy > self.energy_budget:
            return None
        network = deepcopy(self.network)
        transfers = []
        contact_start = finished - action.dwell_slots
        for slot in range(self.clock, finished):
            conditions = environment(slot) if environment is not None else {}
            if slot < contact_start:
                transfers.extend(network.step(slot, 1, **conditions))
            else:
                pair = ("auv", action.node) if action.upload else (action.node, "auv")
                transfers.extend(network.step(slot, 1, mobile_head=action.head, contact=pair, **conditions))
        return replace(self, network=network, mobile=action.head, clock=finished, energy=energy,
                       actions=(*self.actions, action), transfers=(*self.transfers, *transfers))

    def return_to_gateway(self, environment=None, *, ranges=(1.0, 2.0, 4.0)):
        """Execute the quickest budget-feasible upload among sampled gateway contacts.

        Reserve enough slots for all currently carried, unexpired, undelivered
        records. Routing may deliver some copies during the return, making the
        reservation conservative. No gateway availability is assumed in future
        slots; actual execution can yield zero data if its link goes down.
        """
        payloads = [record.payload_bytes + self.network.budget.header_bytes
                    for key, record in self.network.records.items()
                    if key in self.network.caches["auv"] and key not in self.network.delivered
                    and record.expires_at > self.clock]
        choices = []
        current = environment(self.clock) if environment is not None else {}
        unavailable = set(current.get("disabled", ())) | set(current.get("blocked", ()))
        occluded = set(current.get("occluded", ()))
        for gateway in sorted(self.network.gateways):
            if gateway in unavailable or ("auv", gateway) in occluded:
                continue
            for action in candidates(gateway, self.network.heads[gateway], self.mobile,
                                     self.network.budget, self.network.attenuation,
                                     ranges=ranges, dwell_slots=(1,), upload=True):
                capacity = self.network.budget.byte_capacity(action.head, self.network.heads[gateway],
                                                           self.network.attenuation, 1)
                if any(size > capacity for size in payloads):
                    continue
                remaining, dwell = payloads[:], 0
                while remaining:
                    used, queued = 0, []
                    for size in remaining:
                        if used + size <= capacity:
                            used += size
                        else:
                            queued.append(size)
                    remaining = queued
                    dwell += 1
                dwell = max(1, dwell)
                action = replace(action, dwell_slots=dwell)
                travel_slots, travel_energy = self.motion.travel(self.mobile.position, action.head.position)
                align_slots = self.motion.align(self.mobile, action.head)
                finished = self.clock + travel_slots + align_slots + dwell
                energy = self.energy + travel_energy + self.motion.hover_w * (align_slots + dwell)
                if finished <= self.deadline and energy <= self.energy_budget:
                    choices.append((finished, energy, action))
        if not choices:
            return None
        action = min(choices, key=lambda row: (row[0], row[1]))[2]
        return self.visit(action, environment)
