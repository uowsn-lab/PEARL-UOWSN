"""Directed three-dimensional LED/PD line-of-sight geometry.

Positions and aperture area use metres and square metres. The Lambertian
direct-path gain includes Beer--Lambert attenuation. Filter/concentrator
gain is one. The configured emission cutoff is distinct from the LED's
half-power angle. This is a synthetic model pending device calibration.
"""

from dataclasses import dataclass
from math import cos, exp, fsum, hypot, isfinite, log, pi, radians


def unit(vector):
    values = tuple(vector)
    if len(values) != 3 or not all(isfinite(value) for value in values):
        raise ValueError("axis must have three finite components")
    length = hypot(*values)
    if length == 0:
        raise ValueError("axis cannot be zero")
    return tuple(value / length for value in values)


@dataclass(frozen=True)
class OpticalHead:
    position: tuple[float, float, float]
    tx_axis: tuple[float, float, float]
    rx_axis: tuple[float, float, float]
    tx_cutoff_deg: float
    rx_fov_deg: float
    receiver_area: float
    led_half_power_deg: float = 30.0

    def __post_init__(self):
        position = tuple(self.position)
        if len(position) != 3 or not all(isfinite(value) for value in position):
            raise ValueError("position must have three finite components")
        if not all(isfinite(angle) and 0 < angle < 90 for angle in
                   (self.tx_cutoff_deg, self.rx_fov_deg, self.led_half_power_deg)):
            raise ValueError("optical half-angles must lie strictly between 0 and 90 degrees")
        if not isfinite(self.receiver_area) or self.receiver_area <= 0:
            raise ValueError("receiver area must be finite and positive")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "tx_axis", unit(self.tx_axis))
        object.__setattr__(self, "rx_axis", unit(self.rx_axis))


def channel_gain(source, target, attenuation, *, visible=True):
    """Return directed optical power gain, zero outside either endpoint's cone.

    PD axis points outward toward the transmitter. The approximation requires
    separation sufficiently large relative to receiver aperture size; a gain
    above one raises an error instead of silently clipping a near-field case.
    """
    if not isfinite(attenuation) or attenuation < 0:
        raise ValueError("attenuation must be finite and nonnegative")
    displacement = tuple(right - left for left, right in zip(source.position, target.position))
    distance = hypot(*displacement)
    if distance == 0:
        raise ValueError("optical endpoints must be distinct")
    direction = unit(displacement)
    tx_cos = max(-1.0, min(1.0, fsum(a * b for a, b in zip(source.tx_axis, direction))))
    rx_cos = max(-1.0, min(1.0, -fsum(a * b for a, b in zip(target.rx_axis, direction))))
    if (not visible or tx_cos + 1e-12 < cos(radians(source.tx_cutoff_deg))
            or rx_cos + 1e-12 < cos(radians(target.rx_fov_deg))):
        return 0.0
    order = -log(2) / log(cos(radians(source.led_half_power_deg)))
    gain = ((order + 1) * target.receiver_area * tx_cos**order * rx_cos
            * exp(-attenuation * distance) / (2 * pi * distance**2))
    if gain > 1:
        raise ValueError("geometry is outside the far-field aperture approximation")
    return gain
