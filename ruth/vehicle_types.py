# ruth/vehicle_types.py
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VehicleClassParams:
    name: str
    length_m: float
    max_speed_mps: float
    accel_mps2: float
    decel_mps2: float
    reaction_time_s: float = 1.0
    pcu: float = 1.0
    standstill_gap_m: float = 2.0


DEFAULT_VEHICLE_CLASSES: Dict[str, VehicleClassParams] = {
    "car": VehicleClassParams(
        name="car",
        length_m=4.5,
        max_speed_mps=33.3,  # ~120 km/h
        accel_mps2=2.5,
        decel_mps2=4.5,
        reaction_time_s=1.0,
        pcu=1.0,
        standstill_gap_m=2.0,
    ),
    "truck": VehicleClassParams(
        name="truck",
        length_m=8.0,
        max_speed_mps=22.2,  # ~80 km/h 
        accel_mps2=1.4,
        decel_mps2=3.2,
        reaction_time_s=1.2,
        pcu=1.8,
        standstill_gap_m=4.0,
    ),
    "bus": VehicleClassParams(
        name="bus",
        length_m=12.2,
        max_speed_mps=29.1,  # ~105 km/h (freeway); city roads cap it lower via the speed-limit table
        accel_mps2=1.4,
        decel_mps2=3.2,
        reaction_time_s=1.2,
        pcu=2.0,
        standstill_gap_m=2.5,
    ),

}

KNOWN_VEHICLE_TYPES = frozenset(DEFAULT_VEHICLE_CLASSES)

# Vehicle types that always follow their default route: they never take
# alternative routes and never re-select a route. Trucks have always worked
# this way; buses join them because a bus follows its fixed service route.
FIXED_ROUTE_TYPES = frozenset({"truck", "bus"})

_warned_unknown_types: set = set()


def check_vehicle_type(vehicle_type) -> str:
    """Return the normalized vehicle type, warning once per unknown type.

    Everywhere else in the simulator an unknown type silently falls back
    to car values. This check makes that fallback visible: it warns the
    first time each unknown type name is seen.
    """
    vt = "" if vehicle_type is None else str(vehicle_type).strip().lower()
    if vt and vt not in KNOWN_VEHICLE_TYPES and vt not in _warned_unknown_types:
        _warned_unknown_types.add(vt)
        logger.warning(
            "Unknown vehicle_type %r: it will be treated as 'car'. Known types: %s",
            vt,
            ", ".join(sorted(KNOWN_VEHICLE_TYPES)),
        )
    return vt