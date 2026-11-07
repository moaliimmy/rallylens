"""Dropshot rule hook (not learned: there are only 5 dropshots in the labels).

A shot classified forehand / backhand / other becomes a dropshot when the ball, after
contact, is slow and lands close to the net on the opponents' side:
- first floor bounce after the hit (pipeline/ball/events.py with the configs/ball.yaml
  rules: a bounce projects correctly onto the court) within max_flight_s;
- that bounce on the other half from the hitter, within net_m of the net (y = 10 m);
- horizontal speed = distance hitter (court position) -> bounce / flight time
  <= max_speed_m_s.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.ball.events import EventConfig, candidates, classify
from pipeline.court.homography import COURT_LENGTH_M
from pipeline.shots.context import MatchArrays

NET_Y = COURT_LENGTH_M / 2


@dataclass
class DropshotConfig:
    enabled: bool = True
    from_types: tuple[str, ...] = ("forehand", "backhand", "other")
    max_speed_m_s: float = 10.0
    net_m: float = 3.0
    max_flight_s: float = 2.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DropshotConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "from_types" in d:
            d["from_types"] = tuple(d["from_types"])
        return cls(**d)


def floor_bounces(arrays: MatchArrays, ecfg: EventConfig) -> list[tuple[float, float, float]]:
    """(t, court x, court y) of every floor bounce in the trajectory."""
    out = []
    wrists = arrays.wrists(ecfg.hit_wrist_dist)
    for c in candidates(arrays.points(), wrists, arrays.times(), arrays.homography, ecfg):
        kind, _ = classify(c, ecfg)
        if kind == "bounce" and c["court_y"] is not None:
            out.append((c["t"], c["court_x"], c["court_y"]))
    return out


def check(
    hit_t: float,
    hitter_xy: tuple[float, float] | None,
    bounces: list[tuple[float, float, float]],
    cfg: DropshotConfig,
) -> dict[str, Any]:
    """{"dropshot": bool, "speed_m_s", "bounce_net_m"} for a hit at hit_t by a player at
    hitter_xy (court metres)."""
    res: dict[str, Any] = {"dropshot": False, "speed_m_s": None, "bounce_net_m": None}
    if hitter_xy is None or any(np.isnan(hitter_xy)):
        return res
    nxt = next((b for b in bounces if hit_t + 0.05 < b[0] <= hit_t + cfg.max_flight_s), None)
    if nxt is None:
        return res
    tb, bx, by = nxt
    hx, hy = hitter_xy
    speed = float(np.hypot(bx - hx, by - hy) / max(tb - hit_t, 1e-6))
    net = float(abs(by - NET_Y))
    other_half = (by - NET_Y) * (hy - NET_Y) < 0
    res.update(speed_m_s=round(speed, 2), bounce_net_m=round(net, 2))
    res["dropshot"] = bool(other_half and net <= cfg.net_m and speed <= cfg.max_speed_m_s)
    return res


def hitter_position(arrays: MatchArrays, t: float, player_id: int | None):
    if player_id is None or player_id < 1:
        return None
    pos = arrays.court[arrays.index(t), player_id - 1]
    return None if np.isnan(pos[0]) else (float(pos[0]), float(pos[1]))
