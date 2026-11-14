"""Build report.json (per-player stats + 3-5 tactical insights) from a finished run.

Offline post-processing like rallies: reads the run's shots.json, rallies.json and
court_coords.json and produces the report. Per-player stats: shot mix, distance covered,
mean court position and time spent at the net. Insights are rule-based for now (the plan
adds a small model later): each insight carries the metric behind it and the rallies that
evidence it, so the dashboard can link straight to them.
"""

import math

from pipeline.schemas import (
    CourtFile,
    CourtPoint,
    Insight,
    PlayerStats,
    RalliesFile,
    ReportFile,
    ShotsFile,
    VideoMeta,
)

NET_HALF_M = 3.0  # "at the net" = within this many metres of the net line (y = 10 m)
MIN_SHOTS = 5  # a player needs at least this many shots for shot-mix insights


def _player_positions(court: CourtFile | None) -> dict[int, list[tuple[float, float]]]:
    """Ordered (x, y) court positions per player, skipping held (last-known) points."""
    out: dict[int, list[tuple[float, float]]] = {}
    if court is None:
        return out
    for frame in court.frames:
        for p in frame.players or []:
            if not p.held:
                out.setdefault(p.player_id, []).append((p.x, p.y))
    return out


def _distance(points: list[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))


def _mean(points: list[tuple[float, float]]) -> CourtPoint | None:
    if not points:
        return None
    return CourtPoint(
        x=sum(x for x, _ in points) / len(points), y=sum(y for _, y in points) / len(points)
    )


def _net_pct(points: list[tuple[float, float]]) -> float | None:
    if not points:
        return None
    near = sum(1 for _, y in points if 10 - NET_HALF_M <= y <= 10 + NET_HALF_M)
    return round(100.0 * near / len(points), 1)


def build_report(
    shots: ShotsFile,
    rallies: RalliesFile,
    court: CourtFile | None,
    *,
    video: VideoMeta,
) -> ReportFile:
    """Per-player stats and 3-5 insights for one run."""
    shot_rally = {sid: r.rally_id for r in rallies.rallies for sid in r.shot_ids}
    positions = _player_positions(court)
    player_ids = sorted(
        {s.player_id for s in shots.shots if s.player_id is not None} | set(positions)
    )

    def rallies_of(pid: int, types: set[str] | None = None) -> list[int]:
        ids = {
            shot_rally[s.shot_id]
            for s in shots.shots
            if s.player_id == pid
            and s.shot_id in shot_rally
            and (types is None or s.shot_type in types)
        }
        return sorted(ids)

    stats: list[PlayerStats] = []
    counts: dict[int, dict[str, int]] = {}
    for pid in player_ids:
        mix: dict[str, int] = {}
        for s in shots.shots:
            if s.player_id == pid:
                mix[s.shot_type] = mix.get(s.shot_type, 0) + 1
        counts[pid] = mix
        pts = positions.get(pid, [])
        stats.append(
            PlayerStats(
                player_id=pid,
                shot_counts=mix,
                distance_m=round(_distance(pts), 1) if pts else None,
                mean_position=_mean(pts),
                net_time_pct=_net_pct(pts),
            )
        )

    insights = _insights(player_ids, counts, stats, rallies_of)
    return ReportFile(video=video, players=stats, insights=insights)


def _insights(player_ids, counts, stats, rallies_of) -> list[Insight]:
    """Rank rule-based insights by salience and return the best 3-5."""
    by_id = {s.player_id: s for s in stats}
    candidates: list[tuple[float, Insight]] = []

    totals = {pid: sum(c.values()) for pid, c in counts.items()}

    for pid in player_ids:
        total = totals[pid]
        if total >= MIN_SHOTS:
            smashes = counts[pid].get("smash", 0)
            rate = smashes / total
            if rate >= 0.15:
                candidates.append((rate, Insight(
                    text=f"Player {pid} hits a lot of smashes — {rate:.0%} of their shots.",
                    metric="smash_rate", value=round(rate, 3),
                    evidence_rally_ids=rallies_of(pid, {"smash"}),
                )))  # fmt: skip

            fh, bh = counts[pid].get("forehand", 0), counts[pid].get("backhand", 0)
            if fh + bh >= MIN_SHOTS:
                share = fh / (fh + bh)
                if share >= 0.70 or share <= 0.30:
                    wing = "forehand" if share >= 0.70 else "backhand"
                    candidates.append((abs(share - 0.5), Insight(
                        text=f"Player {pid} leans {wing} ({max(share, 1 - share):.0%}).",
                        metric="forehand_share", value=round(share, 3),
                        evidence_rally_ids=rallies_of(pid, {"forehand", "backhand"}),
                    )))  # fmt: skip

        net = by_id[pid].net_time_pct
        if net is not None and net >= 40.0:
            candidates.append((net / 100.0, Insight(
                text=f"Player {pid} controls the net — there {net:.0f}% of the time.",
                metric="net_time_pct", value=net,
                evidence_rally_ids=rallies_of(pid),
            )))  # fmt: skip

    if totals:
        busiest = max(totals, key=totals.get)
        if totals[busiest] > 0:
            candidates.append((0.5, Insight(
                text=f"Player {busiest} is the most active, with {totals[busiest]} shots.",
                metric="shot_count", value=float(totals[busiest]),
                evidence_rally_ids=rallies_of(busiest),
            )))  # fmt: skip

    candidates.sort(key=lambda c: c[0], reverse=True)
    chosen, seen_metrics = [], set()
    for _, ins in candidates:
        key = (ins.metric, ins.text)
        if key in seen_metrics:
            continue
        seen_metrics.add(key)
        chosen.append(ins)
        if len(chosen) == 5:
            break
    return chosen
