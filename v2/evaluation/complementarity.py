"""多路召回命中集合的互补性统计。"""

from __future__ import annotations

from typing import Mapping, Sequence

from v2.recall.contracts import CandidateBatch


def channel_complementarity(
    channels: Mapping[str, CandidateBatch],
    relevant: Sequence[set[int]],
    *,
    k: int = 100,
) -> dict:
    """统计通道命中 query、独占命中和两两 Jaccard 命中重合度。"""

    if not channels:
        raise ValueError("at least one channel is required")
    first = next(iter(channels.values()))
    if len(relevant) != first.query_count:
        raise ValueError("relevant labels must align with candidates")
    for candidate in channels.values():
        if candidate.query_ids != first.query_ids:
            raise ValueError("channel query order mismatch")

    hit_sets: dict[str, set[int]] = {}
    for name, candidate in channels.items():
        hit_sets[name] = {
            row
            for row, target in enumerate(relevant)
            if target
            and bool(
                set(int(value) for value in candidate.news_indices[row, :k] if value >= 0)
                & target
            )
        }
    channel_report: dict[str, dict[str, int]] = {}
    for name, hits in hit_sets.items():
        other_hits = set().union(*(values for key, values in hit_sets.items() if key != name))
        channel_report[name] = {
            "hit_queries": len(hits),
            "exclusive_hit_queries": len(hits - other_hits),
        }
    pairs: dict[str, dict[str, float | int]] = {}
    names = sorted(channels)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            union = hit_sets[left] | hit_sets[right]
            intersection = hit_sets[left] & hit_sets[right]
            pairs[f"{left}|{right}"] = {
                "intersection": len(intersection),
                "union": len(union),
                "jaccard": len(intersection) / len(union) if union else 0.0,
            }
    return {"channels": channel_report, "pairs": pairs}
